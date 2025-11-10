# -*- coding: utf-8 -*-
"""Trainer for the reverse-noise item adjustment model."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from datasets import NOISE_LABEL_TO_ID


class ItemAdjustmentTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader],
        args,
    ) -> None:
        self.model = model
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.args = args

        self.device = torch.device('cuda' if torch.cuda.is_available() and not getattr(args, 'no_cuda', False) else 'cpu')
        self.model.to(self.device)

        betas = (getattr(args, 'adam_beta1', 0.9), getattr(args, 'adam_beta2', 0.999))
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=getattr(args, 'lr', 1e-3),
            betas=betas,
            weight_decay=getattr(args, 'weight_decay', 0.01),
        )

        self.total_training_steps = len(self.train_dataloader) * max(getattr(self.args, 'epochs', 1), 1)
        print(f'Total training steps: {self.total_training_steps}')
        warmup_steps = getattr(self.args, 'warmup_steps', -1)
        if warmup_steps is None:
            warmup_steps = -1
        if warmup_steps >= 0:
            self.warmup_steps = min(int(warmup_steps), self.total_training_steps)
        else:
            warmup_ratio = max(0.0, getattr(self.args, 'warmup_ratio', 0.0))
            self.warmup_steps = min(int(self.total_training_steps * warmup_ratio), self.total_training_steps)
        self.scheduler = None
        if self.total_training_steps > 0:
            self.scheduler = get_linear_schedule_with_warmup(
                self.optimizer,
                num_warmup_steps=self.warmup_steps,
                num_training_steps=self.total_training_steps,
            )

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        total_steps = 0
        aggregate_metrics: Dict[str, float] = {}

        for batch in self.train_dataloader:
            loss, metrics = self._step(batch, train=True)
            total_loss += loss
            total_steps += 1
            for key, value in metrics.items():
                aggregate_metrics[key] = aggregate_metrics.get(key, 0.0) + value

        averaged = {
            'loss': total_loss / max(total_steps, 1)
        }
        # 输出现在的lr
        print(f'Current learning rate: {self.optimizer.param_groups[0]["lr"]}')
        for key, value in aggregate_metrics.items():
            averaged[key] = value / max(total_steps, 1)
        return averaged

    def evaluate(self, epoch: int, dataloader: Optional[DataLoader] = None) -> Dict[str, float]:
        if dataloader is None:
            dataloader = self.eval_dataloader
        if dataloader is None:
            return {}
        self.model.eval()
        total_loss = 0.0
        total_steps = 0
        aggregate_metrics: Dict[str, float] = {}

        with torch.no_grad():
            for batch in dataloader:
                loss, metrics = self._step(batch, train=False)
                total_loss += loss
                total_steps += 1
                for key, value in metrics.items():
                    aggregate_metrics[key] = aggregate_metrics.get(key, 0.0) + value

        averaged = {
            'loss': total_loss / max(total_steps, 1)
        }
        for key, value in aggregate_metrics.items():
            averaged[key] = value / max(total_steps, 1)
        return averaged

    def _step(self, batch: Dict[str, torch.Tensor], train: bool) -> Tuple[float, Dict[str, float]]:
        noise_items = batch['noise_items'].to(self.device)
        noise_time_ids = batch['noise_time_ids'].to(self.device)
        positive_items = batch['positive_items'].to(self.device)
        noise_mask = batch['noise_mask'].to(self.device)
        noise_labels = batch['noise_labels'].to(self.device)

        sequence_output = self.model(noise_items, noise_time_ids)
        logits = self.model.get_logits(sequence_output)

        loss, metrics = self._compute_loss_and_metrics(logits, positive_items, noise_mask, noise_labels)

        # print(f"Current allocated memory: {torch.cuda.memory_allocated(self.device)/1024**2} MB")
        if train:
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)  # 加梯度裁剪
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()
        # print(f"Current allocated memory: {torch.cuda.memory_allocated(self.device)/1024**2} MB")

        return float(loss.item()), metrics

    def _compute_loss_and_metrics(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        noise_mask: torch.Tensor,
        noise_labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        active_mask = noise_mask > 0.5
        if active_mask.any():
            masked_logits = logits[active_mask]
            masked_targets = targets[active_mask]
            loss = F.cross_entropy(masked_logits, masked_targets, reduction='mean')

            with torch.no_grad():
                top_k = min(10, masked_logits.size(-1))
                if top_k > 0:
                    topk_indices = torch.topk(masked_logits, k=top_k, dim=-1).indices
                    expanded_targets = masked_targets.unsqueeze(-1)
                    matches = topk_indices.eq(expanded_targets)
                    if matches.any():
                        rows, cols = torch.nonzero(matches, as_tuple=True)
                        ndcg_scores = torch.zeros(masked_targets.size(0), device=masked_logits.device)
                        ndcg_scores[rows] = 1.0 / torch.log2(cols.float() + 2.0)
                        ndcg_value = ndcg_scores.mean().item()
                        recall_value = matches.any(dim=-1).float().mean().item()
                    else:
                        ndcg_value = 0.0
                        recall_value = 0.0
                else:
                    ndcg_value = 0.0
                    recall_value = 0.0

                predictions = masked_logits.argmax(dim=-1)

                metrics = {
                    'recall@10': recall_value,
                    'ndcg@10': ndcg_value,
                    'active_tokens': float(active_mask.sum().item()),
                }

                masked_labels = noise_labels[active_mask]
                metrics.update(self._type_metrics(predictions, masked_targets, masked_labels))
        else:
            loss = logits.new_zeros(1).squeeze()
            metrics = {
                'recall@10': 0.0,
                'ndcg@10': 0.0,
                'active_tokens': 0.0,
                'insert_accuracy': 0.0,
                'substitute_accuracy': 0.0,
            }
        return loss, metrics

    def _type_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        labels: torch.Tensor,
    ) -> Dict[str, float]:
        metrics: Dict[str, float] = {}
        for noise_type, name in (
            (NOISE_LABEL_TO_ID['insert'], 'insert_accuracy'),
            (NOISE_LABEL_TO_ID['substitute'], 'substitute_accuracy'),
        ):
            type_mask = labels == noise_type
            if type_mask.any():
                type_acc = (predictions[type_mask] == targets[type_mask]).float().mean().item()
                metrics[name] = type_acc
            else:
                metrics[name] = 0.0
        return metrics