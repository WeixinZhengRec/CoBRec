# -*- coding: utf-8 -*-

import math
import time
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.optim import AdamW
import torch.nn.functional as F
import chronometer

from torch.utils.data import DataLoader, RandomSampler
from datasets import RecWithContrastiveLearningDataset, NOISE_LABEL_TO_ID
from modules import NCELoss, NTXent
from utils import recall_at_k, ndcg_k, mrr_at_k, get_metric, get_user_seqs, nCr


class AccumulatingChronometer:
    """Chronometer wrapper that accumulates elapsed time across start/stop pairs."""

    def __init__(self, timer_cls=chronometer.Chronometer):
        self._timer = timer_cls()
        self._elapsed = 0.0

    def start(self):
        if self._timer.started:
            return self
        self._timer.start()
        return self

    def stop(self):
        if self._timer.started:
            self._elapsed += self._timer.stop()
            self._timer.reset()
        return self._elapsed

    def reset(self):
        if self._timer.started:
            self._timer.stop()
        self._timer.reset()
        self._elapsed = 0.0
        return self._elapsed

    @property
    def elapsed(self):
        if self._timer.started:
            return self._elapsed + self._timer.elapsed
        return self._elapsed

class Trainer:
    def __init__(self, model, train_dataloader,
                 eval_dataloader,
                 test_dataloader, 
                 args):

        self.args = args
        self.cuda_condition = torch.cuda.is_available() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        self.online_similarity_model = args.online_similarity_model
        self.rec_loss_type = str(getattr(self.args, "rec_loss_type", "bce")).lower()
        if self.rec_loss_type not in {"bce", "ce"}:
            raise ValueError("rec_loss_type must be one of {'bce', 'ce'}")

        self.total_augmentaion_pairs = nCr(self.args.n_views, 2)
        #projection head for contrastive learn task
        # self.projection = nn.Sequential(nn.Linear(self.args.max_seq_length*self.args.hidden_size, \
        #                                 512, bias=False), nn.BatchNorm1d(512), nn.ReLU(inplace=True), 
        #                                 nn.Linear(512, self.args.hidden_size, bias=True))
        
        # self.projection = nn.Linear(args.hidden_size, args.hidden_size) # 影响到了模块初始化，而且Sasrec很敏感
        # r"""FIXME: 是不是改成下面的这个projection更好（参考FRERA中的projector）——这样解耦更多了 TODO SASRec最后要加吗？还是说应该将中间层的输出来projection而不是最终的输出project
        # self.projection = nn.Sequential(
        #     nn.Linear(args.hidden_size, args.hidden_size),
        #     nn.BatchNorm1d(args.hidden_size),
        #     nn.ReLU(),
        #     nn.Dropout(0.2),
        #     nn.Linear(args.hidden_size, args.hidden_size),
        # )# 未initialized
        # """
        if self.cuda_condition:
            self.model.cuda()
            if hasattr(self, 'projection'):
                self.projection.cuda()
        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader

        # self.data_name = self.args.data_name
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = AdamW(self.model.parameters(), lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)

        print("Total Parameters:", sum([p.nelement() for p in self.model.parameters()]))

        # self.cf_criterion = NCELoss(self.args.temperature, self.device)
        self.cf_criterion = NTXent(self.args.temperature)
        print("self.cf_criterion:", self.cf_criterion.__class__.__name__)
        print("rec_loss_type:", self.rec_loss_type)

    def _get_current_cf_weight(self, epoch):
        """Return cf_weight for current epoch (constant or half-sine schedule)."""
        if not getattr(self.args, 'use_dynamic_cf_weight', False):
            return float(self.args.cf_weight)

        peak_weight = float(getattr(self.args, 'cf_peak_weight', -1.0))
        if peak_weight <= 0.0:
            peak_weight = float(self.args.cf_weight)

        peak_epoch = max(1, int(getattr(self.args, 'cf_peak_epoch', 80)))
        schedule_span = float(2 * peak_epoch)
        clipped_epoch = min(max(float(epoch), 0.0), schedule_span)
        phase = clipped_epoch / schedule_span
        return peak_weight * math.sin(math.pi * phase)
        
    def _get_current_cf_weight_all(self, epoch):
        if not self.args.use_dynamic_cf_weight:
            return float(self.args.cf_weight)
        P = self.args.cf_peak_epoch
        T = 2 * P
        Wp = getattr(self.args, 'cf_peak_weight', self.args.cf_weight)
        return Wp * abs(math.sin(math.pi * epoch / T))

    def _get_current_cf_weight_all_slow(self, epoch):
        if not self.args.use_dynamic_cf_weight:
            return float(self.args.cf_weight)
        P = self.args.cf_peak_epoch
        T = 2 * P
        Wp = getattr(self.args, 'cf_peak_weight', self.args.cf_weight)
        return (Wp / 2) * (1 - math.cos(math.pi * epoch / T))
    
    def __refresh_training_dataset(self, item_embeddings):
        """
        use for updating item embedding
        """
        user_seq, _, _, _ = get_user_seqs(self.args.data_file)
        self.args.online_similarity_model.update_embedding_matrix(item_embeddings)
        # training data for node classification
        train_dataset = RecWithContrastiveLearningDataset(self.args, user_seq, test_neg_items=self.train_dataloader.dataset.test_neg_items,
                                        data_type='train', similarity_model_type='hybrid')
        train_sampler = RandomSampler(train_dataset)
        train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=self.args.batch_size)
        return train_dataloader
        
    def train(self, epoch):
        # start to use online item similarity
        # if epoch > self.args.augmentation_warm_up_epoches:
        #     print("refresh dataset with updated item embedding")
        #     self.train_dataloader = self.__refresh_training_dataset(self.model.item_embeddings)
        self.iteration(epoch, self.train_dataloader)

    def valid(self, epoch, full_sort=False):
        return self.iteration(epoch, self.eval_dataloader, full_sort=full_sort, train=False)

    def test(self, epoch, full_sort=False):
        return self.iteration(epoch, self.test_dataloader, full_sort=full_sort, train=False)

    def iteration(self, epoch, dataloader, full_sort=False, train=True):
        raise NotImplementedError

    def get_sample_scores(self, epoch, pred_list):
        pred_list = (-pred_list).argsort().argsort()[:, 0]
        HIT_1, NDCG_1, MRR = get_metric(pred_list, 1)
        HIT_5, NDCG_5, MRR = get_metric(pred_list, 5)
        HIT_10, NDCG_10, MRR = get_metric(pred_list, 10)
        post_fix = {
            "Epoch": epoch,
            "HIT@1": '{:.4f}'.format(HIT_1), "NDCG@1": '{:.4f}'.format(NDCG_1),
            "HIT@5": '{:.4f}'.format(HIT_5), "NDCG@5": '{:.4f}'.format(NDCG_5),
            "HIT@10": '{:.4f}'.format(HIT_10), "NDCG@10": '{:.4f}'.format(NDCG_10),
            "MRR": '{:.4f}'.format(MRR),
        }
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [HIT_1, NDCG_1, HIT_5, NDCG_5, HIT_10, NDCG_10, MRR], str(post_fix)

    def _build_length_bucket_metrics(self, answers, pred_list, lengths):
        bucket_metrics = {}
        if lengths is None:
            return bucket_metrics

        buckets = [
            (0, 10, "L0_10"),
            (10, 20, "L10_20"),
            (20, 30, "L20_30"),
            (30, 50, "L30_50"),
            (50, 80, "L50_80"),
            (80, 100, "L80_100"),
        ]

        lengths = np.asarray(lengths)
        answers = np.asarray(answers)
        pred_list = np.asarray(pred_list)

        for left, right, prefix in buckets:
            mask = (lengths >= left) & (lengths < right)
            bucket_metrics[prefix + "_COUNT"] = int(mask.sum())
            if mask.any():
                bucket_answers = answers[mask]
                bucket_preds = pred_list[mask]
                for k in [5, 10, 15, 20]:
                    bucket_metrics[prefix + "_HIT@" + str(k)] = '{:.4f}'.format(recall_at_k(bucket_answers, bucket_preds, k))
                    bucket_metrics[prefix + "_NDCG@" + str(k)] = '{:.4f}'.format(ndcg_k(bucket_answers, bucket_preds, k))
            else:
                for k in [5, 10, 15, 20]:
                    bucket_metrics[prefix + "_HIT@" + str(k)] = '{:.4f}'.format(0.0)
                    bucket_metrics[prefix + "_NDCG@" + str(k)] = '{:.4f}'.format(0.0)

        return bucket_metrics

    def get_full_sort_score(self, epoch, answers, pred_list, lengths=None):
        recall, ndcg, mrr = [], [], []
        for k in [5, 10, 15, 20]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
            mrr.append(mrr_at_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HIT@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "MRR@5": '{:.4f}'.format(mrr[0]),
            "HIT@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "MRR@10": '{:.4f}'.format(mrr[1]),
            "HIT@15": '{:.4f}'.format(recall[2]), "NDCG@15": '{:.4f}'.format(ndcg[2]),
            "MRR@15": '{:.4f}'.format(mrr[2]),
            "HIT@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3]),
            "MRR@20": '{:.4f}'.format(mrr[3])
        }
        post_fix.update(self._build_length_bucket_metrics(answers, pred_list, lengths))
        print(post_fix)
        with open(self.args.log_file, 'a') as f:
            f.write(str(post_fix) + '\n')
        return [
            recall[0], ndcg[0], mrr[0],
            recall[1], ndcg[1], mrr[1],
            recall[2], ndcg[2], mrr[2],
            recall[3], ndcg[3], mrr[3]
        ], str(post_fix)

    def save(self, file_name, epoch=None, save_optimizer=True):
        checkpoint = {
            "model_state": self.model.cpu().state_dict(),
            "epoch": epoch,
        }
        if save_optimizer and hasattr(self, "optim"):
            checkpoint["optimizer_state"] = self.optim.state_dict()
        torch.save(checkpoint, file_name)
        self.model.to(self.device)

    def load(self, file_name, load_optimizer=True):
        checkpoint = torch.load(file_name, map_location=self.device)
        if isinstance(checkpoint, dict) and "model_state" in checkpoint:
            self.model.load_state_dict(checkpoint["model_state"])
            if load_optimizer and hasattr(self, "optim") and "optimizer_state" in checkpoint:
                self.optim.load_state_dict(checkpoint["optimizer_state"])
                if hasattr(self.args, "lr"):
                    for param_group in self.optim.param_groups:
                        param_group["lr"] = self.args.lr
            return checkpoint
        self.model.load_state_dict(checkpoint)
        return None

    def sampled_cross_entropy(self, seq_out, pos_ids, neg_ids, pos_confidence=None):
        # [batch seq_len hidden_size]
        pos_emb = self.model.item_embeddings(pos_ids)
        neg_emb = self.model.item_embeddings(neg_ids)
        # [batch*seq_len hidden_size]
        pos = pos_emb.view(-1, pos_emb.size(2))
        neg = neg_emb.view(-1, neg_emb.size(2))
        seq_emb = seq_out.view(-1, self.args.hidden_size) # [batch*seq_len hidden_size]
        pos_logits = torch.sum(pos * seq_emb, -1) # [batch*seq_len]
        neg_logits = torch.sum(neg * seq_emb, -1)
        istarget = (pos_ids > 0).view(pos_ids.size(0) * pos_ids.size(1)).float() # [batch*seq_len]
        loss = torch.sum(
            -torch.log(torch.sigmoid(pos_logits) + 1e-24) * istarget
            -torch.log(1 - torch.sigmoid(neg_logits) + 1e-24) * istarget
        ) / torch.sum(istarget)
        return loss

    def _get_rec_logits(self, seq_out):
        if hasattr(self.model, "get_logits"):
            return self.model.get_logits(seq_out)

        test_item_emb = self.model.item_embeddings.weight
        logits = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        if hasattr(self.model, "output_bias"):
            logits = logits + self.model.output_bias
        return logits

    def full_sort_cross_entropy(self, seq_out, pos_ids):
        logits = self._get_rec_logits(seq_out).clone()
        logits[..., 0] = -1e9
        mask_id = getattr(self.args, "mask_id", None)
        if mask_id is not None and 0 <= int(mask_id) < logits.size(-1):
            logits[..., int(mask_id)] = -1e9

        flat_logits = logits.view(-1, logits.size(-1))
        flat_targets = pos_ids.view(-1)
        valid_mask = flat_targets > 0
        if not torch.any(valid_mask):
            return flat_logits.new_zeros(())

        return F.cross_entropy(flat_logits[valid_mask], flat_targets[valid_mask], reduction="mean")

    def cross_entropy(self, seq_out, pos_ids, neg_ids, pos_confidence=None):
        if self.rec_loss_type == "ce":
            return self.full_sort_cross_entropy(seq_out, pos_ids)
        return self.sampled_cross_entropy(seq_out, pos_ids, neg_ids, pos_confidence)

    def predict_sample(self, seq_out, test_neg_sample):
        # [batch 100 hidden_size]
        test_item_emb = self.model.item_embeddings(test_neg_sample)
        # [batch hidden_size]
        test_logits = torch.bmm(test_item_emb, seq_out.unsqueeze(-1)).squeeze(-1)  # [B 100]
        return test_logits

    def predict_full(self, seq_out):
        # [item_num hidden_size]
        test_item_emb = self.model.item_embeddings.weight
        # [batch hidden_size ]
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred

class CoSeRecTrainer(Trainer):

    def __init__(self, model,
                 train_dataloader,
                 eval_dataloader,
                 test_dataloader, 
                 args):
        super(CoSeRecTrainer, self).__init__(
            model,
            train_dataloader,
            eval_dataloader,
            test_dataloader, 
            args
        )

    def _sample_random_core_anchor(self, sequence_output, input_ids, window_size):
        """Sample one random contiguous window per sequence and mean-pool as core anchor."""
        batch_size, _, hidden_size = sequence_output.size()
        valid_mask = input_ids > 0
        anchors = []

        for batch_idx in range(batch_size):
            valid_positions = torch.nonzero(valid_mask[batch_idx], as_tuple=False).squeeze(-1)
            if valid_positions.numel() == 0:
                anchors.append(torch.zeros(hidden_size, dtype=sequence_output.dtype, device=sequence_output.device))
                continue

            core_len = min(int(window_size), int(valid_positions.numel()))
            max_offset = int(valid_positions.numel()) - core_len
            start_offset = int(torch.randint(0, max_offset + 1, (1,), device=sequence_output.device).item()) if max_offset > 0 else 0
            selected_positions = valid_positions[start_offset:start_offset + core_len]
            anchors.append(sequence_output[batch_idx, selected_positions, :].mean(dim=0))

        return torch.stack(anchors, dim=0)

    def _pool_with_anchor_topk(self, sequence_output, mask, anchor, top_k):
        """Retrieve top-k tokens by anchor similarity and masked-mean pool them."""
        valid_mask = mask.squeeze(-1).bool()
        normalized_seq = F.normalize(sequence_output, p=2, dim=-1)
        normalized_anchor = F.normalize(anchor, p=2, dim=-1)

        sim_matrix = torch.bmm(normalized_seq, normalized_anchor.unsqueeze(-1)).squeeze(-1)
        sim_matrix = sim_matrix.masked_fill(~valid_mask, float('-inf'))

        k = max(1, min(int(top_k), sequence_output.size(1)))
        topk_indices = torch.topk(sim_matrix, k=k, dim=-1).indices
        gather_index = topk_indices.unsqueeze(-1).expand(-1, -1, sequence_output.size(-1))
        topk_outputs = torch.gather(sequence_output, dim=1, index=gather_index)
        topk_mask = torch.gather(mask, dim=1, index=topk_indices.unsqueeze(-1))

        return (topk_outputs * topk_mask).sum(1) / topk_mask.sum(1).clamp(min=1.0)

    def _projection_geom_metrics(self, z_i, z_j):
        """
        We do not sample negative examples explicitly.
        Instead, given a positive pair, similar to (Chen et al., 2017), we treat the other 2(N − 1) augmented examples within a minibatch as negative examples.
        """
        batch_size = z_i.size(0)
        z = torch.cat((z_i, z_j), dim=0)
        N = 2 * batch_size

        # Pairwise L2 distance for alignment.
        pairwise_l2 = torch.cdist(z, z, p=2)
        sim_i_j = torch.diag(pairwise_l2, batch_size)
        sim_j_i = torch.diag(pairwise_l2, -batch_size)
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        alignment = positive_samples.mean()

        # Uniformity uses squared L2 distance and excludes self + positive pairs.
        pairwise_l2_sq = pairwise_l2.pow(2)
        neg_mask = torch.ones((N, N), dtype=torch.bool, device=pairwise_l2_sq.device)
        neg_mask.fill_diagonal_(False)
        pos_idx = torch.arange(batch_size, device=pairwise_l2_sq.device)
        neg_mask[pos_idx, pos_idx + batch_size] = False
        neg_mask[pos_idx + batch_size, pos_idx] = False

        negative_samples_sq = pairwise_l2_sq[neg_mask]
        if negative_samples_sq.numel() == 0:
            uniformity = z.new_tensor(0.0)
        else:
            uniformity = torch.log(torch.exp(-2.0 * negative_samples_sq).mean() + 1e-8)
    
        return alignment.item(), uniformity.item()

    def _one_pair_contrastive_learning(
        self,
        cl_input_ids,
        cl_input_watch_times,
        core_anchor=None,
        top_k=None,
        compute_geom_metrics=False,
    ):
        '''
        contrastive learning given one pair sequences (batch)
        inputs: [batch1_augmented_data, batch2_augmentated_data]
        '''
        # cl_batch = torch.cat(inputs, dim=0)
        # cl_batch = cl_batch.to(self.device)
        if isinstance(cl_input_ids, list) and isinstance(cl_input_watch_times, list):
            cl_input_ids = torch.cat(cl_input_ids, dim=0).to(self.device)
            cl_input_watch_times = torch.cat(cl_input_watch_times, dim=0).to(self.device)

        cl_sequence_output = self.model.transformer_encoder(cl_input_ids, cl_input_watch_times)
        mask = (cl_input_ids > 0) # [B, seq_len]
        # # 短期兴趣部分（mask最近30个item）
        # short_mask = (torch.arange(self.args.max_seq_length, device=self.device) >= self.args.max_seq_length - 30) & mask
        # # 中长期兴趣部分
        # long_mask = ~short_mask & mask
        # short_mask, long_mask = short_mask.unsqueeze(-1).float(), long_mask.unsqueeze(-1).float() # [B, seq_len, 1]
        mask = mask.unsqueeze(-1).float()
        batch_size = cl_input_ids.shape[0] // 2

        if top_k is None:
            top_k = getattr(self.args, 'cl_retrieve_topk', 50)

        if core_anchor is None:
            cl_sequence_repr = (cl_sequence_output * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            # short_term_repr = (cl_sequence_output * short_mask).sum(1) / short_mask.sum(1).clamp(min=1.0)
            # long_term_repr = (cl_sequence_output * long_mask).sum(1) / long_mask.sum(1).clamp(min=1.0)
        else:
            if core_anchor.size(0) == batch_size:
                expanded_anchor = torch.cat([core_anchor, core_anchor], dim=0)
            elif core_anchor.size(0) == cl_sequence_output.size(0):
                expanded_anchor = core_anchor
            else:
                raise ValueError(
                    f"core_anchor batch mismatch: got {core_anchor.size(0)}, expected {batch_size} or {cl_sequence_output.size(0)}"
                )
            cl_sequence_repr = self._pool_with_anchor_topk(cl_sequence_output, mask, expanded_anchor, top_k)

        # 在对比学习中（如 SimCLR），通常会在表示后加一个非线性投影头（MLP）再计算对比损失，以避免表示空间被任务主目标破坏。
        cl_output_for_nce = cl_sequence_repr
        if hasattr(self, 'projection'):
            cl_output_for_nce = self.projection(cl_output_for_nce)
        cl_output_slice = torch.split(cl_output_for_nce, batch_size)
        cl_loss = self.cf_criterion(cl_output_slice[0], cl_output_slice[1])
        align_proj, uniform_proj = None, None
        if compute_geom_metrics:
            with torch.no_grad():
                align_proj, uniform_proj = self._projection_geom_metrics(cl_output_slice[0], cl_output_slice[1])

        # cl_short_output_slice = torch.split(short_term_repr, batch_size)
        # cl_long_output_slice = torch.split(long_term_repr, batch_size)
        # cl_short_loss = self.cf_criterion(cl_short_output_slice[0], cl_short_output_slice[1])
        # long_mask_bool = long_mask.squeeze(-1).bool().any(dim=1)              # [2B]
        # valid_long = long_mask_bool[:batch_size] & long_mask_bool[batch_size:] # [B]
        # cl_long_loss = self.cf_criterion(cl_long_output_slice[0][valid_long],
        #                                  cl_long_output_slice[1][valid_long])
        # cl_loss = cl_short_loss + cl_long_loss

        # Return pre-projection sequence representations for core alignment.
        return cl_loss, cl_output_slice[0], cl_output_slice[1], align_proj, uniform_proj

    def iteration(self, epoch, dataloader, full_sort=True, train=True):

        str_code = "train" if train else "test"

        # Setting the tqdm progress bar

        if train:
            self.model.train()
            current_cf_weight = self._get_current_cf_weight(epoch)
            rec_avg_loss = 0.0
            cl_individual_avg_losses = [0.0 for i in range(self.total_augmentaion_pairs)]
            cl_sum_avg_loss = 0.0
            core_sum_avg_loss = 0.0
            joint_avg_loss = 0.0
            align_proj_sum = 0.0
            uniform_proj_sum = 0.0
            geom_monitor_steps = 0

            print(f"rec dataset length: {len(dataloader)}")
            rec_cf_data_iter = tqdm(enumerate(dataloader), total=len(dataloader))

            for i, (rec_batch, cl_batches) in rec_cf_data_iter:
                '''
                rec_batch shape: key_name x batch_size x feature_dim
                cl_batches shape: 
                    list of n_views x batch_size x feature_dim tensors
                '''
                # 0. batch_data will be sent into the device(GPU or CPU)
                rec_batch = tuple(t.to(self.device) for t in rec_batch)
                _, input_ids, input_watch_times, target_pos, target_neg, _, target_pos_scores = rec_batch[:7]

                # ---------- recommendation task ---------------#
                sequence_output = self.model.transformer_encoder(input_ids, input_watch_times)
                pos_confidence = target_pos_scores[:, :, 2]
                rec_loss = self.cross_entropy(sequence_output, target_pos, target_neg, pos_confidence)
                # 只计算最后一个位置的 loss
                # rec_loss = self.cross_entropy(sequence_output[:, -1:], target_pos[:, -1:], target_neg[:, -1:])

                core_window_size = getattr(self.args, 'cl_core_window_size', 30)
                cl_top_k = getattr(self.args, 'cl_retrieve_topk', 50)
                lambda_core = getattr(self.args, 'lambda_core', 0.01)
                core_anchor = self._sample_random_core_anchor(sequence_output, input_ids, core_window_size).detach()

                # ---------- contrastive learning task -------------#
                cl_losses, core_losses = [], []
                for cl_batch in cl_batches:
                    cl_input_ids, cl_input_watch_times = cl_batch
                    monitor_geom = True
                    cl_loss, cl_output_0, cl_output_1, align_proj, uniform_proj = self._one_pair_contrastive_learning(
                        cl_input_ids,
                        cl_input_watch_times,
                        core_anchor=core_anchor,
                        top_k=cl_top_k,
                        compute_geom_metrics=monitor_geom,
                    )
                    cl_losses.append(cl_loss)
                    if align_proj is not None and uniform_proj is not None:
                        align_proj_sum += align_proj
                        uniform_proj_sum += uniform_proj
                        geom_monitor_steps += 1
                    # core_loss_0 = 1.0 - F.cosine_similarity(cl_output_0, core_anchor, dim=-1)
                    # core_loss_1 = 1.0 - F.cosine_similarity(cl_output_1, core_anchor, dim=-1)
                    # core_losses.append(0.5 * (core_loss_0.mean() + core_loss_1.mean()))


                joint_loss = self.args.rec_weight * rec_loss
                for cl_loss in cl_losses:
                    joint_loss += current_cf_weight * cl_loss
                for core_loss in core_losses:
                    joint_loss += lambda_core * core_loss
                self.optim.zero_grad()
                joint_loss.backward()
                # rec_loss.backward()
                self.optim.step()

                rec_avg_loss += rec_loss.item()

                for pair_idx, cl_loss in enumerate(cl_losses):
                    cl_individual_avg_losses[pair_idx] += cl_loss.item()
                    cl_sum_avg_loss += cl_loss.item()
                for core_loss in core_losses:
                    core_sum_avg_loss += core_loss.item()
                joint_avg_loss += joint_loss.item()


            post_fix = {
                "epoch": epoch,
                "cf_weight": '{:.6f}'.format(current_cf_weight),
                "rec_avg_loss": '{:.4f}'.format(rec_avg_loss / len(rec_cf_data_iter)),
                "joint_avg_loss": '{:.4f}'.format(joint_avg_loss / len(rec_cf_data_iter)),
                "cl_avg_loss": '{:.4f}'.format(cl_sum_avg_loss / (len(rec_cf_data_iter)*self.total_augmentaion_pairs)),
                "core_avg_loss": '{:.4f}'.format(core_sum_avg_loss / (len(rec_cf_data_iter)*self.total_augmentaion_pairs)),
                "align_proj_avg": '{:.4f}'.format(align_proj_sum / max(geom_monitor_steps, 1)),
                "uniform_proj_avg": '{:.4f}'.format(uniform_proj_sum / max(geom_monitor_steps, 1)),
                "geom_monitor_steps": geom_monitor_steps,
            }
            for i, cl_individual_avg_loss in enumerate(cl_individual_avg_losses):
                post_fix['cl_pair_'+str(i)+'_loss'] = '{:.4f}'.format(cl_individual_avg_loss / len(rec_cf_data_iter))

            if (epoch + 1) % self.args.log_freq == 0:
                print(str(post_fix))

            with open(self.args.log_file, 'a') as f:
                f.write(str(post_fix) + '\n')

        else:
            rec_data_iter = tqdm(enumerate(dataloader),
                                  desc="Recommendation EP_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}")
            self.model.eval()

            pred_list = None

            if full_sort:
                answer_list = None
                length_list = None
                inference_time = 0
                start_time = time.time()
                for i, batch in rec_data_iter:
                    # 0. batch_data will be sent into the device(GPU or cpu)
                    if isinstance(batch, (list, tuple)) and len(batch) == 2 and isinstance(batch[1], dict):
                        batch = batch[0]
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, input_ids, input_watch_times, target_pos, target_neg, answers, target_pos_scores = batch
                    gate_score = None
                    if getattr(self.args, 'log_gate_score', False) and getattr(self, 'gate_visualizer', None) is not None:
                        recommend_output, gate_score = self.model.transformer_encoder(input_ids, input_watch_times, ret_scores=True)
                    else:
                        recommend_output = self.model.transformer_encoder(input_ids, input_watch_times)
                    recommend_output = recommend_output[:, -1, :]
                    # recommendation results
                    rating_pred = self.predict_full(recommend_output)
                    inference_time += time.time() - start_time

                    batch_lengths = torch.sum(input_ids > 0, dim=1).cpu().numpy()
                    if gate_score is not None:
                        mask = (input_ids > 0)
                        self.gate_visualizer.record(
                            epoch,
                            user_ids,
                            input_ids,
                            input_watch_times[:, :, 1],
                            gate_score,
                            mask,
                        )


                    rating_pred = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_ids.cpu().numpy()
                    rating_pred[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                    # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
                    # argpartition T: O(n)  argsort O(nlogn)
                    ind = np.argpartition(rating_pred, -20)[:, -20:]
                    arr_ind = rating_pred[np.arange(len(rating_pred))[:, None], ind]
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred)), ::-1]
                    batch_pred_list = ind[np.arange(len(rating_pred))[:, None], arr_ind_argsort]

                    if i == 0:
                        pred_list = batch_pred_list
                        answer_list = answers.cpu().data.numpy()
                        length_list = batch_lengths
                    else:
                        pred_list = np.append(pred_list, batch_pred_list, axis=0)
                        answer_list = np.append(answer_list, answers.cpu().data.numpy(), axis=0)
                        length_list = np.append(length_list, batch_lengths, axis=0)
                    
                    start_time = time.time()
                print(f"Full sort inference time for epoch {epoch}: {inference_time:.2f} seconds\
                      user num: {len(pred_list)}, average time per user: {inference_time/len(pred_list):.6f} seconds")
                return self.get_full_sort_score(epoch, answer_list, pred_list, lengths=length_list)
            else:
                return NotImplementedError("Sample evaluation is not implemented in CoSeRecTrainer, please set full_sort=True for evaluation.")


class CoSeRecAdjustmentTrainer(CoSeRecTrainer):

    def __init__(self, model,
                 train_dataloader,
                 eval_dataloader,
                 test_dataloader,
                 args):
        super(CoSeRecAdjustmentTrainer, self).__init__(
            model,
            train_dataloader,
            eval_dataloader,
            test_dataloader,
            args
        )

    def set_stage(self, stage):
        """Set the current training stage to control training behavior."""
        assert stage in {'rec', 'adjustment', 'joint'}, "Stage must be 'rec', 'adjustment', or 'joint'"
        if hasattr(self.train_dataloader.dataset, 'set_stage'):
            self.train_dataloader.dataset.set_stage(stage)
        if hasattr(self.eval_dataloader.dataset, 'set_stage'):
            self.eval_dataloader.dataset.set_stage(stage)
        if hasattr(self.test_dataloader.dataset, 'set_stage'):
            self.test_dataloader.dataset.set_stage(stage)

    def copy_weights_to_sasrec(self):
        if not hasattr(self.model, 'adj_head') or self.model.adj_head is None:
            print('Error: adjustment head not found, cannot copy weights to sasrec')
            return
        if hasattr(self.model, 'rec_head') and self.model.rec_head is not None:
            self.model.rec_head.layer[0].load_state_dict(self.model.adj_head.layer[0].state_dict())
            print('copy weights from adjustment head to sasrec rec head')
        else:
            self.model.item_encoder.layer[-1].load_state_dict(self.model.adj_head.layer[0].state_dict())
            print('Error: copy weights from adjustment head to sasrec item encoder last layer')

    def train_adjustment_epoch(self, epoch, timer):
        self.model.train()
        total_loss = 0.0
        total_steps = 0
        aggregate_metrics = {}
        timer.start()
        for batch in self.train_dataloader:
            adj_batch = self._extract_adjustment_batch(batch)
            if adj_batch is None:
                continue
            timer.stop()
            # print('-dataloader time: {:.6f} seconds'.format(timer.elapsed))
            loss, metrics = self._adjustment_step(adj_batch, train=True, timer=timer)
            # print('-adjustment step time: {:.6f} seconds'.format(timer.elapsed))
            timer.start()
            total_loss += loss.item()
            total_steps += 1
            timer.stop()
            for key, value in metrics.items():
                aggregate_metrics[key] = aggregate_metrics.get(key, 0.0) + value
            timer.start()
        averaged = {
            'loss': total_loss / max(total_steps, 1)
        }
        timer.stop()
        for key, value in aggregate_metrics.items():
            averaged[key] = value / max(total_steps, 1)
        if (epoch + 1) % self.args.log_freq == 0:
            print(f'[Adj Stage1][Epoch {epoch}] {averaged}')
        return averaged

    def eval_adjustment_epoch(self, epoch):
        self.model.eval()
        total_loss = 0.0
        total_steps = 0
        aggregate_metrics = {}
        with torch.no_grad():
            for batch in self.eval_dataloader:
                adj_batch = self._extract_adjustment_batch(batch)
                if adj_batch is None:
                    continue
                loss, metrics = self._adjustment_step(adj_batch, train=False)
                total_loss += loss.item()
                total_steps += 1
                for key, value in metrics.items():
                    aggregate_metrics[key] = aggregate_metrics.get(key, 0.0) + value

        averaged = {
            'loss': total_loss / max(total_steps, 1)
        }
        for key, value in aggregate_metrics.items():
            averaged[key] = value / max(total_steps, 1)
        if (epoch + 1) % self.args.log_freq == 0:
            print(f'[Adj Stage1][Epoch {epoch}] valid: {averaged}')
        return averaged

    def train(self, epoch):
        self.iteration(epoch, self.train_dataloader, train=True)

    def iteration(self, epoch, dataloader, full_sort=True, train=True):
        if not train:
            return super().iteration(epoch, dataloader, full_sort=full_sort, train=train)

        self.model.train()
        current_cf_weight = self._get_current_cf_weight(epoch)
        rec_avg_loss = 0.0
        cl_individual_avg_losses = [0.0 for _ in range(self.total_augmentaion_pairs)]
        cl_sum_avg_loss = 0.0
        core_sum_avg_loss = 0.0
        adj_avg_loss = 0.0
        joint_avg_loss = 0.0
        align_proj_sum = 0.0
        uniform_proj_sum = 0.0
        geom_monitor_steps = 0

        print(f"rec dataset length: {len(dataloader)}")
        rec_cf_data_iter = tqdm(enumerate(dataloader), total=len(dataloader))
        for step_idx, batch in rec_cf_data_iter:
            if len(batch) == 3:
                rec_batch, cl_batches, adj_batch = batch
            else:
                rec_batch, cl_batches = batch
                adj_batch = None
            rec_batch = tuple(t.to(self.device) for t in rec_batch)
            _, input_ids, input_watch_times, target_pos, target_neg, _, target_pos_scores = rec_batch[:7]

            sequence_output = self.model.transformer_encoder(input_ids, input_watch_times)
            pos_confidence = target_pos_scores[:, :, 2]
            rec_loss = self.cross_entropy(sequence_output, target_pos, target_neg, pos_confidence)

            core_window_size = self.args.cl_core_window_size # 30
            # core_window_size = 20
            cl_top_k = self.args.cl_retrieve_topk # 50
            # cl_top_k = 60
            lambda_core = self.args.lambda_core # 0.01
            # core_anchor = self._sample_random_core_anchor(sequence_output, input_ids, core_window_size).detach()
            # core_anchor = self._sample_random_core_anchor(sequence_output, input_ids, core_window_size)

            cl_losses, core_losses = [], []
            for cl_batch in cl_batches:
                cl_input_ids, cl_input_watch_times = cl_batch
                monitor_geom = False # 监控两个指标（均匀性和一致性）
                cl_loss, cl_output_0, cl_output_1, align_proj, uniform_proj = self._one_pair_contrastive_learning(
                    cl_input_ids,
                    cl_input_watch_times,
                    # core_anchor=core_anchor.detach(),
                    top_k=cl_top_k,
                    compute_geom_metrics=monitor_geom,
                )
                cl_losses.append(cl_loss)
                if align_proj is not None and uniform_proj is not None:
                    align_proj_sum += align_proj
                    uniform_proj_sum += uniform_proj
                    geom_monitor_steps += 1
                # core_loss_0 = self.cf_criterion(cl_output_0.detach(), core_anchor) # 增强后的质量更好，所以只反向传播增强后的 core loss
                # core_loss_1 = self.cf_criterion(cl_output_1.detach(), core_anchor)
                # lambda_core = 0.1
                # core_loss_0 = 1.0 - F.cosine_similarity(cl_output_0, core_anchor.detach(), dim=-1)
                # core_loss_1 = 1.0 - F.cosine_similarity(cl_output_1, core_anchor.detach(), dim=-1)
                # core_loss_0 = 1.0 - F.cosine_similarity(cl_output_0.detach(), core_anchor, dim=-1)
                # core_loss_1 = 1.0 - F.cosine_similarity(cl_output_1.detach(), core_anchor, dim=-1)
                # core_losses.append(0.5 * (core_loss_0.mean() + core_loss_1.mean()))

            adj_loss = None
            adj_metrics = {}
            adj_batch = self._extract_adjustment_batch(adj_batch)
            if adj_batch is not None:
                adj_loss, adj_metrics = self._adjustment_step(adj_batch, train=False)

            joint_loss = self.args.rec_weight * rec_loss
            for cl_loss in cl_losses:
                joint_loss = joint_loss + current_cf_weight * cl_loss
            for core_loss in core_losses:
                joint_loss = joint_loss + lambda_core * core_loss
            if adj_loss is not None:
                joint_loss = joint_loss + self.args.adj_weight * adj_loss

            self.optim.zero_grad()
            joint_loss.backward()
            self.optim.step()

            rec_avg_loss += rec_loss.item()
            if adj_loss is not None:
                adj_avg_loss += adj_loss.item()
            for idx, cl_loss in enumerate(cl_losses):
                cl_individual_avg_losses[idx] += cl_loss.item()
                cl_sum_avg_loss += cl_loss.item()
            for core_loss in core_losses:
                core_sum_avg_loss += core_loss.item()
            joint_avg_loss += joint_loss.item()

        post_fix = {
            "epoch": epoch,
            "cf_weight": '{:.6f}'.format(current_cf_weight),
            "rec_avg_loss": '{:.4f}'.format(rec_avg_loss / len(rec_cf_data_iter)),
            "adj_avg_loss": '{:.4f}'.format(adj_avg_loss / max(len(rec_cf_data_iter), 1)),
            "joint_avg_loss": '{:.4f}'.format(joint_avg_loss / len(rec_cf_data_iter)),
            "cl_avg_loss": '{:.4f}'.format(cl_sum_avg_loss / (len(rec_cf_data_iter) * self.total_augmentaion_pairs)),
            "core_avg_loss": '{:.4f}'.format(core_sum_avg_loss / (len(rec_cf_data_iter) * self.total_augmentaion_pairs)),
            "align_proj_avg": '{:.4f}'.format(align_proj_sum / max(geom_monitor_steps, 1)),
            "uniform_proj_avg": '{:.4f}'.format(uniform_proj_sum / max(geom_monitor_steps, 1)),
            "geom_monitor_steps": geom_monitor_steps,
        }
        if adj_metrics:
            post_fix.update({
                "adj_recall@10": '{:.4f}'.format(adj_metrics.get('recall@10', 0.0)),
                "adj_ndcg@10": '{:.4f}'.format(adj_metrics.get('ndcg@10', 0.0)),
            })
        for idx, cl_individual_avg_loss in enumerate(cl_individual_avg_losses):
            post_fix['cl_pair_' + str(idx) + '_loss'] = '{:.4f}'.format(cl_individual_avg_loss / len(rec_cf_data_iter))

        # if (epoch + 1) % self.args.log_freq == 0:
        #     print(str(post_fix))

        # with open(self.args.log_file, 'a') as f:
        #     f.write(str(post_fix) + '\n')

    def _adjustment_step(self, batch, train=False, timer=None):
        if timer is None:
            timer = chronometer.Chronometer()
        timer.start()
        noise_items = batch['noise_items'].to(self.device)
        noise_time_ids = batch['noise_time_ids'].to(self.device)
        positive_items = batch['positive_items'].to(self.device)
        noise_mask = batch['noise_mask'].to(self.device)
        noise_labels = batch['noise_labels'].to(self.device)

        sequence_output = self.model(noise_items, noise_time_ids)
        logits = self.model.get_logits(sequence_output)
        timer.stop()
        loss, metrics = self._compute_adj_loss_and_metrics(logits, positive_items, noise_mask, noise_labels, timer=timer)

        if train:
            timer.start()
            self.optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optim.step()
            timer.stop()

        return loss, metrics

    def _extract_adjustment_batch(self, batch):
        if batch is None or self.args.use_item_adjustment is False:
            return None
        if isinstance(batch, dict):
            return batch
        if isinstance(batch, (list, tuple)):
            for entry in batch:
                if isinstance(entry, dict) and 'noise_items' in entry:
                    return entry
        return None

    def _compute_adj_loss_and_metrics(self, logits, targets, noise_mask, noise_labels, timer=None):
        timer.start()
        active_mask = noise_mask > 0.5
        if active_mask.any():
            masked_logits = logits[active_mask]
            masked_targets = targets[active_mask]
            loss = F.cross_entropy(masked_logits, masked_targets, reduction='mean')
            timer.stop()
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

    def _type_metrics(self, predictions, targets, labels):
        metrics = {}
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
