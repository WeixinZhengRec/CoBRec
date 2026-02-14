# -*- coding: utf-8 -*-
"""Entry point for training the reverse-noise item adjustment model."""

import argparse
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from datasets import ItemAdjustmentDataset
from item_adjustment_trainer import ItemAdjustmentTrainer
from models import ItemAdjustmentModel
from utils import EarlyStopping, check_path, get_user_seqs, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Train item adjustment model with reverse noise')

    parser.add_argument('--data_dir', default='../data/', type=str)
    parser.add_argument('--data_name', default='Sports_and_Outdoors', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--model_idx', default=0, type=int)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', default='0', type=str)

    # noise construction
    parser.add_argument('--noise_ratio', default=0.15, type=float,
                        help='Target proportion of noisy nodes per sequence.')
    parser.add_argument('--insert_portion', default=0.5, type=float,
                        help='Portion of noisy nodes allocated to reverse-insert.')
    parser.add_argument('--substitute_keep_prob', default=0.2, type=float,
                        help='Probability of keeping the original item under reverse-substitute (cf. BERT fallback ratios).')

    # model hyperparameters
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--num_hidden_layers', type=int, default=2)
    parser.add_argument('--num_attention_heads', type=int, default=2)
    parser.add_argument('--hidden_act', default='gelu', type=str)
    parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.2)
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.2)
    parser.add_argument('--initializer_range', type=float, default=0.02)
    parser.add_argument('--max_seq_length', type=int, default=100)

    # optimisation
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--adam_beta1', type=float, default=0.9)
    parser.add_argument('--adam_beta2', type=float, default=0.999)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--log_freq', type=int, default=1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--easy_stop_patience', type=int, default=40,
                        help='Number of epochs to wait for validation improvement before early stop. Set <=0 to disable.')
    parser.add_argument('--warmup_ratio', type=float, default=0.1,
                        help='Warmup steps as a fraction of total training updates.')
    parser.add_argument('--warmup_steps', type=int, default=-1,
                        help='Explicit number of warmup steps. Overrides ratio when non-negative.')

    return parser.parse_args()


def build_dataloaders(args: argparse.Namespace, user_seq, seed_offset: int = 0) -> DataLoader:
    train_dataset = ItemAdjustmentDataset(
        args,
        user_seq,
        data_type='train',
        noise_ratio=args.noise_ratio,
        insert_portion=args.insert_portion,
        substitute_keep_prob=args.substitute_keep_prob,
        random_seed=args.seed + seed_offset,
    )

    eval_dataset = ItemAdjustmentDataset(
        args,
        user_seq,
        data_type='valid',
        noise_ratio=args.noise_ratio,
        insert_portion=args.insert_portion,
        substitute_keep_prob=args.substitute_keep_prob,
        random_seed=args.seed + 997 + seed_offset,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=args.batch_size, shuffle=False)
    return train_loader, eval_loader


def main() -> None:
    args = parse_args()

    set_seed(args.seed)
    check_path(args.output_dir)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_id

    data_file = os.path.join(args.data_dir, args.data_name + '.txt')
    if 'KuaiSAR' in args.data_name:
        ucore = args.data_name.split('.')[0].split('/')[-1].split('-')[-2]
        icore = args.data_name.split('.')[0].split('/')[-1].split('-')[-1]
        data_file = f'/home/zwx/codes/SR/dataset/KuaiSAR/data/cleaned/ours-{ucore}-{icore}.txt'
        print(f"KuaiSAR dataset detected. Updated data_file path to {data_file}")
        # data_file = '/home/zwx/codes/SR/dataset/KuaiSAR/data/cleaned/ours-u20-i20.txt'
        args.attention_probs_dropout_prob = 0.1
        args.hidden_dropout_prob = 0.1
    elif 'KuaiRec' in args.data_name:
        data_file = '/home/zwx/codes/SR/dataset/KuaiRec/data/cleaned/ours-u5-i5.txt'
    elif 'KuaiRand' in args.data_name:
        data_file = '/home/zwx/codes/SR/dataset/KuaiRand-27k/data/cleaned/ours-u10-i10.txt'
    user_seq, max_item, _, _ = get_user_seqs(data_file)

    args.item_size = max_item + 2
    args.mask_id = max_item + 1
    train_loader, eval_loader = build_dataloaders(args, user_seq)

    model = ItemAdjustmentModel(args.item_size, args.hidden_size, args.num_hidden_layers,
                                args.num_attention_heads, args.hidden_act, args.attention_probs_dropout_prob,
                                args.hidden_dropout_prob, args.initializer_range, args.max_seq_length)
    trainer = ItemAdjustmentTrainer(model, train_loader, eval_loader, args)

    log_path = os.path.join(args.output_dir, f'ItemAdjust-{args.data_name}-{args.model_idx}.txt')
    checkpoint_path = os.path.join(args.output_dir, f'ItemAdjust-{args.data_name}-{args.model_idx}.pt')

    best_eval: Optional[float] = None
    easy_stop = None
    if args.easy_stop_patience > 0:
        easy_stop = EarlyStopping(checkpoint_path, patience=args.easy_stop_patience, verbose=True)

    for epoch in range(args.epochs):
        train_metrics = trainer.train_epoch(epoch)
        eval_metrics = trainer.evaluate(epoch)

        if epoch % args.log_freq == 0:
            print(f'[Epoch {epoch}] train: {train_metrics}')
            if eval_metrics:
                print(f'[Epoch {epoch}] valid: {eval_metrics}')

        eval_loss = eval_metrics.get('loss') if eval_metrics else None
        if eval_loss is not None:
            if best_eval is None or eval_loss < best_eval:
                best_eval = eval_loss
                if easy_stop is None:
                    torch.save(model.state_dict(), checkpoint_path)
            if easy_stop is not None:
                easy_stop(np.array([-eval_loss]), model)
                if easy_stop.early_stop:
                    print(f'EasyStop triggered at epoch {epoch}.')
                    break

        with open(log_path, 'a') as handle:
            handle.write(f'Epoch {epoch}\ttrain={train_metrics}\tvalid={eval_metrics}\n')

    if best_eval is None:
        torch.save(model.state_dict(), checkpoint_path)

    print(f'Training finished. Best validation loss: {best_eval}')
    print(f'Model checkpoint saved to {checkpoint_path}')


if __name__ == '__main__':
    main()
