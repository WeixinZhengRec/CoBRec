# -*- coding: utf-8 -*-
"""Entry point for joint SASRec + item-adjustment training."""

import os
import argparse
import time
import numpy as np
import torch

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from datasets import (
    RecWithAdjustmentDataset,
    build_watch_time_stats,
    clean_data,
)
from models import SASRecWithAdjustmentModel, OfflineItemSimilarity, OnlineItemSimilarity
from trainers import CoSeRecAdjustmentTrainer, AccumulatingChronometer
from utils import EarlyStopping, get_user_seqs, check_path, set_seed, generate_test_neg_items, GateScoreVisualizer


def show_args_info(args):
    print("--------------------Configure Info:------------")
    for arg in vars(args):
        print(f"{arg:<30} : {getattr(args, arg):>35}")


def parse_args():
    parser = argparse.ArgumentParser()
    # system args
    parser.add_argument('--data_dir', default='../data/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='Sports_and_Outdoors', type=str)
    parser.add_argument('--do_eval', action='store_true')
    parser.add_argument('--model_idx', default=0, type=int)
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--full_sort', action='store_true')
    parser.add_argument('--num_test_negatives', type=int, default=100)
    parser.add_argument('--log_gate_score', action='store_true')
    parser.add_argument('--gate_score_dir', type=str, default='visual/')

    # data augmentation args
    parser.add_argument('--noise_ratio', default=0.0, type=float)
    parser.add_argument('--training_data_ratio', default=1.0, type=float)
    parser.add_argument('--augment_threshold', default=5, type=int)
    parser.add_argument('--similarity_model_name', default='ItemCF_IUF', type=str)
    parser.add_argument('--augmentation_warm_up_epoches', type=float, default=160)
    parser.add_argument('--base_augment_type', default='random', type=str)
    parser.add_argument('--augment_type_for_short', default='SIM', type=str)
    parser.add_argument('--use_item_adjustment', action='store_true')
    parser.add_argument('--tao', type=float, default=0.2)
    parser.add_argument('--gamma', type=float, default=0.7)
    parser.add_argument('--beta', type=float, default=0.2)
    parser.add_argument('--substitute_rate', type=float, default=0.5)
    parser.add_argument('--insert_rate', type=float, default=0.7)
    parser.add_argument('--mask_score_threshold', type=float, default=2)
    parser.add_argument('--substitute_score_threshold', type=float, default=2)
    parser.add_argument('--insert_score_threshold', type=float, default=2)
    parser.add_argument('--max_insert_num_per_pos', type=int, default=1)

    # contrastive learning args
    parser.add_argument('--temperature', default=1.0, type=float)
    parser.add_argument('--n_views', default=2, type=int)
    parser.add_argument('--cl_core_window_size', default=30, type=int)
    parser.add_argument('--cl_retrieve_topk', default=50, type=int)
    parser.add_argument('--lambda_core', default=0.01, type=float)

    # model args
    parser.add_argument('--model_name', default='CoSeRecJoint', type=str)
    parser.add_argument('--hidden_size', type=int, default=64)
    parser.add_argument('--num_hidden_layers', type=int, default=2)
    parser.add_argument('--num_attention_heads', default=2, type=int)
    parser.add_argument('--hidden_act', default='gelu', type=str)
    parser.add_argument('--attention_probs_dropout_prob', type=float, default=0.5)
    parser.add_argument('--hidden_dropout_prob', type=float, default=0.5)
    parser.add_argument('--initializer_range', type=float, default=0.02)
    parser.add_argument('--max_seq_length', default=100, type=int)
    parser.add_argument('--watch_time_dropout_prob', type=float, default=0.1) # 默认0.1

    # train args
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--log_freq', type=int, default=1)
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--wo_time_adaptive', action='store_true')
    parser.add_argument('--wo_wcs_cgae', action='store_true',
                        help='Replace WCS features used by CGAE with a neutral constant while keeping the gate structure.')
    parser.add_argument('--cf_weight', type=float, default=0.1)
    parser.add_argument('--rec_weight', type=float, default=1.0)
    parser.add_argument('--rec_loss_type', type=str, default='bce', choices=['bce', 'ce'],
                        help='recommendation loss type: sampled BCE or full-table CE')
    parser.add_argument('--use_dynamic_cf_weight', action='store_true',
                        help='Use half-sine cf_weight schedule peaking at cf_peak_epoch and decaying to 0 at 2*cf_peak_epoch.')
    parser.add_argument('--cf_peak_epoch', type=int, default=80,
                        help='Peak epoch of dynamic cf_weight schedule (half-sine).')
    parser.add_argument('--cf_peak_weight', type=float, default=-1.0,
                        help='Peak cf_weight for dynamic schedule; <=0 means using --cf_weight as peak.')

    # time modeling
    parser.add_argument('--enable_time_model', action='store_true')
    parser.add_argument('--enable_watch_time_gate', action='store_true')
    parser.add_argument('--enable_diff_time_model', action='store_true')

    # optimization
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--adam_beta1', type=float, default=0.9)
    parser.add_argument('--adam_beta2', type=float, default=0.999)

    # adjustment task
    parser.add_argument('--adj_noise_ratio', default=0.15, type=float)
    parser.add_argument('--adj_insert_portion', default=0.5, type=float)
    parser.add_argument('--adj_substitute_keep_prob', default=0.2, type=float)
    parser.add_argument('--adj_stage1_epochs', default=-1, type=int)
    parser.add_argument('--adj_weight', default=0.1, type=float)

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    check_path(args.output_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    print("Using Cuda:", torch.cuda.is_available())
    args.data_file = args.data_dir + args.data_name + '.txt'
    if args.enable_watch_time_gate:
        args.checkpoint_for_adjustment = os.path.join(args.output_dir, args.model_name + '_' + args.data_name + '_' + str(args.adj_stage1_epochs) + '_share_qk_frozenb_tanhproj.pt')
    else:
        args.checkpoint_for_adjustment = os.path.join(args.output_dir, args.model_name + '_' + args.data_name + '_' + str(args.adj_stage1_epochs) + '_share_wo_time_gate_qk_frozenb_tanhproj.pt')

    if 'KuaiSAR' in args.data_file:
        ucore = args.data_name.split('.')[0].split('/')[-1].split('-')[-2]
        icore = args.data_name.split('.')[0].split('/')[-1].split('-')[-1]
        args.data_file = f'/home/zwx/codes/SR/dataset/KuaiSAR/data/cleaned/ours-{ucore}-{icore}.txt'
        print(f"KuaiSAR dataset detected. Updated data_file path to {args.data_file}")
    elif 'KuaiRec' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/KuaiRec/data/cleaned/ours-u5-i5.txt'
    elif 'KuaiRand' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/KuaiRand-27K/data/cleaned/ours-u10-i10.txt'
    elif 'UniKRec' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/UniKRec/data/cleaned/ours-u5-i5.txt'
    elif 'TsinghuaU' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/TsinghuaU/data/cleaned/ours-u5-i5.txt'

    user_seq, max_item, valid_rating_matrix, test_rating_matrix = get_user_seqs(args.data_file)
    user_seq = clean_data(user_seq, max_seq_length=args.max_seq_length, holdout=2)

    args.item_size = max_item + 2
    args.mask_id = max_item + 1

    # test_neg_items = None
    # if not args.full_sort:
    #     test_neg_items = generate_test_neg_items(user_seq, args.item_size, args.num_test_negatives)

    args_str = f'{args.model_name}-{args.data_name}-{args.model_idx}'
    args.log_file = os.path.join(args.output_dir, args_str + '.txt')

    show_args_info(args)

    with open(args.log_file, 'a') as f:
        f.write(str(args) + '\n')

    stats = build_watch_time_stats(user_seq, max_seq_length=args.max_seq_length, holdout=2)
    args.item_time_stats = stats['item_time_stats']
    args.user_time_stats = stats['user_time_stats']
    args.item_mean_bias_stats = stats['item_mean_bias_stats']
    args.user_mean_bias_stats = stats['user_mean_bias_stats']
    args.global_item_mean_bias_stats = stats['global_item_mean_bias_stats']
    args.global_user_mean_bias_stats = stats['global_user_mean_bias_stats']
    args.global_item_time_stats = stats['global_time_stats']['item_level']
    args.global_user_time_stats = stats['global_time_stats']['user_level']
    args.train_matrix = valid_rating_matrix

    checkpoint = args_str + '.pt'
    args.checkpoint_path = os.path.join(args.output_dir, checkpoint)

    model = SASRecWithAdjustmentModel(args=args)
    if args.use_item_adjustment:
        args.item_adjustment_model = model
    else:
        args.item_adjustment_model = None

    args.online_similarity_model = None
    args.offline_similarity_model = None
    if args.item_adjustment_model is None or args.wo_time_adaptive is True:
        # online_similarity_model = OnlineItemSimilarity(item_size=args.item_size)
        # args.online_similarity_model = online_similarity_model
        args.similarity_model_path = os.path.join(
            args.data_dir,
            args.data_name + '_' + args.similarity_model_name + '_similarity.pkl'
        )
        offline_similarity_model = OfflineItemSimilarity(
            data_file=args.data_file,
            similarity_path=args.similarity_model_path,
            model_name=args.similarity_model_name,
            dataset_name=args.data_name
        )
        args.offline_similarity_model = offline_similarity_model

    train_dataset = RecWithAdjustmentDataset(
        args,
        user_seq[:int(len(user_seq) * args.training_data_ratio)],
        data_type='train',
        similarity_model_type='offline'
    )
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size)

    eval_dataset = RecWithAdjustmentDataset(
        args,
        user_seq,
        data_type='valid',
        similarity_model_type='offline'
    )
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size)

    test_dataset = RecWithAdjustmentDataset(
        args,
        user_seq,
        data_type='test',
        similarity_model_type='offline'
    )
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)

    trainer = CoSeRecAdjustmentTrainer(
        model,
        train_dataloader,
        eval_dataloader,
        test_dataloader,
        args,
    )

    if args.do_eval:
        trainer.args.train_matrix = test_rating_matrix
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        print(f'Load model from {args.checkpoint_path} for test!')
        print('scale:', [torch.nn.functional.sigmoid(param).item() for name, param in trainer.model.named_parameters() if 'scale' in name])
        trainer.test(0, full_sort=args.full_sort)
        return

    # 先load，没有再train，避免每次都训练调整任务浪费时间
    if args.use_item_adjustment and args.checkpoint_for_adjustment and os.path.exists(args.checkpoint_for_adjustment):
        print(f"Loading checkpoint from {args.checkpoint_for_adjustment} for adjustment task...")
        trainer.load(args.checkpoint_for_adjustment, load_optimizer=True)
    elif args.adj_stage1_epochs > 0 and args.use_item_adjustment:
        print('Stage1: train adjustment task')
        trainer.set_stage('adjustment')
        # early_stopping = EarlyStopping(args.checkpoint_for_adjustment, patience=40, verbose=True)
        timer = AccumulatingChronometer()
        for epoch in range(args.adj_stage1_epochs):
            timer.reset()
            trainer.train_adjustment_epoch(epoch, timer=timer)
            print(f"Epoch {epoch} adjustment training time: {timer.elapsed:.6f} seconds")
            scores = trainer.eval_adjustment_epoch(epoch)
            # if epoch % 10 == 0:
            #     print('scale:', [torch.nn.functional.sigmoid(param).item() for name, param in trainer.model.named_parameters() if 'scale' in name])
        trainer.save(args.checkpoint_for_adjustment,save_optimizer=True)

    print('Stage2: train recommendation + adjustment')
    trainer.set_stage('rec')
    trainer.copy_weights_to_sasrec()
    # if args.use_item_adjustment:
    #     # 冻结scale权重为不可训练，避免被调整任务破坏
    #     for name, param in trainer.model.named_parameters():
    #         if 'scale' in name:
    #             param.requires_grad = False
    #     print('After copying weights to SASRec, frozen scale parameters:')
    #     for name, param in trainer.model.named_parameters():
    #         if 'scale' in name:
    #             print(f'  {name}: {param.requires_grad}, value={torch.nn.functional.sigmoid(param).item()}')
    early_stopping = EarlyStopping(args.checkpoint_path, patience=40, verbose=True)
    test_epoch = 60 if args.adj_stage1_epochs < 0 else 0
    for epoch in range(args.epochs):
        train_time_start = time.time()
        trainer.train(epoch)
        print(f"Epoch {epoch} training time: {time.time() - train_time_start:.6f} seconds")
        trainer.args.train_matrix = valid_rating_matrix
        print('---------------Evaluate on valid_rating_matrix!-------------------')
        # print('scale:', [torch.nn.functional.sigmoid(param).item() for name, param in trainer.model.named_parameters() if 'scale' in name])
        scores, _ = trainer.valid(epoch, full_sort=args.full_sort)
        early_stopping(np.array(scores[4:5]), trainer.model)
        if epoch >= test_epoch:
            trainer.args.train_matrix = test_rating_matrix
            print('---------------Change to test_rating_matrix!-------------------')
            trainer.test(epoch, full_sort=args.full_sort)
        if early_stopping.early_stop:
            print('Early stopping in recommendation stage')
            # load the best model
            trainer.model.load_state_dict(torch.load(args.checkpoint_path))
            scores, result_info = trainer.test(epoch, full_sort=args.full_sort)
            break

    print(args_str)
    print(result_info)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')

if __name__ == '__main__':
    main()
