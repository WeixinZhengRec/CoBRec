# -*- coding: utf-8 -*-

import os
import numpy as np
import random
import torch
import argparse

from torch.utils.data import DataLoader, RandomSampler, SequentialSampler

from datasets import RecWithContrastiveLearningDataset, build_watch_time_stats, clean_data

from trainers import CoSeRecTrainer
from models import SASRecModel, OfflineItemSimilarity, OnlineItemSimilarity, ItemAdjustmentModel
from utils import EarlyStopping, get_user_seqs, get_item2attribute_json, check_path, set_seed, generate_test_neg_items, GateScoreVisualizer

def show_args_info(args):
    print(f"--------------------Configure Info:------------")
    for arg in vars(args):
        print(f"{arg:<30} : {getattr(args, arg):>35}")

def main():
    parser = argparse.ArgumentParser()
    #system args
    parser.add_argument('--data_dir', default='../data/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='Sports_and_Outdoors', type=str)
    parser.add_argument('--do_eval', action='store_true')
    parser.add_argument('--model_idx', default=0, type=int, help="model idenfier 10, 20, 30...")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")
    parser.add_argument('--full_sort', action='store_true',
                        help='Use full-item ranking for evaluation instead of sampled negatives.')
    parser.add_argument("--num_test_negatives", type=int, default=100, help="number of negative samples for evaluation")
    parser.add_argument('--log_gate_score', action='store_true',
                        help='Log gate scores vs watch_time[1] each epoch during eval/test.')
    parser.add_argument('--gate_score_dir', type=str, default='visual/',
                        help='Directory to save gate score logs (defaults to output/<run>_gate).')

    #data augmentation args
    parser.add_argument('--noise_ratio', default=0.0, type=float, \
                        help="percentage of negative interactions in a sequence - robustness analysis")
    parser.add_argument('--training_data_ratio', default=1.0, type=float, \
                        help="percentage of training samples used for training - robustness analysis")
    parser.add_argument('--augment_threshold', default=6, type=int, \
                        help="control augmentations on short and long sequences.\
                        default:-1, means all augmentations types are allowed for all sequences.\
                        For sequence length < augment_threshold: Insert, and Substitute methods are allowed \
                        For sequence length > augment_threshold: Crop, Reorder, Substitute, and Mask \
                        are allowed.")
    parser.add_argument('--similarity_model_name', default='ItemCF_IUF', type=str, \
                        help="Method to generate item similarity score. choices: \
                        Random, ItemCF, ItemCF_IUF(Inverse user frequency), Item2Vec, LightGCN")
    parser.add_argument("--augmentation_warm_up_epoches", type=float, default=160, \
                        help="number of epochs to switch from \
                        memory-based similarity model to \
                        hybrid similarity model.")
    parser.add_argument('--base_augment_type', default='random', type=str, \
                        help="default data augmentation types. Chosen from: \
                        mask, crop, reorder, substitute, insert, random, \
                        combinatorial_enumerate (for multi-view).")
    parser.add_argument('--augment_type_for_short', default='SIM', type=str, \
                        help="data augmentation types for short sequences. Chosen from: \
                        SI, SIM, SIR, SIC, SIMR, SIMC, SIRC, SIMRC.")
    parser.add_argument('--use_item_adjustment', action='store_true', \
                        help="Load ItemAdjustmentModel to refine noise tokens during insert/substitute augmentations.")
    parser.add_argument("--tao", type=float, default=0.6, help="crop ratio for crop operator")
    parser.add_argument("--gamma", type=float, default=0.7, help="mask ratio for mask operator") # 0.7 0.5
    parser.add_argument("--beta", type=float, default=0.2, help="reorder ratio for reorder operator") # 0.2
    parser.add_argument("--substitute_rate", type=float, default=0.5, \
                        help="substitute ratio for substitute operator") # 0.1 0.8
    parser.add_argument("--insert_rate", type=float, default=0.7, \
                        help="insert ratio for insert operator") # 0.4 0.3
    parser.add_argument("--mask_score_threshold", type=float, default=3, \
                        help="confidence threshold for score-driven masking") # 0.4
    parser.add_argument("--substitute_score_threshold", type=float, default=3, \
                        help="confidence threshold for score-driven substitution") # 0.4
    parser.add_argument("--insert_score_threshold", type=float, default=3, \
                        help="confidence threshold for score-driven insertion") # 0.8
    parser.add_argument("--max_insert_num_per_pos", type=int, default=1, \
                        help="maximum insert items per position for insert operator - not studied")

    ## contrastive learning task args
    parser.add_argument('--temperature', default= 1.0, type=float,
                        help='softmax temperature (default:  1.0) - not studied.')
    parser.add_argument('--n_views', default=2, type=int, metavar='N',
                        help='Number of augmented data for each sequence - not studied.')

    # model args
    parser.add_argument("--model_name", default='CoSeRec', type=str)
    parser.add_argument("--hidden_size", type=int, default=64, help="hidden size of transformer model")
    parser.add_argument("--num_hidden_layers", type=int, default=2, help="number of layers")
    parser.add_argument('--num_attention_heads', default=2, type=int)
    parser.add_argument('--hidden_act', default="gelu", type=str) # gelu relu
    parser.add_argument("--attention_probs_dropout_prob", type=float, default=0.5, help="attention dropout p")
    parser.add_argument("--hidden_dropout_prob", type=float, default=0.5, help="hidden dropout p")
    parser.add_argument("--initializer_range", type=float, default=0.02)
    parser.add_argument('--max_seq_length', default=50, type=int)

    # train args
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate of adam")
    parser.add_argument("--batch_size", type=int, default=256, help="number of batch_size")
    parser.add_argument("--epochs", type=int, default=300, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", type=int, default=1, help="per epoch print res")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--cf_weight", type=float, default=0.1, \
                        help="weight of contrastive learning task")
    parser.add_argument("--rec_weight", type=float, default=1.0, \
                        help="weight of contrastive learning task")
    parser.add_argument("--rec_loss_type", type=str, default="ce", choices=["bce", "ce"],
                        help="recommendation loss type: sampled BCE or full-table CE")
    parser.add_argument('--use_dynamic_cf_weight', action='store_true',
                        help='Use half-sine cf_weight schedule peaking at cf_peak_epoch and decaying to 0 at 2*cf_peak_epoch.')
    parser.add_argument('--cf_peak_epoch', type=int, default=80,
                        help='Peak epoch of dynamic cf_weight schedule (half-sine).')
    parser.add_argument('--cf_peak_weight', type=float, default=-1.0,
                        help='Peak cf_weight for dynamic schedule; <=0 means using --cf_weight as peak.')
    
    # 消融实验
    parser.add_argument("--enable_time_model", action='store_true', \
                        help="remove time information from model")
    parser.add_argument("--enable_watch_time_gate", action='store_true', \
                        help="remove watch_time gate from model") # 应该也算在time_model里面！如果上面false这个也是false
    parser.add_argument("--enable_diff_time_model", action='store_true', \
                        help="use 0/1/2-order watch-time differences for time modeling")

    #learning related
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="adam first beta value")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="adam second beta value")

    args = parser.parse_args()
    if args.use_item_adjustment:
        args.similarity_model_name = 'Bert4Rec'

    set_seed(args.seed)
    check_path(args.output_dir)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    print("Using Cuda:", torch.cuda.is_available())
    args.data_file = args.data_dir + args.data_name + '.txt'

    if 'KuaiSAR' in args.data_file:
        ucore = args.data_name.split('.')[0].split('/')[-1].split('-')[-2]
        icore = args.data_name.split('.')[0].split('/')[-1].split('-')[-1]
        args.data_file = f'/home/zwx/codes/SR/dataset/KuaiSAR/data/cleaned/ours-{ucore}-{icore}.txt'
        print(f"KuaiSAR dataset detected. Updated data_file path to {args.data_file}")
    elif 'KuaiRec' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/KuaiRec/data/cleaned/ours-u5-i5.txt'
    elif 'KuaiRand' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/KuaiRand-27K/data/cleaned/ours-u10-i10.txt'
    elif 'TsinghuaU' in args.data_file:
        args.data_file = '/home/zwx/codes/SR/dataset/TsinghuaU/data/cleaned/ours-u5-i5.txt'

    user_seq, max_item, valid_rating_matrix, test_rating_matrix = \
        get_user_seqs(args.data_file)
    user_seq = clean_data(user_seq, max_seq_length=args.max_seq_length, holdout=2)

    args.item_size = max_item + 2
    args.mask_id = max_item + 1

    test_neg_items = None
    if not args.full_sort:
        test_neg_items = generate_test_neg_items(user_seq, args.item_size, args.num_test_negatives)

    # save model args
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
    # set item score in train set to `0` in validation
    args.train_matrix = valid_rating_matrix

    # save model
    checkpoint = args_str + '.pt'
    args.checkpoint_path = os.path.join(args.output_dir, checkpoint)

    # -----------   pre-computation for item similarity   ------------ #
    args.similarity_model_path = os.path.join(args.data_dir,\
                            args.data_name+'_'+args.similarity_model_name+'_similarity.pkl')

    args.item_adjustment_model = None
    args.offline_similarity_model = None
    if args.use_item_adjustment:
        adjustment_checkpoint = os.path.join(args.output_dir, f'ItemAdjust-{args_str}.pt')
        if os.path.exists(adjustment_checkpoint):
            adjustment_model = ItemAdjustmentModel(args.item_size,64,2,2,'gelu',0.5,0.5,0.02,args.max_seq_length)
            state_dict = torch.load(adjustment_checkpoint, map_location='cpu')
            adjustment_model.load_state_dict(state_dict)
            target_device = torch.device('cuda' if args.cuda_condition else 'cpu')
            adjustment_model.to(target_device)
            adjustment_model.eval()
            args.item_adjustment_model = adjustment_model
            print(f'Loaded ItemAdjustmentModel from {adjustment_checkpoint}')
        else:
            print(f'Item adjustment checkpoint not found at {adjustment_checkpoint}. Proceeding without adjustment model.')
    else:
        offline_similarity_model = OfflineItemSimilarity(data_file=args.data_file,
                                similarity_path=args.similarity_model_path,
                                model_name=args.similarity_model_name,
                                dataset_name=args.data_name)
        args.offline_similarity_model = offline_similarity_model

    # -----------   online based on shared item embedding for item similarity --------- #
    online_similarity_model = OnlineItemSimilarity(item_size=args.item_size)
    args.online_similarity_model = online_similarity_model

    # training data for node classification
    train_dataset = RecWithContrastiveLearningDataset(args, 
                                    user_seq[:int(len(user_seq)*args.training_data_ratio)], \
                                    data_type='train')
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size)

    eval_dataset = RecWithContrastiveLearningDataset(args, user_seq, test_neg_items=test_neg_items, data_type='valid')
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size)

    test_dataset = RecWithContrastiveLearningDataset(args, user_seq, test_neg_items=test_neg_items, data_type='test')
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)


    model = SASRecModel(args=args)

    trainer = CoSeRecTrainer(model, train_dataloader, eval_dataloader,
                              test_dataloader, args)

    if args.log_gate_score:
        gate_dir = args.gate_score_dir or os.path.join(args.output_dir, f"{args_str}_gate")
        check_path(gate_dir)
        trainer.gate_visualizer = GateScoreVisualizer(gate_dir, filename_prefix=args_str)


    if args.do_eval:
        trainer.args.train_matrix = test_rating_matrix
        trainer.load(args.checkpoint_path)
        print(f'Load model from {args.checkpoint_path} for test!')
        scores, result_info = trainer.test(0, full_sort=args.full_sort)

    else:
        print(f'Train CoSeRec')
        early_stopping = EarlyStopping(args.checkpoint_path, patience=40, verbose=True)
        for epoch in range(args.epochs):
            trainer.train(epoch)
            # evaluate on NDCG@20
            scores, _ = trainer.valid(epoch, full_sort=args.full_sort)
            early_stopping(np.array(scores[4:5]), trainer.model) # 原来是NDCG@20，改成NDCG@10
            # print('temperature:', trainer.model.log_temperature.item())
            if early_stopping.early_stop:
                print("Early stopping")
                break
            if epoch >= 60:
                trainer.args.train_matrix = test_rating_matrix
                print('---------------Change to test_rating_matrix!-------------------')
                scores, _ = trainer.test(epoch, full_sort=args.full_sort)
                print('---------------Change back to valid_rating_matrix!-------------------')
                trainer.args.train_matrix = valid_rating_matrix
        trainer.args.train_matrix = test_rating_matrix
        print('---------------Change to test_rating_matrix!-------------------')
        # load the best model
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        scores, result_info = trainer.test(0, full_sort=args.full_sort)

    print(args_str)
    print(result_info)
    with open(args.log_file, 'a') as f:
        f.write(args_str + '\n')
        f.write(result_info + '\n')

    if args.log_gate_score and getattr(trainer, 'gate_visualizer', None):
        trainer.gate_visualizer.finalize()
main()
