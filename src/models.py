# -*- coding: utf-8 -*-
import  math
from typing import Optional
import os
import pickle
from types import SimpleNamespace
from tqdm import tqdm
import random
import copy

import torch
import torch.nn as nn

from modules import Encoder, LayerNorm
from utils import parse_item_token
from data_augmentation import normalize_watch_times, WATCH_TIME_PAD_VECTOR

try:
    import gensim  # type: ignore
except ImportError:  # optional dependency
    gensim = None

try:
    import light_gcn  # type: ignore
except ImportError:  # optional dependency
    light_gcn = None

import torch.nn.functional as F



class MultiScaleTemporalConvGate(nn.Module):
    """2D CNN over time (L1) and heads with L2 as channels."""
    # TODO 需要因果卷积，不然会泄露未来信息 BUG 需要捕获数据波动
    def __init__(self, seq_len, channel_size=3):
        super().__init__()
        # 方案2：空洞卷积（推荐）
        self.short_conv = nn.Conv1d(channel_size, 16, kernel_size=3, dilation=1, padding=0)
        self.mid_conv = nn.Conv1d(16, 32, kernel_size=3, dilation=4, padding=0)
        self.long_conv = nn.Conv1d(32, 64, kernel_size=3, dilation=8, padding=0)
        self.relu = nn.GELU()


    def _causal_conv(self, conv, x, mask):
        # 左侧填充实现因果卷积（仅使用过去和当前位置信息）
        pad_len = (conv.kernel_size[0] - 1) * conv.dilation[0]
        x = F.pad(x, (pad_len, 0))
        x = conv(x)
        if mask is not None:
            x = x * mask
        return x

    def forward(self, watch_times, mask=None):
        """
        输入: [B, L, 3], mask: 无意义的部分使用0，有意义为1
        输出: [B, L, output_dim]
        """
        # 添加通道维度
        x = watch_times.permute(0, 2, 1)  # [B, 3, L]
        if mask is not None:
            mask = mask.unsqueeze(1)  # [B, 1, L]
        else:
            mask = torch.max((x != 0).float(), dim=1, keepdim=True)[0]  # [B, 1, L]
            # print("Generated mask shape:", mask.shape)

        x = self.relu(self._causal_conv(self.short_conv, x, mask)) # [B, 16, L]
        x = self.relu(self._causal_conv(self.mid_conv, x, mask))
        x = self._causal_conv(self.long_conv, x, mask)

        return x.permute(0, 2, 1)  # [B, L, 64]


class SASRecModel(nn.Module):
    def __init__(self, args):
        super(SASRecModel, self).__init__()
        self.base_watch_time_dim = getattr(args, 'watch_time_dim', 4)
        args.watch_time_dim = self.base_watch_time_dim
        if getattr(args, 'enable_diff_time_model', False):
            args.watch_time_dim = self.base_watch_time_dim * 3
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        total_layers = args.num_hidden_layers
        shared_layers = max(total_layers - 1, 1)
        self.item_encoder = Encoder(
            num_hidden_layers=shared_layers,
            hidden_size=args.hidden_size,
            num_attention_heads=args.num_attention_heads,
            attention_probs_dropout_prob=args.attention_probs_dropout_prob,
            hidden_dropout_prob=args.hidden_dropout_prob,
            hidden_act=args.hidden_act,
            enable_watch_time_gate=getattr(args, 'enable_watch_time_gate', False),
            max_seq_length=args.max_seq_length,
            watch_time_dim=args.watch_time_dim,
        )
        self.rec_head = None
        if total_layers > 1:
            self.rec_head = Encoder(
                num_hidden_layers=1,
                hidden_size=args.hidden_size,
                num_attention_heads=args.num_attention_heads,
                attention_probs_dropout_prob=args.attention_probs_dropout_prob,
                hidden_dropout_prob=args.hidden_dropout_prob,
                hidden_act=args.hidden_act,
                # enable_watch_time_gate=getattr(args, 'enable_watch_time_gate', False),
                enable_watch_time_gate=False,
                max_seq_length=args.max_seq_length,
                watch_time_dim=args.watch_time_dim,
            )
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        # (user_score, item_score, fused_score)
        self.watch_time_dropout = nn.Dropout(args.watch_time_dropout_prob) # 丢弃部分watch-time信息，增强鲁棒性
        if args.enable_time_model:
            # self.watch_time_embedding = MultiScaleTemporalConvGate(seq_len=args.max_seq_length, channel_size=args.watch_time_dim)
            self.watch_time_embedding = nn.Sequential(
                # nn.LayerNorm(args.watch_time_dim, eps=1e-12), # 应该放Linear后,因为输入分布不一样
                nn.Linear(args.watch_time_dim, args.hidden_size),
                nn.GELU(),
                nn.Linear(args.hidden_size, args.hidden_size),
            )
            self.gate = nn.Linear(args.hidden_size, args.hidden_size)
            # self.gate = nn.Linear(args.hidden_size, 1)
        self.args = args

        self.criterion = nn.BCELoss(reduction='none')
        self.apply(self.init_weights)

    def _build_diff_features(self, watch_times, input_ids):
        # TODO 对1,2阶差分做TCN,
        if watch_times is None or not getattr(self.args, 'enable_diff_time_model', False):
            return watch_times

        diff1 = torch.zeros_like(watch_times)
        diff1[:, 1:, :] = watch_times[:, 1:, :] - watch_times[:, :-1, :]
        diff2 = torch.zeros_like(watch_times)
        diff2[:, 1:, :] = diff1[:, 1:, :] - diff1[:, :-1, :]

        valid_mask = input_ids > 0
        prev_mask = torch.zeros_like(valid_mask)
        prev_mask[:, 1:] = valid_mask[:, :-1]
        prev2_mask = torch.zeros_like(valid_mask)
        prev2_mask[:, 2:] = valid_mask[:, :-2]

        diff1 = diff1 * (valid_mask & prev_mask).unsqueeze(-1)
        diff2 = diff2 * (valid_mask & prev_mask & prev2_mask).unsqueeze(-1)

        return torch.cat([watch_times, diff1, diff2], dim=-1)

    def _prepare_watch_time_features(self, watch_times, input_ids):
        if watch_times is None:
            return None

        normalized_watch_times = watch_times.to(dtype=next(self.parameters()).dtype)
        if getattr(self.args, 'wo_wcs_cgae', False):
            valid_mask = (input_ids > 0).unsqueeze(-1).to(normalized_watch_times.dtype)
            normalized_watch_times = torch.full_like(normalized_watch_times, 0.5) * valid_mask
            return self._build_diff_features(normalized_watch_times, input_ids)

        normalized_watch_times = self._build_diff_features(normalized_watch_times, input_ids)
        if hasattr(self, 'watch_time_dropout'):
            normalized_watch_times = self.watch_time_dropout(normalized_watch_times)
        return normalized_watch_times


    # Positional Embedding
    def add_position_embedding(self, sequence, watch_times=None):

        seq_length = sequence.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=sequence.device)
        position_ids = position_ids.unsqueeze(0).expand_as(sequence)
        item_embeddings = self.item_embeddings(sequence) # [B, L, H]
        position_embeddings = self.position_embeddings(position_ids)
        if self.args.enable_time_model: # 应该用embeddings而不是gate
            watch_time_embeddings = self.watch_time_embedding(watch_times)
            # 门控加权融合
            # temp = F.softplus(self.temperature) # 保证温度为正数
            # temp = torch.exp(self.log_temperature)
            # combined = torch.cat([watch_time_embeddings, item_embeddings], dim=-1) # 应该和物品无关?因为去偏了
            # gate_score = torch.sigmoid(self.gate(combined)) # [B, L, dim]
            # sequence_emb = item_embeddings + watch_time_embeddings*gate_score TODO 试试乘法融合
            # 门控信息+上下文信息
            # item_embeddings = gate_score * item_embeddings + (1 - gate_score) * watch_time_embeddings
            gate_score = torch.sigmoid(self.gate(watch_time_embeddings))
            item_embeddings = gate_score * item_embeddings + watch_time_embeddings
        sequence_emb = item_embeddings + position_embeddings
        sequence_emb = self.LayerNorm(sequence_emb)
        sequence_emb = self.dropout(sequence_emb)

        return sequence_emb

    # model same as SASRec
    def transformer_encoder(self, input_ids, watch_times=None, ret_scores=False, extended_attention_mask=None, is_adjustment=False):
        if extended_attention_mask is None:
            attention_mask = (input_ids > 0).long()
            extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2) # torch.int64
            max_len = attention_mask.size(-1)
            attn_shape = (1, max_len, max_len)
            subsequent_mask = torch.triu(torch.ones(attn_shape), diagonal=1) # torch.uint8
            subsequent_mask = (subsequent_mask == 0).unsqueeze(1)
            subsequent_mask = subsequent_mask.long()

            if self.args.cuda_condition:
                subsequent_mask = subsequent_mask.cuda()

            extended_attention_mask = extended_attention_mask * subsequent_mask
            extended_attention_mask = extended_attention_mask.to(dtype=next(self.parameters()).dtype) # fp16 compatibility
            extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        normalized_watch_times = None
        if self.args.enable_time_model or self.args.enable_watch_time_gate:
            normalized_watch_times = watch_times.to(dtype=next(self.parameters()).dtype)
            normalized_watch_times = self._build_diff_features(normalized_watch_times, input_ids)
            if hasattr(self, 'watch_time_dropout'):
                normalized_watch_times = self.watch_time_dropout(normalized_watch_times)

        sequence_emb = self.add_position_embedding(input_ids, normalized_watch_times)

        if ret_scores:
            shared_layers, gate_score = self.item_encoder(
                sequence_emb,
                extended_attention_mask,
                output_all_encoded_layers=True,
                watch_times=normalized_watch_times,
                ret_score=True,
            )
        else:
            shared_layers = self.item_encoder(
                sequence_emb,
                extended_attention_mask,
                output_all_encoded_layers=True,
                watch_times=normalized_watch_times,
            )
            gate_score = None

        shared_output = shared_layers[-1]
        if is_adjustment or self.rec_head is None:
            sequence_output = shared_output
        else:
            rec_layers = self.rec_head(
                shared_output,
                extended_attention_mask,
                output_all_encoded_layers=True,
                watch_times=normalized_watch_times,
            )
            sequence_output = rec_layers[-1]
        if ret_scores:
            return sequence_output, gate_score
        return sequence_output

    def init_weights(self, module):
        """ Initialize the weights.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class ItemAdjustmentModel(nn.Module):
    """Transformer-based refiner that reconstructs original items for noisy inputs."""

    # def __init__(self, args):
    def __init__(self, item_size, hidden_size, num_hidden_layers,
                 num_attention_heads, hidden_act, attention_probs_dropout_prob,
                 hidden_dropout_prob, initializer_range, max_seq_length):
        super(ItemAdjustmentModel, self).__init__()
        args_dict = {'item_size': item_size,
                'hidden_size': hidden_size,
                'num_hidden_layers': num_hidden_layers,
                'num_attention_heads': num_attention_heads,
                'hidden_act': hidden_act,
                'attention_probs_dropout_prob': attention_probs_dropout_prob,
                'hidden_dropout_prob': hidden_dropout_prob,
                'initializer_range': initializer_range,
            'max_seq_length': max_seq_length,
            'enable_watch_time_gate': False}
        args = SimpleNamespace(**args_dict)
        self.args = args
        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0)
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)
        # self.time_embeddings = nn.Embedding(args.max_seq_length + 2, args.hidden_size, padding_idx=0)
        self.encoder = Encoder(
            num_hidden_layers=args.num_hidden_layers,
            hidden_size=args.hidden_size,
            num_attention_heads=args.num_attention_heads,
            attention_probs_dropout_prob=args.attention_probs_dropout_prob,
            hidden_dropout_prob=args.hidden_dropout_prob,
            hidden_act=args.hidden_act,
            enable_watch_time_gate=getattr(args, 'enable_watch_time_gate', False),
            max_seq_length=args.max_seq_length,
            watch_time_dim=getattr(args, 'watch_time_dim', 3),
        )
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.output_bias = nn.Parameter(torch.zeros(args.item_size))

        self.apply(self.init_weights)

    def forward(self, input_ids: torch.Tensor, time_ids: torch.Tensor) -> torch.Tensor:
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2).float()
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)

        item_emb = self.item_embeddings(input_ids)
        position_emb = self.position_embeddings(position_ids)
        # capped_time_ids = time_ids.clamp(min=0, max=self.time_embeddings.num_embeddings - 1)
        # time_emb = self.time_embeddings(capped_time_ids)

        # embeddings = item_emb + position_emb + time_emb
        embeddings = item_emb + position_emb
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)

        encoded_layers = self.encoder(embeddings, extended_attention_mask, output_all_encoded_layers=True)
        sequence_output = encoded_layers[-1]
        return sequence_output

    def get_logits(self, sequence_output: torch.Tensor) -> torch.Tensor:
        return torch.matmul(sequence_output, self.item_embeddings.weight.transpose(0, 1)) + self.output_bias

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()


class SASRecWithAdjustmentModel(SASRecModel):
    """SASRec model with a shared adjustment head.

    Shares item/position embeddings and encoder between recommendation and
    adjustment tasks. The adjustment path uses a full attention mask.
    """

    def __init__(self, args):
        super().__init__(args)
        # self.adj_head = nn.Sequential(
        #     nn.Linear(args.hidden_size, args.hidden_size * 4),
        #     nn.GELU(),
        #     nn.Dropout(args.hidden_dropout_prob),
        #     nn.Linear(args.hidden_size * 4, args.hidden_size),
        #     nn.LayerNorm(args.hidden_size, eps=1e-12),
        # )
        self.args = args
        if args.use_item_adjustment:
            self.adj_head = Encoder(
                num_hidden_layers=1,
                hidden_size=self.args.hidden_size,
                num_attention_heads=self.args.num_attention_heads,
                attention_probs_dropout_prob=self.args.attention_probs_dropout_prob,
                hidden_dropout_prob=self.args.hidden_dropout_prob,
                hidden_act=self.args.hidden_act,
                # enable_watch_time_gate=getattr(self.args, 'enable_watch_time_gate', False),
                enable_watch_time_gate=False,
                max_seq_length=self.args.max_seq_length,
                watch_time_dim=getattr(self.args, 'watch_time_dim', 3),
            )
            self.adj_head.apply(self.init_weights)
        else:
            self.adj_head = None

    def init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=self.args.initializer_range)
        elif isinstance(module, LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.data.zero_()

    @torch.no_grad()
    def _apply_item_adjustment_model(self, user_id, sequence, watch_times, noise_positions):
        if not noise_positions:
            return sequence
        pad_vector = WATCH_TIME_PAD_VECTOR[:]
        max_seq_length = self.args.max_seq_length
        seq_length = len(sequence)
        times = list(watch_times) if watch_times is not None else [None] * seq_length
        if len(times) < seq_length:
            times.extend([None] * (seq_length - len(times)))
        elif len(times) > seq_length:
            times = times[:seq_length]
        start_idx = max(seq_length - max_seq_length, 0)

        clipped_sequence = list(sequence[start_idx:]) if seq_length > start_idx else []
        clipped_times = list(times[start_idx:]) if times else []

        effective_noise_positions = []
        original_noise_positions = []
        for pos in noise_positions:
            if pos < 0 or pos >= seq_length:
                continue
            if pos < start_idx:
                continue
            original_noise_positions.append(pos)
            effective_noise_positions.append(pos - start_idx)

        if not effective_noise_positions:
            return sequence
        
        if clipped_times and any(wt is not None for wt in clipped_times):
            time_scores = normalize_watch_times(
                clipped_times,
                sequence=clipped_sequence,
                user_id=user_id,
                item_time_stats=getattr(self.args, 'item_time_stats', None),
                user_time_stats=getattr(self.args, 'user_time_stats', {}),
                global_item_time_stats=getattr(self.args, 'global_item_time_stats', {'mean': 0.0, 'std': 1.0}),
                global_user_time_stats=getattr(self.args, 'global_user_time_stats', {'mean': 0.0, 'std': 1.0}),
                item_mean_bias_stats=getattr(self.args, 'item_mean_bias_stats', {}),
                user_mean_bias_stats=getattr(self.args, 'user_mean_bias_stats', {}),
                global_item_mean_bias_stats=getattr(self.args, 'global_item_mean_bias_stats', {'mean': 0.0, 'std': 1.0}),
                global_user_mean_bias_stats=getattr(self.args, 'global_user_mean_bias_stats', {'mean': 0.0, 'std': 1.0}),
            )
            time_scores = [entry if entry is not None else pad_vector[:] for entry in time_scores]
        else:
            time_scores = [pad_vector[:] for _ in clipped_sequence]

        pad_len = max_seq_length - len(clipped_sequence)
        if pad_len > 0:
            clipped_sequence = [0] * pad_len + clipped_sequence
            time_scores = [pad_vector[:] for _ in range(pad_len)] + time_scores

        device = next(self.parameters()).device
        input_tensor = torch.tensor(clipped_sequence, dtype=torch.long, device=device).unsqueeze(0)
        clipped_times_tensor = torch.tensor(time_scores, dtype=torch.float, device=device).unsqueeze(0)

        was_training = self.training
        self.eval()
        encoded = self(input_tensor, watch_times=clipped_times_tensor)
        logits = self.get_logits(encoded).squeeze(0)
        if was_training:
            self.train()

        index_tensor = torch.tensor(effective_noise_positions, dtype=torch.long, device=device)
        selected_logits = logits.index_select(0, index_tensor)
        predictions = torch.argmax(selected_logits, dim=-1).tolist()

        for pos, new_item in zip(original_noise_positions, predictions):
            sequence[pos] = int(new_item)

        return sequence

    def forward(self, input_ids: torch.Tensor, watch_times: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Adjustment forward for compatibility with item adjustment utilities."""
        return self.adjustment_forward(input_ids, watch_times)

    def adjustment_forward(self, input_ids: torch.Tensor, watch_times: Optional[torch.Tensor] = None) -> torch.Tensor:
        attention_mask = (input_ids > 0).long()
        extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0

        return self.adj_encoder(input_ids, watch_times, extended_attention_mask=extended_attention_mask)
    
    def adj_encoder(self, input_ids: torch.Tensor, watch_times: Optional[torch.Tensor] = None, extended_attention_mask=None) -> torch.Tensor:
        normalized_watch_times = None
        if self.args.enable_time_model or self.args.enable_watch_time_gate:
            normalized_watch_times = self._prepare_watch_time_features(watch_times, input_ids)

        sequence_emb = self.add_position_embedding(input_ids, normalized_watch_times)

        item_encoded_layers = self.item_encoder(
            sequence_emb,
            extended_attention_mask,
            output_all_encoded_layers=True,
            watch_times=normalized_watch_times,
        )

        sequence_output = item_encoded_layers[-1]
        if self.rec_head is None:
            return sequence_output
        sequence_output = self.adj_head(sequence_output, extended_attention_mask, output_all_encoded_layers=True, watch_times=normalized_watch_times)
        return sequence_output[-1]

    def get_logits(self, sequence_output: torch.Tensor) -> torch.Tensor:
        if hasattr(self, 'adjustment_output_bias'):
            return torch.matmul(sequence_output, self.item_embeddings.weight.transpose(0, 1)) + self.adjustment_output_bias
        return torch.matmul(sequence_output, self.item_embeddings.weight.transpose(0, 1))

class OnlineItemSimilarity:

    def __init__(self, item_size):
        self.item_size = item_size
        self.item_embeddings = None
        self.cuda_condition = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")
        self.total_item_list = torch.tensor([i for i in range(self.item_size)],
                                            dtype=torch.long).to(self.device)
        # self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()
        
    def update_embedding_matrix(self, item_embeddings):
        print(item_embeddings)
        self.item_embeddings = copy.deepcopy(item_embeddings)
        self.base_embedding_matrix =self.item_embeddings(self.total_item_list)
        self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()

    def get_maximum_minimum_sim_scores(self):
        max_score, min_score = -1, 100
        for item_idx in range(1, self.item_size):
            try:
                item_vector = self.item_embeddings(torch.tensor(item_idx).to(self.device)).view(-1, 1)
                item_similarity = torch.mm(self.base_embedding_matrix, item_vector).view(-1)
                max_score = max(torch.max(item_similarity), max_score)
                min_score = min(torch.min(item_similarity), min_score)
            except:
                print("ssssss")
                continue
        return max_score, min_score
        
    def most_similar(self, item_idx, top_k=1, with_score=False):
        

        item_idx = torch.tensor(item_idx, dtype=torch.long).to(self.device)
        item_vector = self.item_embeddings(item_idx).view(-1, 1)
        item_similarity = torch.mm(self.base_embedding_matrix, item_vector).view(-1)
        item_similarity = (item_similarity - self.min_score) / (self.max_score - self.min_score)
        #remove item idx itself
        values, indices = item_similarity.topk(top_k+1)
        if with_score:
            item_list = indices.tolist()
            score_list = values.tolist()
            if item_idx in item_list:
                idd = item_list.index(item_idx)
                item_list.remove(item_idx)
                score_list.pop(idd)
            return list(zip(item_list, score_list))
        item_list = indices.tolist()
        if item_idx in item_list:
            item_list.remove(item_idx)
        return item_list

class OfflineItemSimilarity:
    def __init__(self, data_file=None, similarity_path=None, model_name='ItemCF', \
        dataset_name='Sports_and_Outdoors'):
        self.dataset_name = dataset_name
        self.similarity_path = similarity_path
        # train_data_list used for item2vec, train_data_dict used for itemCF and itemCF-IUF
        self.train_data_list, self.train_item_list, self.train_data_dict = self._load_train_data(data_file)
        self.model_name = model_name
        self.similarity_model = self.load_similarity_model(self.similarity_path)
        self.max_score, self.min_score = self.get_maximum_minimum_sim_scores()
        
    def get_maximum_minimum_sim_scores(self):
        max_score, min_score = -1, 100
        for item in self.similarity_model.keys():
            for neig in self.similarity_model[item]:
                sim_score = self.similarity_model[item][neig]
                max_score = max(max_score, sim_score)
                min_score = min(min_score, sim_score)
        return max_score, min_score
    
    def _convert_data_to_dict(self, data):
        """
        split the data set
        testdata is a test data set
        traindata is a train set
        """
        train_data_dict = {}
        for user,item,record in data:
            train_data_dict.setdefault(user,{})
            train_data_dict[user][item] = record
        return train_data_dict

    def _save_dict(self, dict_data, save_path = './similarity.pkl'):
        print("saving data to ", save_path)
        with open(save_path, 'wb') as write_file:
            pickle.dump(dict_data, write_file)

    def _load_train_data(self, data_file=None):
        """
        read the data from the data file which is a data set
        """
        train_data = []
        train_data_list = []
        train_data_set_list = []
        for line in open(data_file).readlines():
            userid, items = line.strip().split(' ', 1)
            # only use training data
            tokens = [token for token in items.split(' ')[:-3] if token]
            parsed_items = [str(parse_item_token(token)[0]) for token in tokens]
            train_data_list.append(parsed_items)
            train_data_set_list += parsed_items
            for itemid in parsed_items:
                train_data.append((userid,itemid,int(1)))
        return train_data_list, set(train_data_set_list), self._convert_data_to_dict(train_data)

    def _generate_item_similarity(self,train=None, save_path='./'):
        """
        calculate co-rated users between items
        """
        print("getting item similarity...")
        train = train or self.train_data_dict
        C = dict()
        N = dict()

        if self.model_name in ['ItemCF', 'ItemCF_IUF']:
            print("Step 1: Compute Statistics")
            data_iter = tqdm(enumerate(train.items()), total=len(train.items()))
            for idx, (u, items) in data_iter:
                if self.model_name == 'ItemCF':
                    for i in items.keys():
                        N.setdefault(i,0)
                        N[i] += 1
                        for j in items.keys():
                            if i == j:
                                continue
                            C.setdefault(i,{})
                            C[i].setdefault(j,0)
                            C[i][j] += 1
                elif self.model_name == 'ItemCF_IUF':
                    for i in items.keys():
                        N.setdefault(i,0)
                        N[i] += 1
                        for j in items.keys():
                            if i == j:
                                continue
                            C.setdefault(i,{})
                            C[i].setdefault(j,0)
                            C[i][j] += 1 / math.log(1 + len(items) * 1.0)
            self.itemSimBest = dict()
            print("Step 2: Compute co-rate matrix")
            c_iter = tqdm(enumerate(C.items()), total=len(C.items()))
            for idx, (cur_item, related_items) in c_iter:
                self.itemSimBest.setdefault(cur_item,{})
                for related_item, score in related_items.items():
                    self.itemSimBest[cur_item].setdefault(related_item,0);
                    self.itemSimBest[cur_item][related_item] = score / math.sqrt(N[cur_item] * N[related_item])
            self._save_dict(self.itemSimBest, save_path=save_path)
        elif self.model_name == 'Item2Vec':
            # details here: https://github.com/RaRe-Technologies/gensim/blob/develop/gensim/models/word2vec.py
            if gensim is None:
                raise ImportError("gensim is required for Item2Vec similarity. Please install gensim.")
            print("Step 1: train item2vec model")
            item2vec_model = gensim.models.Word2Vec(sentences=self.train_data_list,
                                        vector_size=20, window=5, min_count=0, 
                                        epochs=100)
            self.itemSimBest = dict()
            total_item_nums = len(item2vec_model.wv.index_to_key)
            print("Step 2: convert to item similarity dict")
            total_items = tqdm(item2vec_model.wv.index_to_key, total=total_item_nums)
            for cur_item in total_items:
                related_items = item2vec_model.wv.most_similar(positive=[cur_item], topn=20)
                self.itemSimBest.setdefault(cur_item,{})
                for (related_item, score) in related_items:
                    self.itemSimBest[cur_item].setdefault(related_item,0)
                    self.itemSimBest[cur_item][related_item] = score
            print("Item2Vec model saved to: ", save_path)
            self._save_dict(self.itemSimBest, save_path=save_path)
        elif self.model_name == 'LightGCN':
            # train a item embedding from lightGCN model, and then convert to sim dict
            print("generating similarity model..")
            if light_gcn is None:
                raise ImportError("light_gcn is required for LightGCN similarity. Please install the dependency.")
            itemSimBest = light_gcn.generate_similarity_from_light_gcn(self.dataset_name)
            print("LightGCN based model saved to: ", save_path)
            self._save_dict(itemSimBest, save_path=save_path)

    def load_similarity_model(self, similarity_model_path):
        if not similarity_model_path:
            raise ValueError('invalid path')
        elif not os.path.exists(similarity_model_path):
            print("the similirity dict not exist, generating...")
            self._generate_item_similarity(save_path=self.similarity_path)
        if self.model_name in ['ItemCF', 'ItemCF_IUF', 'Item2Vec', 'LightGCN']:
            with open(similarity_model_path, 'rb') as read_file:
                similarity_dict = pickle.load(read_file)
            return similarity_dict
        elif self.model_name == 'Random':
            similarity_dict = self.train_item_list
            return similarity_dict

    def most_similar(self, item, top_k=1, with_score=False):
        if self.model_name in ['ItemCF', 'ItemCF_IUF', 'Item2Vec', 'LightGCN']:
            """TODO: handle case that item not in keys"""
            if str(item) in self.similarity_model:
                top_k_items_with_score = sorted(self.similarity_model[str(item)].items(),key=lambda x : x[1], \
                                            reverse=True)[0:top_k]
                if with_score:
                    return list(map(lambda x: (int(x[0]), (float(x[1]) - self.min_score)/(self.max_score -self.min_score)), top_k_items_with_score))
                return list(map(lambda x: int(x[0]), top_k_items_with_score))
            elif int(item) in self.similarity_model:
                top_k_items_with_score = sorted(self.similarity_model[int(item)].items(),key=lambda x : x[1], \
                                            reverse=True)[0:top_k]
                if with_score:
                    return list(map(lambda x: (int(x[0]), (float(x[1]) - self.min_score)/(self.max_score -self.min_score)), top_k_items_with_score))
                return list(map(lambda x: int(x[0]), top_k_items_with_score))
            else:
                item_list = list(self.similarity_model.keys())
                random_items = random.sample(item_list, k=top_k)
                if with_score:
                    return list(map(lambda x: (int(x), 0.0), random_items))
                return list(map(lambda x: int(x), random_items))
        elif self.model_name == 'Random':
            random_items = random.sample(self.similarity_model, k = top_k)
            if with_score:
                return list(map(lambda x: (int(x), 0.0), random_items))
            return list(map(lambda x: int(x), random_items))

if __name__ == '__main__':
    onlineitemsim = OnlineItemSimilarity(item_size=10)
    item_embeddings = nn.Embedding(10, 6, padding_idx=0)
    onlineitemsim.update_embedding_matrix(item_embeddings)
    item_idx = torch.tensor(2, dtype=torch.long)
    similiar_items = onlineitemsim.most_similar(item_idx=item_idx, top_k=1)
    print(similiar_items)