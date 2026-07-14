# -*- coding:utf-8 -*-

import numpy as np

import copy
import math
from types import SimpleNamespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from data_augmentation import TIME_MODLE_DIM, WATCH_TIME_FEATURE_DIM, WATCH_TIME_PAD_VECTOR


class NCELoss(nn.Module):
    """
    Eq. (12): L_{NCE}
    """
    def __init__(self, temperature, device):
        super(NCELoss, self).__init__()
        self.device = device
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.temperature = temperature
        self.cossim = nn.CosineSimilarity(dim=-1).to(self.device)
        
    # #modified based on impl: https://github.com/ae-foster/pytorch-simclr/blob/dc9ac57a35aec5c7d7d5fe6dc070a975f493c1a5/critic.py#L5
    def forward(self, batch_sample_one, batch_sample_two):
        sim11 = torch.matmul(batch_sample_one, batch_sample_one.T) / self.temperature
        sim22 = torch.matmul(batch_sample_two, batch_sample_two.T) / self.temperature
        sim12 = torch.matmul(batch_sample_one, batch_sample_two.T) / self.temperature
        d = sim12.shape[-1]
        sim11[..., range(d), range(d)] = float('-inf')
        sim22[..., range(d), range(d)] = float('-inf')
        raw_scores1 = torch.cat([sim12, sim11], dim=-1)
        raw_scores2 = torch.cat([sim22, sim12.transpose(-1, -2)], dim=-1)
        logits = torch.cat([raw_scores1, raw_scores2], dim=-2)
        labels = torch.arange(2 * d, dtype=torch.long, device=logits.device)
        nce_loss = self.criterion(logits, labels)
        return nce_loss

    # # nce loss implemented by: https://github.com/sthalles/SimCLR/blob/master/simclr.py
    # # not converge, switched to above impl.
    # def forward(self, batch_sample_one, batch_sample_two):
    #     '''
    #     features shape: n_views*batch_size x feature_dims
    #     examples: [s1-a, s2-a, s3-a, s4-a, s1-b, s2-b, s3-b, s4-b]
    #     '''
    #     features = torch.cat([batch_sample_one, batch_sample_two], dim=0)
    #     labels = torch.cat([torch.arange(features.shape[0])], dim=0)
    #     labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    #     labels = labels.to(self.device)
        
    #     features = F.normalize(features, dim=1)

    #     similarity_matrix = torch.matmul(features, features.T)
    #     # assert similarity_matrix.shape == (
    #     #     self.args.n_views * self.args.batch_size, self.args.n_views * self.args.batch_size)
    #     # assert similarity_matrix.shape == labels.shape

    #     # discard the main diagonal from both: labels and similarities matrix
    #     mask = torch.eye(labels.shape[0], dtype=torch.bool).to(self.device)
    #     labels = labels[~mask].view(labels.shape[0], -1)
    #     similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
    #     # assert similarity_matrix.shape == labels.shape

    #     # select and combine multiple positives
    #     positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    #     # select only the negatives the negatives
    #     negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1)
    #     logits = torch.cat([positives, negatives], dim=1)
    #     labels = torch.zeros(logits.shape[0], dtype=torch.long).to(self.device)
    #     logits = logits / self.temperature
    #     nce_loss = self.criterion(logits, labels)
    #     return nce_loss
class NTXent(nn.Module):
    """
    Contrastive loss with distributed data parallel support
    code: https://github.com/AndrewAtanov/simclr-pytorch/blob/master/models/losses.py
    """
    LARGE_NUMBER = 1e9

    def __init__(self, tau=1., gpu=None, multiplier=2, distributed=False):
        super().__init__()
        self.tau = tau
        self.multiplier = multiplier
        self.distributed = distributed
        self.norm = 1.

    def forward(self, batch_sample_one, batch_sample_two):
        z = torch.cat([batch_sample_one, batch_sample_two], dim=0)
        n = z.shape[0]
        assert n % self.multiplier == 0

        z = F.normalize(z, p=2, dim=1) / np.sqrt(self.tau)
        logits = z @ z.t()
        logits[np.arange(n), np.arange(n)] = -self.LARGE_NUMBER

        logprob = F.log_softmax(logits, dim=1)

        # choose all positive objects for an example, for i it would be (i + k * n/m), where k=0...(m-1)
        m = self.multiplier
        labels = (np.repeat(np.arange(n), m) + np.tile(np.arange(m) * n//m, n)) % n
        # remove labels pointet to itself, i.e. (i, i)
        labels = labels.reshape(n, m)[:, 1:].reshape(-1)

        # TODO: maybe different terms for each process should only be computed here...
        loss = -logprob[np.repeat(np.arange(n), m-1), labels].sum() / n / (m-1) / self.norm
        return loss

def gelu(x):
    """Implementation of the gelu activation function.
        For information: OpenAI GPT's gelu is slightly different
        (and gives slightly different results):
        0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) *
        (x + 0.044715 * torch.pow(x, 3))))
        Also see https://arxiv.org/abs/1606.08415
    """
    return x * 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))

def swish(x):
    return x * torch.sigmoid(x)


ACT2FN = {"gelu": gelu, "relu": F.relu, "swish": swish}


class STCNN(nn.Module):
    """2D CNN over time (L1) and heads with L2 as channels."""

    def __init__(self, seq_len, num_heads, kernel_size=(1, 3)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=num_heads, out_channels=1, kernel_size=(1, 1))
        self.conv2 = nn.Conv2d(in_channels=1, out_channels=1, kernel_size=kernel_size)
        self.final_pool = nn.AdaptiveAvgPool2d((None, 1))
        self.activation = nn.ReLU()

    def forward(self, attention_probs):
        # attention_probs: [B, heads, L1, L2]; treat head as span channels, L2 as time channels
        x = self.conv1(attention_probs)  # [B, 1, L1, L2]
        x = self.activation(x)
        x = self.conv2(x)  # [B, 1, L1, L2']
        x = self.final_pool(x)  # [B, 1, L1, 1]
        return x.squeeze(1)  # [B, L1, 1]


class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-12):
        """Construct a layernorm module in the TF style (epsilon inside the square root).
        """
        super(LayerNorm, self).__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps

    def forward(self, x):
        u = x.mean(-1, keepdim=True)
        s = (x - u).pow(2).mean(-1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.variance_epsilon)
        return self.weight * x + self.bias


class Embeddings(nn.Module):
    """Construct the embeddings from item, position.
    """
    def __init__(self, args):
        super(Embeddings, self).__init__()

        self.item_embeddings = nn.Embedding(args.item_size, args.hidden_size, padding_idx=0) # 不要乱用padding_idx
        self.position_embeddings = nn.Embedding(args.max_seq_length, args.hidden_size)

        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)

        self.args = args

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        items_embeddings = self.item_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        embeddings = items_embeddings + position_embeddings
        # 修改属性
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class MultiScaleTemporalConvGate(nn.Module):
    """2D CNN over time (L1) and heads with L2 as channels."""
    # TODO 需要因果卷积，不然会泄露未来信息
    def __init__(self, seq_len, channel_size=1):
        super().__init__()
        hidden_dim = channel_size * 3
        # 方案1：固定kernel（简单有效）
        # self.short_conv = nn.Conv1d(channel_size, hidden_dim, kernel_size=3, padding=0)
        # self.mid_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=0)
        # self.long_conv = nn.Conv1d(hidden_dim, channel_size, kernel_size=15, padding=0)
        
        # 方案2：空洞卷积（推荐）
        self.short_conv = nn.Conv1d(channel_size, hidden_dim, kernel_size=3, dilation=1, padding=0)
        self.mid_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=4, padding=0)
        self.long_conv = nn.Conv1d(hidden_dim, channel_size, kernel_size=3, dilation=8, padding=0)
        # 短期/中期/长期兴趣融合层，使用因果卷积避免未来信息泄露
        # self.short_conv = nn.Conv1d(channel_size, hidden_dim, kernel_size=3, padding=0)
        # self.mid_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=5, padding=0)
        # self.long_conv = nn.Conv1d(hidden_dim, channel_size, kernel_size=3, padding=0, dilation=2)
        self.residual_conv = nn.Conv1d(channel_size, channel_size, kernel_size=1)
        self.out = nn.Conv1d(channel_size, channel_size, kernel_size=1)
        self.relu = nn.ReLU()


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
        输入: [B, L], mask: 无意义的部分使用0，有意义为1
        输出: [B, L] 或 [B, L, output_dim]
        """
        # 添加通道维度
        x = watch_times.unsqueeze(1)  # [B, 1, L]
        if mask is not None:
            mask = mask.unsqueeze(1)  # [B, 1, L]
        else:
            mask = (watch_times != 0).float().unsqueeze(1)  # [B, 1, L]

        # 残差链接
        residual = self.residual_conv(x) * mask  # [B, 1, L]

        # 逐层因果卷积
        # x = self.relu(self._causal_conv(self.short_conv, x, mask))
        # x = self.relu(self._causal_conv(self.mid_conv, x + residual, mask))
        # x = self._causal_conv(self.long_conv, x + residual, mask)

        x = self._causal_conv(self.short_conv, x, mask)
        x = self._causal_conv(self.mid_conv, x + residual, mask)
        x = self.relu(self._causal_conv(self.long_conv, x + residual, mask))
        x = torch.sigmoid(self.out(x)) * mask  # [B, 1, L]

        # 输出 gate(残差链接)
        # x = torch.sigmoid(x) * mask  # [B, 1, L]
        
        # 处理输出维度
        return x.squeeze(1)  # [B, L]


class CausalDiffTCN(nn.Module):
    def __init__(self, channel_size):
        super().__init__()
        hidden_dim = max(channel_size, 1)
        self.short_conv = nn.Conv1d(channel_size, hidden_dim, kernel_size=3, dilation=1, padding=0)
        self.mid_conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, dilation=4, padding=0)
        self.long_conv = nn.Conv1d(hidden_dim, channel_size, kernel_size=3, dilation=8, padding=0)
        self.activation = nn.GELU()

    def _causal_conv(self, conv, x, mask):
        pad_len = (conv.kernel_size[0] - 1) * conv.dilation[0]
        x = F.pad(x, (pad_len, 0))
        x = conv(x)
        if mask is not None:
            x = x * mask
        return x

    def forward(self, x, mask=None):
        if x is None:
            return None
        x = x.permute(0, 2, 1)
        if mask is None: # BUG 原先的value就有0空值问题没有处理
            mask = torch.ones_like(x)
        # diff1(前三个维度）的前一个位置是无效的需要mask，diff2（后3维度）的前两个位置需要mask
        mask[:, :3, :1] = 0
        mask[:, 3:, :2] = 0
        x = self.activation(self._causal_conv(self.short_conv, x, mask))
        x = self.activation(self._causal_conv(self.mid_conv, x, mask))
        x = self._causal_conv(self.long_conv, x, mask)
        return x.permute(0, 2, 1)

class SelfAttention(nn.Module):
    def __init__(self, args):
        super(SelfAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads))
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)

        self.enable_watch_time_gate = args.enable_watch_time_gate
        
        if self.enable_watch_time_gate:
            # self.gate_proj = nn.Linear(watch_time_dim, 1) # attn级别的gate
            self.raw_watch_dim = TIME_MODLE_DIM
            # self.raw_watch_dim = max(3, watch_time_dim//3)
            # self.diff_watch_dim = max(watch_time_dim - self.raw_watch_dim, 0)
            if False:
                self.raw_k_proj = nn.Linear(self.raw_watch_dim, self.all_head_size)
                self.raw_v_proj = nn.Linear(self.raw_watch_dim, self.all_head_size)
            else:
                self.raw_q_proj = nn.Linear(self.raw_watch_dim, self.all_head_size)
                self.raw_k_proj = nn.Linear(self.raw_watch_dim, self.all_head_size)
                # Learnable scales let each dataset adaptively control watch-time injection strength.
                # self.scale = nn.Parameter(torch.tensor(0.0))
            # self.diff_tcn = CausalDiffTCN(self.diff_watch_dim) if self.diff_watch_dim > 0 else None
            # self.diff_q_proj = nn.Linear(self.diff_watch_dim, self.all_head_size) if self.diff_watch_dim > 0 else None
            
            self.gate_proj = nn.Linear(self.raw_watch_dim+args.hidden_size, 1)
            # self.gate_proj = nn.Sequential(
            #     # nn.BatchNorm1d(watch_time_dim),
            #     # nn.Linear(watch_time_dim, watch_time_dim),
            #     # nn.ReLU(),
            #     # nn.LayerNorm(watch_time_dim, eps=1e-12),
            #     nn.Linear(watch_time_dim, self.num_attention_heads),
            #     # nn.ReLU(),
            #     # nn.Tanh(),
            #     # nn.Sigmoid()
            # )
        self.attn_dropout = nn.Dropout(args.attention_probs_dropout_prob)

        # 做完self-attention 做一个前馈全连接 LayerNorm 输出
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)

    def forward(self, input_tensor, attention_mask, watch_times=None, ret_score=False): # watch_times:[B, L, 3] or [B, L, 9]
        gate_score = None
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)
        if watch_times is not None and self.enable_watch_time_gate:
            watch_times = watch_times.to(dtype=input_tensor.dtype)
            raw_watch = watch_times[:, :, -self.raw_watch_dim:] # 取standard
            # raw_watch = watch_times[:, :, :self.raw_watch_dim] - 0.5 # 取probs且中心化
            # raw_watch = watch_times[:, :, :self.raw_watch_dim] # 取probs不中心化
            if False:
                mixed_key_layer = mixed_key_layer + self.raw_k_proj(raw_watch)
                mixed_value_layer = mixed_value_layer + self.raw_v_proj(raw_watch)
            else:
                # time_scale = torch.sigmoid(self.scale)
                # 无参数动态加权（根据特征相似度计算时间权重）
                # 输出特征mixed_query_layer和dur_k的特征尺度差差异，看看是不是尺度问题导致的融合异常(看看要不要加layer_norm)
                # print("watch_time raw_k_proj scale:", self.raw_q_proj(raw_watch).abs().mean().item(), "mixed_query_layer scale:", mixed_query_layer.abs().mean().item())
                # watch_time raw_k_proj scale: 0.3474687337875366 mixed_query_layer scale: 0.39785000681877136
                # time_scale = torch.sigmoid(torch.mean(mixed_query_layer * self.raw_q_proj(raw_watch), dim=-1, keepdim=True))  # [B, L, 1]
                # time_scale = torch.sigmoid(torch.mean(input_tensor.detach() * self.raw_q_proj(raw_watch), dim=-1, keepdim=True))  # [B, L, 1]
                # 拼接+小MLP+tanh门控
                time_scale = torch.tanh(self.gate_proj(torch.cat([input_tensor.detach(), raw_watch], dim=-1)))
                # print("watch_time gate score scale:", time_scale.mean().item(), time_scale.std().item())
                mixed_query_layer = mixed_query_layer + time_scale * self.raw_q_proj(raw_watch)
                mixed_key_layer = mixed_key_layer + time_scale *  self.raw_k_proj(raw_watch)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer) # [B, heads, L, head_dim]

        # Take the dot product between "query" and "key" to get the raw attention scores.
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))

        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        # Apply the attention mask is (precomputed for all layers in BertModel forward() function)
        # [batch_size heads seq_len seq_len] scores
        # [batch_size 1 1 seq_len]
        attention_scores = attention_scores + attention_mask

        # Normalize the attention scores to probabilities.
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        # This is actually dropping out entire tokens to attend to, which might
        # seem a bit unusual, but is taken from the original Transformer paper.
        # Fixme
        attention_probs = self.attn_dropout(attention_probs)
        if self.enable_watch_time_gate and watch_times is not None and False:
            # 稀疏注意力 attn级别的gate(参考别的观看时长序列实现个性化门控),物品个性化+模型学习用户个性化，非cl效果不好
            gate_score = self.tcn(watch_times[:,:,1])  # [B, L]
            attention_probs = attention_probs * gate_score.unsqueeze(1).unsqueeze(-1)  # [B, heads, L, L] * [B, 1, L, 1]
            # watch_times = self.gate_proj(watch_times).unsqueeze(1)
            # attention_probs = attention_probs * torch.sigmoid(watch_times)  # [B, heads, L, L] * [B, 1, L, 1]
        context_layer = torch.matmul(attention_probs, value_layer) # [B, heads, L, L] x [B, heads, L, head_dim] -> [B, heads, L, head_dim]
        if self.enable_watch_time_gate and watch_times is not None and False:
            # gate_input = input_tensor  # [B, L, hidden]
            # gate_score = torch.sigmoid(self.gate_proj(gate_input))  # [B, L, hidden]
            # gate_score = gate_score.view(gate_score.size(0), gate_score.size(1), self.num_attention_heads, self.attention_head_size)
            # gate_score = gate_score.permute(0, 2, 1, 3).contiguous()      # [B, heads, L, head_dim]
            # context_layer = context_layer * gate_score
            # =======================embed级别========================
            # gate_input = watch_times[:,:,:self.raw_watch_dim].to(context_layer.dtype)  # [B, L, hidden]
            # gate = torch.sigmoid(self.gate_proj(gate_input))  # [B, L, hidden]
            # gate = gate.view(gate.size(0), gate.size(1), self.num_attention_heads, self.attention_head_size)
            # gate = gate.permute(0, 2, 1, 3).contiguous()      # [B, heads, L, head_dim]
            # context_layer = context_layer * gate
            # =======================item级别========================
            gate_input = watch_times[:,:,:self.raw_watch_dim].to(context_layer.dtype)  # [B, L, watch_time_dim]
            gate_score = torch.sigmoid(self.gate_proj(gate_input))  # [B, L, heads] TODO 注意可视化需要[B, L]
            gate = gate_score.unsqueeze(-1).permute(0, 2, 1, 3).contiguous()      # [B, heads, L, 1]
            context_layer = context_layer * gate * 2
            # TODO 加入因果关系约束，不要引入未来信息(正则化和probs)——把gate提前到probs计算部分，类似稀疏注意力（需要证明等价性），实现因果+多头的复杂门控(每个时间和每个头都是个性化的)
            # ======================================================

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        if ret_score:
            return hidden_states, gate_score

        return hidden_states


class Intermediate(nn.Module):
    def __init__(self, args):
        super(Intermediate, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.hidden_size * 4)
        if isinstance(args.hidden_act, str):
            self.intermediate_act_fn = ACT2FN[args.hidden_act]
        else:
            self.intermediate_act_fn = args.hidden_act

        self.dense_2 = nn.Linear(args.hidden_size * 4, args.hidden_size)
        self.LayerNorm = LayerNorm(args.hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)


    def forward(self, input_tensor):

        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states


class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.attention = SelfAttention(args)
        self.intermediate = Intermediate(args)

    def forward(self, hidden_states, attention_mask, watch_times=None, ret_score=False):
        if ret_score:
            attention_output, gate_score = self.attention(hidden_states, attention_mask, watch_times, ret_score=True)
        else:
            attention_output = self.attention(hidden_states, attention_mask, watch_times)
            gate_score = None

        intermediate_output = self.intermediate(attention_output)
        if ret_score:
            return intermediate_output, gate_score
        return intermediate_output


class Encoder(nn.Module):
    def __init__(
        self,
        num_hidden_layers,
        hidden_size,
        num_attention_heads,
        attention_probs_dropout_prob,
        hidden_dropout_prob,
        hidden_act,
        enable_watch_time_gate=False,
        max_seq_length=0,
        watch_time_dim=3,
    ):
        super(Encoder, self).__init__()
        args = SimpleNamespace(
            num_hidden_layers=num_hidden_layers,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            attention_probs_dropout_prob=attention_probs_dropout_prob,
            hidden_dropout_prob=hidden_dropout_prob,
            hidden_act=hidden_act,
            enable_watch_time_gate=enable_watch_time_gate,
            max_seq_length=max_seq_length,
            watch_time_dim=watch_time_dim,
        )
        layer = Layer(args)
        self.layer = nn.ModuleList([copy.deepcopy(layer) for _ in range(args.num_hidden_layers)])

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=True, watch_times=None, ret_score=False):
        all_encoder_layers = []
        gate_score = None
        for layer_module in self.layer:
            if ret_score:
                hidden_states, gate_score = layer_module(hidden_states, attention_mask, watch_times, ret_score=True)
            else:
                hidden_states = layer_module(hidden_states, attention_mask, watch_times)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        if ret_score:
            return all_encoder_layers, gate_score
        return all_encoder_layers