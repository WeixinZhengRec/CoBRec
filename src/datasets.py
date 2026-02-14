import random
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from data_augmentation import Crop, Mask, Reorder, Substitute, Insert, Random, CombinatorialEnumerate, debias_watch_times, normalize_watch_times
from utils import neg_sample, nCr, sequence_to_item_ids, sequence_to_watch_times
import copy
import numpy as np


NOISE_LABEL_TO_ID = {
    'norm': 0,
    'insert': 1,
    'substitute': 2,
}


def _rank_times(watch_times: List[int]) -> List[int]:
    """Map raw watch times to a dense rank list starting from 1.

    When watch time is ``None`` we back off to the position index (1-based).
    This keeps ids within a compact range suitable for embedding tables while
    still preserving the relative order information encoded by timestamps.
    """
    if not watch_times:
        return []
    valid_values = [wt for wt in watch_times if wt is not None]
    if not valid_values:
        return [idx + 1 for idx in range(len(watch_times))]

    unique_sorted = sorted(set(valid_values))
    value_to_rank: Dict[int, int] = {value: rank + 1 for rank, value in enumerate(unique_sorted)}
    ranked = []
    for idx, wt in enumerate(watch_times):
        if wt is None:
            ranked.append(idx + 1)
        else:
            ranked.append(value_to_rank[wt])
    return ranked


def _pad_sequence(data: List[int], max_len: int, pad_value: int = 0) -> List[int]:
    if len(data) >= max_len:
        return data[-max_len:]
    pad_len = max_len - len(data)
    return [pad_value] * pad_len + data


def _pad_list(data: List, max_len: int, pad_value) -> List:
    if len(data) >= max_len:
        return data[-max_len:]
    pad_len = max_len - len(data)
    return [pad_value] * pad_len + data


# ===================== ✅ 定义【小样本高斯分布验证函数】：最优可视化+最优检验 =====================
def check_gaussian_small_sample(data, title):
    import matplotlib.pyplot as plt
    from scipy import stats
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']  # 中文
    plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
    """
    专为 n<50 小样本设计的高斯验证函数
    输入：一维数据(列表/数组/Series)、图表标题
    输出：Q-Q图+直方图+箱线图 + Shapiro-Wilk检验 + 明确结论
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{title} - 高斯分布验证 (n<50小样本)", fontsize=12, fontweight='bold')
    
    # 1. 核心：Q-Q正态概率图 (重中之重，看是否紧贴对角线)
    stats.probplot(data, dist="norm", plot=axes[0])
    axes[0].set_title('① Q-Q正态概率图 (核心依据)', fontsize=10)
    axes[0].grid(alpha=0.3)
    
    # 2. 辅助：直方图+正态拟合曲线 (小样本优化：减少柱数，看趋势即可)
    axes[1].hist(data, bins=8, density=True, edgecolor='black', alpha=0.7, label='直方图')
    # 绘制正态拟合曲线
    mu, sigma = data.mean(), data.std()
    x = np.linspace(data.min(), data.max(), 100)
    axes[1].plot(x, stats.norm.pdf(x, mu, sigma), 'r-', linewidth=2, label='正态拟合曲线')
    axes[1].legend()
    axes[1].set_title('② 直方图+正态拟合', fontsize=10)
    axes[1].grid(alpha=0.3)
    
    # 3. 补充：箱线图 (看对称性)
    # axes[2].boxplot(data, vert=False, patch_artist=True, boxprops=dict(facecolor='lightblue'))
    # axes[2].set_title('③ 箱线图 (对称性验证)', fontsize=10)
    # axes[2].grid(alpha=0.3)

    median = np.median(data)
    mad = np.median(np.abs(data - median))
    mz_values = 0.6745 * (data - median) / mad
    # ========== 绘制修正Z-Score图（axes[2]子图，和你原图样式完全一致） ==========
    axes[2].scatter(mz_values, np.zeros_like(mz_values), color='lightblue', alpha=0.7, s=25)
    # 画中心对称轴（0值线，中位数位置，核心参考线，深蓝色加粗）
    axes[2].axvline(x=0, color='darkblue', linestyle='-', linewidth=1.8, alpha=0.9)
    # 画异常值判定阈值线 ±3.5（修正Z-Score通用标准，红色虚线）
    axes[2].axvline(x=3.5, color='red', linestyle='--', alpha=0.6, linewidth=1)
    axes[2].axvline(x=-3.5, color='red', linestyle='--', alpha=0.6, linewidth=1)
    # 标题/网格 和你原代码一模一样，不用改
    axes[2].set_title('③ 修正Z-Score图 (对称性验证)', fontsize=10)
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    # plt.show()
    plt.savefig(f"./gaussian_check/{title}.png", dpi=300)
    plt.close()
    # 唯一最优检验：Shapiro-Wilk检验
    shapiro_stat, shapiro_p = stats.shapiro(data)
    print("-"*50)
    print(f"{title} | Shapiro-Wilk 正态检验结果")
    print(f"统计量 = {shapiro_stat:.4f}, P值 = {shapiro_p:.4f}")
    if shapiro_p > 0.05:
        print(f"✅ 结论：P>0.05，该小样本数据 近似符合高斯分布！")
    else:
        print(f"❌ 结论：P≤0.05，该小样本数据 不符合高斯分布！")

def clean_data(user_sequences, max_seq_length: int = 512, holdout: int = 2):
    """Clean anomaly item of user sequences by user&item Modified Z-score.

    Args:
        user_sequences: Full per-user sequences (item, watch_time) tuples.
        max_seq_length: Maximum allowed sequence length after cleaning.
        holdout: Number of tail interactions to drop to avoid leakage.
    Returns:
        Cleaned user sequences.
    """
    # Modified Z-score 固定系数，无魔法数字
    MODIFIED_Z_COEFF = 3.5 / 0.6745

    # 获取用户的物品序列与实践序列
    user_seqs = []
    user_time_seqs = []
    for user_id, sequence in enumerate(user_sequences):
        item_seq, time_seq = [], []
        for entry in sequence:
            item_id, watch_time = entry[0], entry[1]
            item_seq.append(int(item_id))
            time_seq.append(watch_time)
        user_seqs.append(item_seq)
        user_time_seqs.append(time_seq)

    # 获取用户和物品对应的有效观看时间
    user_watch_times = defaultdict(list)
    item_watch_times = defaultdict(list)
    for user_id, (user_seq, user_time_seq) in enumerate(zip(user_seqs, user_time_seqs)):
        cutoff = max(0, len(user_seq) - holdout)
        train_slice_items = user_seq[:cutoff][-max_seq_length:]
        train_slice_times = user_time_seq[:cutoff][-max_seq_length:]
        for item_id, watch_time in zip(train_slice_items, train_slice_times):
            value = float(watch_time)
            user_watch_times[user_id].append(value)
            item_watch_times[int(item_id)].append(value)

    # debias time
    debias_user_watch_times = defaultdict(list)
    debias_item_watch_times = defaultdict(list)
    for user_id, (user_seq, user_time_seq) in enumerate(zip(user_seqs, user_time_seqs)):
        cutoff = max(0, len(user_seq) - holdout)
        train_slice_items = user_seq[:cutoff][-max_seq_length:]
        train_slice_times = user_time_seq[:cutoff][-max_seq_length:]
        for item_id, watch_time in zip(train_slice_items, train_slice_times):
            value = float(watch_time)
            item_mean = np.mean(np.array(item_watch_times[int(item_id)], dtype=np.float64))
            user_mean = np.mean(np.array(user_watch_times[user_id], dtype=np.float64))
            debiased_user_value = value - item_mean
            debiased_item_value = value - user_mean
            debias_user_watch_times[user_id].append(debiased_user_value)
            debias_item_watch_times[int(item_id)].append(debiased_item_value)

    # 确定用户和物品观看时间的异常点，并进行clip
    item_bounds = {}
    for item_id, watch_time in debias_item_watch_times.items():
        item_arr = np.array(watch_time, dtype=np.float64)
        # item_arr = np.sqrt(np.exp(item_arr))  # 反log变换回原始域
        item_median = np.median(item_arr)
        item_mad = np.median(np.abs(item_arr - item_median))
        if item_mad < 1e-9:
            continue
        upper_bound = item_median + MODIFIED_Z_COEFF * item_mad
        lower_bound = item_median - MODIFIED_Z_COEFF * item_mad
        item_bounds[item_id] = (lower_bound, upper_bound)
        # item_arr = item_arr.clip(lower_bound, upper_bound)
        # if item_arr.shape[0] > 50:
        #     check_gaussian_small_sample(item_arr, title=f"Item_{item_id}_debias_WatchTime_mz")
    user_bounds = {}
    for user_id, watch_time in debias_user_watch_times.items():
        user_arr = np.array(watch_time, dtype=np.float64)
        user_median = np.median(user_arr)
        user_mad = np.median(np.abs(user_arr - user_median))
        if user_mad < 1e-9:
            continue
        upper_bound = user_median + MODIFIED_Z_COEFF * user_mad
        lower_bound = user_median - MODIFIED_Z_COEFF * user_mad
        user_bounds[user_id] = (lower_bound, upper_bound)
        # if user_arr.shape[0] > 50:
        #     check_gaussian_small_sample(user_arr, title=f"User_{user_id}_log_debias_WatchTime_mz")
    for user_id, item_ids in enumerate(user_seqs):
        for idx, item_id in enumerate(item_ids):
            watch_time = user_time_seqs[user_id][idx]
            # 确定最终边界(尽可能宽松，防止对信息的过度损害)
            max_upper_bound = float('-inf')
            min_lower_bound = float('+inf')
            if item_id in item_bounds:
                # 偏置加回去
                user_bias = np.mean(np.array(user_watch_times[user_id], dtype=np.float64))
                item_lower_bound, item_upper_bound = item_bounds[item_id]
                max_upper_bound = item_upper_bound + user_bias
                min_lower_bound = item_lower_bound + user_bias
            if user_id in user_bounds and item_id in item_watch_times:
                # 偏置加回去
                item_bias = np.mean(np.array(item_watch_times[int(item_id)], dtype=np.float64))
                user_lower_bound, user_upper_bound = user_bounds[user_id]
                max_upper_bound = max(max_upper_bound, user_upper_bound + item_bias)
                min_lower_bound = min(min_lower_bound, user_lower_bound + item_bias)
            # if min_upper_bound < max_lower_bound:
            #     print("Warning: Conflicting bounds for user {} and item {}, skipping...".format(user_id, item_id))
            #     continue
            if max_upper_bound == float('-inf'): # 单侧截取
                max_upper_bound = float('inf')
            if min_lower_bound == float('+inf'): # 单侧截取
                min_lower_bound = float('-inf')
            # clip异常点
            user_time_seqs[user_id][idx] = np.clip(float(watch_time), min_lower_bound, max_upper_bound)
    return [list(zip(user_seq, user_time_seq)) for user_seq, user_time_seq in zip(user_seqs, user_time_seqs)]


def build_watch_time_stats(user_sequences, max_seq_length, holdout: int = 2):
    """Compute watch-time stats on the training portion only.

    Args:
        user_sequences: Full per-user sequences (item, watch_time) tuples.
        max_seq_length: Maximum sequence length to consider for stats.
        holdout: Number of tail interactions to drop to avoid leakage.

    Returns:
        dict with item_time_stats, user_time_stats, global_time_stats (debiased),
        item_mean_bias_stats, user_mean_bias_stats, and global_item/user_mean_bias_stats.
    """
    item_values = defaultdict(list)
    user_values = defaultdict(list)
    global_values = []

    # First pass: collect raw watch times for item/global stats.
    for user_id, sequence in enumerate(user_sequences):
        cutoff = max(0, len(sequence) - holdout)
        train_slice = sequence[:cutoff][-max_seq_length:]
        for entry in train_slice:
            item_id, watch_time = entry[0], entry[1]
            value = float(watch_time)
            item_values[item_id].append(value)
            user_values[user_id].append(value)
            global_values.append(value)

    global_arr = np.array(global_values, dtype=np.float64)
    global_item_mean_bias_stats = { 'mean': float(np.mean(global_arr)), 'std': float(np.std(global_arr)) }
    global_user_mean_bias_stats = { 'mean': float(np.mean(global_arr)), 'std': float(np.std(global_arr)) }
    user_mean_bias_stats, item_mean_bias_stats = {}, {}
    for uid, vals in user_values.items():
        arr = np.array(vals, dtype=np.float64)
        user_mean_bias_stats[uid] = float(np.mean(arr))
    for item, vals in item_values.items():
        arr = np.array(vals, dtype=np.float64)
        item_mean_bias_stats[item] = float(np.mean(arr))

    # 去偏后的values
    user_debiased_values = defaultdict(list)
    item_debiased_values = defaultdict(list)
    for user_id, sequence in enumerate(user_sequences):
        cutoff = max(0, len(sequence) - holdout)
        train_slice = sequence[:cutoff][-max_seq_length:]
        for entry in train_slice:
            item_id, watch_time = entry[0], entry[1]
            item_mean = item_mean_bias_stats[item_id] if item_id in item_mean_bias_stats else global_item_mean_bias_stats['mean']
            debiased_user_value = watch_time - item_mean
            user_debiased_values[user_id].append(debiased_user_value)
            user_mean = user_mean_bias_stats[user_id] if user_id in user_mean_bias_stats else global_user_mean_bias_stats['mean']
            debiased_item_value = watch_time - user_mean
            item_debiased_values[item_id].append(debiased_item_value)

    global_item_time_arr = []
    item_time_stats = {}
    for item, vals in item_debiased_values.items():
        arr = np.array(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        global_item_time_arr.extend(vals)
        if std <= 1e-9:
            std = 1.0
        item_time_stats[item] = {'mean': mean, 'std': std}
    global_item_time_arr = np.array(global_item_time_arr, dtype=np.float64)
    global_item_time_stats = { 'mean': float(np.mean(global_item_time_arr)), 'std': float(np.std(global_item_time_arr)) }

    global_user_time_arr = []
    user_time_stats = {}
    for uid, vals in user_debiased_values.items():
        arr = np.array(vals, dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        global_user_time_arr.extend(vals)
        if std <= 1e-9:
            std = 1.0
        user_time_stats[uid] = {'mean': mean, 'std': std}
    global_user_time_arr = np.array(global_user_time_arr, dtype=np.float64)
    global_user_time_stats = { 'mean': float(np.mean(global_user_time_arr)), 'std': float(np.std(global_user_time_arr)) }

    return {
        'item_time_stats': item_time_stats,
        'user_time_stats': user_time_stats,
        'global_time_stats': {
            'item_level': global_item_time_stats,
            'user_level': global_user_time_stats,
        },
        'item_mean_bias_stats': item_mean_bias_stats,
        'user_mean_bias_stats': user_mean_bias_stats,
        'global_item_mean_bias_stats': global_item_mean_bias_stats,
        'global_user_mean_bias_stats': global_user_mean_bias_stats,
    }


class RecWithContrastiveLearningDataset(Dataset):
    def __init__(self, args, user_seq, test_neg_items=None, data_type='train', \
                similarity_model_type='offline'):
        self.args = args
        self.user_seq_with_time = user_seq
        self.user_seq = [sequence_to_item_ids(seq) for seq in user_seq]
        self.user_watch_times = [sequence_to_watch_times(seq) for seq in user_seq]
        # if data_type == 'train':
        #     self.user_id, self.user_seq, self.user_watch_times = self._preprocess(self.user_seq, self.user_watch_times)
        # self.item_time_stats = getattr(args, 'item_time_stats', None) or _build_item_watch_time_stats(self.user_seq_with_time)
        # self.user_time_stats = getattr(args, 'user_time_stats', {})
        # self.global_time_stats = getattr(args, 'global_watch_time_stats', {'mean': 0.0, 'std': 1.0})
        self.test_neg_items = test_neg_items
        self.data_type = data_type
        self.max_len = args.max_seq_length
        if not hasattr(self.args, 'item_time_stats'):
            self.args.item_time_stats = None
        if not hasattr(self.args, 'user_time_stats'):
            self.args.user_time_stats = {}
        if not hasattr(self.args, 'global_item_time_stats'):
            self.args.global_item_time_stats = {'mean': 0.0, 'std': 1.0}
        if not hasattr(self.args, 'global_user_time_stats'):
            self.args.global_user_time_stats = {'mean': 0.0, 'std': 1.0}
        if not hasattr(self.args, 'item_mean_bias_stats'):
            self.args.item_mean_bias_stats = {}
        if not hasattr(self.args, 'user_mean_bias_stats'):
            self.args.user_mean_bias_stats = {}
        if not hasattr(self.args, 'global_item_mean_bias_stats'):
            self.args.global_item_mean_bias_stats = {'mean': 0.0, 'std': 1.0}
        if not hasattr(self.args, 'global_user_mean_bias_stats'):
            self.args.global_user_mean_bias_stats = {'mean': 0.0, 'std': 1.0}
        if self.test_neg_items is not None and len(self.test_neg_items) != len(self.user_seq):
            raise ValueError("Length of test_neg_items must match number of user sequences.")
        # currently apply one transform, will extend to multiples
        # it takes one sequence of items as input, and apply augmentation operation to get another sequence
        item_adjustment_model = getattr(args, 'item_adjustment_model', None)
        if similarity_model_type=='offline':
            self.similarity_model = args.offline_similarity_model
        elif similarity_model_type=='online':
            self.similarity_model = args.online_similarity_model
        elif similarity_model_type=='hybrid':
            self.similarity_model = [args.offline_similarity_model, args.online_similarity_model]
        print("Similarity Model Type:", similarity_model_type)
        self.augmentations = {
            'crop': Crop(tao=args.tao),
            'mask': Mask(
                gamma=args.gamma,
                threshold=args.mask_score_threshold,
                item_time_stats=self.args.item_time_stats,
                user_time_stats=self.args.user_time_stats,
                global_item_time_stats=self.args.global_item_time_stats,
                global_user_time_stats=self.args.global_user_time_stats,
                item_mean_bias_stats=self.args.item_mean_bias_stats,
                user_mean_bias_stats=self.args.user_mean_bias_stats,
                global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
            ),
            'reorder': Reorder(beta=args.beta),
            'substitute': Substitute(
                self.similarity_model,
                substitute_rate=args.substitute_rate,
                threshold=args.substitute_score_threshold,
                item_adjustment_model=item_adjustment_model,
                item_time_stats=self.args.item_time_stats,
                user_time_stats=self.args.user_time_stats,
                global_item_time_stats=self.args.global_item_time_stats,
                global_user_time_stats=self.args.global_user_time_stats,
                item_mean_bias_stats=self.args.item_mean_bias_stats,
                user_mean_bias_stats=self.args.user_mean_bias_stats,
                global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
            ),
            'insert': Insert(
                self.similarity_model,
                insert_rate=args.insert_rate,
                max_insert_num_per_pos=args.max_insert_num_per_pos,
                augment_threshold=self.args.augment_threshold,
                score_threshold=args.insert_score_threshold,
                item_adjustment_model=item_adjustment_model,
                item_time_stats=self.args.item_time_stats,
                user_time_stats=self.args.user_time_stats,
                global_item_time_stats=self.args.global_item_time_stats,
                global_user_time_stats=self.args.global_user_time_stats,
                item_mean_bias_stats=self.args.item_mean_bias_stats,
                user_mean_bias_stats=self.args.user_mean_bias_stats,
                global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
            ),
            'random': Random(
                tao=args.tao,
                gamma=args.gamma,
                beta=args.beta,
                item_similarity_model=self.similarity_model,
                insert_rate=args.insert_rate,
                max_insert_num_per_pos=args.max_insert_num_per_pos,
                substitute_rate=args.substitute_rate,
                mask_score_threshold=args.mask_score_threshold,
                substitute_score_threshold=args.substitute_score_threshold,
                insert_score_threshold=args.insert_score_threshold,
                augment_threshold=self.args.augment_threshold,
                augment_type_for_short=self.args.augment_type_for_short,
                item_adjustment_model=item_adjustment_model,
                item_time_stats=self.args.item_time_stats,
                user_time_stats=self.args.user_time_stats,
                global_item_time_stats=self.args.global_item_time_stats,
                global_user_time_stats=self.args.global_user_time_stats,
                item_mean_bias_stats=self.args.item_mean_bias_stats,
                user_mean_bias_stats=self.args.user_mean_bias_stats,
                global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
            ),
            'combinatorial_enumerate': CombinatorialEnumerate(
                tao=args.tao,
                gamma=args.gamma,
                beta=args.beta,
                item_similarity_model=self.similarity_model,
                insert_rate=args.insert_rate,
                max_insert_num_per_pos=args.max_insert_num_per_pos,
                substitute_rate=args.substitute_rate,
                n_views=args.n_views,
                item_adjustment_model=item_adjustment_model,
                item_time_stats=self.args.item_time_stats,
                user_time_stats=self.args.user_time_stats,
                global_item_time_stats=self.args.global_item_time_stats,
                global_user_time_stats=self.args.global_user_time_stats,
                item_mean_bias_stats=self.args.item_mean_bias_stats,
                user_mean_bias_stats=self.args.user_mean_bias_stats,
                global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
                insert_score_threshold=args.insert_score_threshold,
                substitute_score_threshold=args.substitute_score_threshold,
                mask_score_threshold=args.mask_score_threshold,
            ),
        }
        if self.args.base_augment_type not in self.augmentations:
            raise ValueError(f"augmentation type: '{self.args.base_augment_type}' is invalided")
        print(f"Creating Contrastive Learning Dataset using '{self.args.base_augment_type}' data augmentation")
        self.base_transform = self.augmentations[self.args.base_augment_type]
        # number of augmentations for each sequences, current support two
        self.n_views = self.args.n_views

    def _one_pair_data_augmentation(self, user_id, input_ids, input_watch_times):
        '''
        provides two positive samples given one sequence
        '''
        augmented_seqs = []
        augmented_times = []
        for i in range(2):
            augmented_input_ids, augmented_watch_times = self.base_transform(input_ids, input_watch_times, user_id=user_id)
            assert len(augmented_input_ids) == len(augmented_watch_times)
            scores = normalize_watch_times(
                augmented_watch_times,
                sequence=augmented_input_ids,
                item_time_stats=self.args.item_time_stats,
                user_time_stats=self.args.user_time_stats,
                user_id=user_id,
                global_item_time_stats=self.args.global_item_time_stats,
                global_user_time_stats=self.args.global_user_time_stats,
                item_mean_bias_stats=self.args.item_mean_bias_stats,
                user_mean_bias_stats=self.args.user_mean_bias_stats,
                global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
            )
            # scores = debias_watch_times(
            #     augmented_watch_times,
            #     sequence=augmented_input_ids,
            #     item_time_stats=self.args.item_time_stats,
            #     user_time_stats=self.args.user_time_stats,
            #     user_id=user_id,
            #     global_time_stats=self.args.global_time_stats,
            # )
            pad_len = self.max_len - len(augmented_input_ids)
            augmented_input_ids = [0] * pad_len + augmented_input_ids
            scores = [None] * pad_len + scores

            augmented_input_ids = augmented_input_ids[-self.max_len:] # 截取多余的部分
            scores = scores[-self.max_len:]
            scores = [entry if entry is not None else [0.0, 0.0, 0.0] for entry in scores]
            cur_tensors = (
                torch.tensor(augmented_input_ids, dtype=torch.long)
            )
            cur_time_tensors = (
                torch.tensor(scores, dtype=torch.float)
            )
            augmented_seqs.append(cur_tensors)
            augmented_times.append(cur_time_tensors)
        return augmented_seqs, augmented_times

    def _prepare_watch_times(self, input_watch_times, length):
        if input_watch_times and len(input_watch_times) == length:
            if any(wt is not None for wt in input_watch_times):
                prepared = [wt if wt is not None else (idx + 1) for idx, wt in enumerate(input_watch_times)]
            else:
                prepared = [idx + 1 for idx in range(length)]
        else:
            prepared = [idx + 1 for idx in range(length)]
        return prepared

    # def _normalize_watch_time_features(self, sequence, watch_times, user_id=None):
    #     scale_factor = getattr(self.args, 'watch_time_scale', 2.0)
    #     triple_scores = normalize_watch_times(
    #         watch_times,
    #         sequence=sequence,
    #         scale_factor=scale_factor,
    #         item_time_stats=self.item_time_stats,
    #         user_time_stats=self.user_time_stats,
    #         user_id=user_id,
    #         global_time_stats=self.global_time_stats,
    #     )

    #     normalized = []
    #     for idx, triple in enumerate(triple_scores):
    #         if triple is None:
    #             normalized.append([0.0, 0.0, 0.0])
    #         else:
    #             normalized.append(triple)

    #     missing_indices = [idx for idx, triple in enumerate(triple_scores) if triple is None]
    #     assert not missing_indices, f"Missing watch-time stats for items at positions: {missing_indices}"

    #     return normalized

    def _test_data_augmentation(self, input_ids, input_watch_times, user_id=None):
        augmented_ids = list(input_ids)
        watch_times = self._prepare_watch_times(input_watch_times, len(augmented_ids)) if augmented_ids else []

        # substitute_op = self.augmentations.get('substitute')
        # if substitute_op and augmented_ids:
        #     substituted_ids = substitute_op(augmented_ids, watch_times if watch_times else None)
        #     substituted_indices = [idx for idx, (before, after) in enumerate(zip(augmented_ids, substituted_ids)) if before != after]
        #     augmented_ids = substituted_ids
        #     watch_times = self._mark_watch_times(watch_times, substituted_indices, mode='high')

        mask_op = self.augmentations.get('mask')
        if mask_op and augmented_ids:
            masked_ids = mask_op(augmented_ids, watch_times if watch_times else None, user_id=user_id)
            watch_times = [wt for i, wt in enumerate(watch_times) if masked_ids[i] != 0]
            augmented_ids = [id for id in masked_ids if id != 0]

        insert_op = self.augmentations.get('insert')
        if insert_op and augmented_ids:
            augmented_ids = insert_op(augmented_ids, watch_times if watch_times else None, user_id=user_id)

        pad_len = self.max_len - len(augmented_ids)
        augmented_ids = [0] * pad_len + augmented_ids
        augmented_ids = augmented_ids[-self.max_len:]

        updated_input_tensor = torch.tensor(augmented_ids, dtype=torch.long)

        return updated_input_tensor, watch_times
    
    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer, index, input_watch_times, target_watch_times=None):
        # make a deep copy to avoid original sequence be modified
        copied_input_ids = copy.deepcopy(input_ids)
        scores = normalize_watch_times(
            input_watch_times,
            sequence=copied_input_ids,
            item_time_stats=self.args.item_time_stats,
            user_time_stats=self.args.user_time_stats,
            user_id=user_id,
            global_item_time_stats=self.args.global_item_time_stats,
            global_user_time_stats=self.args.global_user_time_stats,
            item_mean_bias_stats=self.args.item_mean_bias_stats,
            user_mean_bias_stats=self.args.user_mean_bias_stats,
            global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
            global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
        ) # BUG 要不要使用原始特征
        # scores = debias_watch_times(
        #     input_watch_times,
        #     sequence=copied_input_ids,
        #     item_time_stats=self.args.item_time_stats,
        #     user_time_stats=self.args.user_time_stats,
        #     user_id=user_id,
        #     global_time_stats=self.args.global_time_stats,
        # )
        scores = [entry if entry is not None else [0.0, 0.0, 0.0] for entry in scores]
        target_scores = normalize_watch_times(
            target_watch_times,
            sequence=target_pos,
            item_time_stats=self.args.item_time_stats,
            user_time_stats=self.args.user_time_stats,
            user_id=user_id,
            global_item_time_stats=self.args.global_item_time_stats,
            global_user_time_stats=self.args.global_user_time_stats,
            item_mean_bias_stats=self.args.item_mean_bias_stats,
            user_mean_bias_stats=self.args.user_mean_bias_stats,
            global_item_mean_bias_stats=self.args.global_item_mean_bias_stats,
            global_user_mean_bias_stats=self.args.global_user_mean_bias_stats,
        ) if target_watch_times is not None else []
        target_scores = [entry if entry is not None else [0.0, 0.0, 0.0] for entry in target_scores]
        if not target_scores:
            target_scores = [[0.0, 0.0, 0.0] for _ in range(len(target_pos))]
        target_neg = []
        seq_set = set(items)
        for _ in copied_input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))

        pad_len = self.max_len - len(copied_input_ids)
        copied_input_ids = [0] * pad_len + copied_input_ids
        pad_vector = [0.0, 0.0, 0.0]
        scores = [pad_vector[:] for _ in range(pad_len)] + scores
        target_scores = [pad_vector[:] for _ in range(pad_len)] + target_scores
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        copied_input_ids = copied_input_ids[-self.max_len:]
        scores = scores[-self.max_len:]
        target_scores = target_scores[-self.max_len:]
        target_pos = target_pos[-self.max_len:]
        target_neg = target_neg[-self.max_len:]

        assert len(copied_input_ids) == self.max_len
        assert len(scores) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        watch_time_tensor = torch.tensor(scores, dtype=torch.float)
        target_watch_time_tensor = torch.tensor(target_scores, dtype=torch.float)
        if self.test_neg_items is not None:
            test_samples = self.test_neg_items[index]
            if len(test_samples) == 0:
                raise ValueError("test_neg_items must provide at least one negative sample per user.")

            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long), # user_id for testing
                torch.tensor(copied_input_ids, dtype=torch.long),
                watch_time_tensor,
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                target_watch_time_tensor,
                torch.tensor(test_samples, dtype=torch.long),
            )
        else:
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),  # user_id for testing
                torch.tensor(copied_input_ids, dtype=torch.long),
                watch_time_tensor,
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                target_watch_time_tensor,
            )

        return cur_rec_tensors

    def _add_noise_interactions(self, items, watch_times):
        copied_items = copy.deepcopy(items)
        copied_watch_times = list(watch_times) if watch_times else [None] * len(copied_items)
        insert_nums = max(int(self.args.noise_ratio*len(copied_items)), 0)
        if insert_nums == 0:
            return copied_items, copied_watch_times
        insert_idx = random.choices([i for i in range(len(copied_items))], k=insert_nums)
        inserted_items = []
        inserted_watch_times = []
        for index, item in enumerate(copied_items):
            if index in insert_idx:
                item_id = random.randint(1, self.args.item_size-2)
                while item_id in copied_items:
                    item_id = random.randint(1, self.args.item_size-2)
                inserted_items.append(item_id)
                inserted_watch_times.append(None)
            inserted_items.append(item)
            inserted_watch_times.append(copied_watch_times[index] if copied_watch_times else None)
        return inserted_items, inserted_watch_times

    def __getitem__(self, index):
        user_id = index
        items = self.user_seq[index]
        watch_times = self.user_watch_times[index]
        # if self.data_type == 'train':
        #     user_id = self.user_id[index]
        #     items = self.user_seq[index]
        #     watch_times = self.user_watch_times[index]

        assert self.data_type in {"train", "valid", "test"}

        # [0, 1, 2, 3, 4, 5, 6]
        # train [0, 1, 2, 3]
        # target [1, 2, 3, 4]
        if self.data_type == "train": # TODO 过短的没处理?!
            input_ids = items[:-3][-self.max_len:]
            input_watch_times = watch_times[:-3][-self.max_len:] if watch_times else []
            target_pos = items[1:-2][-self.max_len:]
            target_watch_times = watch_times[1:-2][-self.max_len:] if watch_times else []
            answer = [0] # no use
            # input_ids = items[:-1]
            # input_watch_times = watch_times[:-1]
            # target_pos = items[1:]
            # answer = [0] # no use
        elif self.data_type == 'valid':
            input_ids = items[:-2][-self.max_len:]
            target_pos = items[1:-1][-self.max_len:]
            input_watch_times = watch_times[:-2][-self.max_len:] if watch_times else []
            target_watch_times = watch_times[1:-1][-self.max_len:] if watch_times else []
            answer = [items[-2]]
        elif self.data_type == 'test':
            input_ids = items[:-1][-self.max_len:]
            target_pos = items[1:][-self.max_len:]
            input_watch_times = watch_times[:-1][-self.max_len:] if watch_times else []
            target_watch_times = watch_times[1:][-self.max_len:] if watch_times else []
            answer = [items[-1]]
        else:
            # test不要加噪声！！！
            assert False, "data_type for noise addition should not be 'other' during testing"
            items_with_noise, watch_times_with_noise = self._add_noise_interactions(items, watch_times)
            input_ids = items_with_noise[:-1]
            target_pos = items_with_noise[1:]
            answer = [items_with_noise[-1]]
            input_watch_times = watch_times_with_noise[:-1]
        if self.data_type == "train":
            # 随机Crop成一个序列
            # idx = random.randint(0, len(input_ids)-1) if len(input_ids)>1 else 0
            # input_ids, input_watch_times = input_ids[:idx+1], input_watch_times[:idx+1] if input_watch_times else []
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, \
                                            target_pos, answer, index, input_watch_times, target_watch_times)
            cf_tensors_list = []
            # if n_views == 2, then it's downgraded to pair-wise contrastive learning
            total_augmentaion_pairs = nCr(self.n_views, 2)
            for i in range(total_augmentaion_pairs):
                cf_tensors_list.append(self._one_pair_data_augmentation(user_id, input_ids, input_watch_times))
            return (cur_rec_tensors, cf_tensors_list)
        elif self.data_type == 'valid':
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, \
                                target_pos, answer, index, input_watch_times, target_watch_times)
            return cur_rec_tensors
        elif self.data_type == 'test':
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, \
                                target_pos, answer, index, input_watch_times, target_watch_times)
            return cur_rec_tensors
        else:
            cur_rec_tensors = self._data_sample_rec_task(user_id, items_with_noise, input_ids, \
                                target_pos, answer, index, input_watch_times, target_watch_times)
            # 根据cur_rec_tensors[1]即新的input_ids获取对应的input_watch_times进行增强
            # aug_input_ids, watch_times = self._test_data_augmentation(input_ids, input_watch_times)
            # rec_tensor_list = list(cur_rec_tensors)
            # rec_tensor_list[1] = aug_input_ids
            # cur_rec_tensors = tuple(rec_tensor_list)
            return cur_rec_tensors

    def __len__(self):
        '''
        consider n_view of a single sequence as one sample
        '''
        return len(self.user_seq)


class ItemAdjustmentDataset(Dataset):
    """Dataset that generates reverse-noise sequences for item refinement.

    Each sample returns the original clean sequence segment along with its
    noisy counterpart (constructed via reverse insert / reverse substitute),
    per-position noise labels, and the ground-truth items that should be
    recovered for noisy positions. Only the last ``args.max_seq_length`` items
    are retained to stay compatible with transformer inputs.
    """

    def __init__(self, args, user_seq, data_type: str = 'train', noise_ratio: float = 0.15,
                 insert_portion: float = 0.5, substitute_keep_prob: float = 0.5,
                 random_seed: int = 42) -> None:
        if data_type not in {'train', 'valid', 'test'}:
            raise ValueError(f"Unsupported data_type '{data_type}'")

        self.args = args
        self.user_seq_with_time = user_seq
        self.user_seq = [sequence_to_item_ids(seq) for seq in user_seq]
        self.user_watch_times = [sequence_to_watch_times(seq) for seq in user_seq]
        self.data_type = data_type
        self.max_len = args.max_seq_length
        self.noise_ratio = max(0.0, min(1.0, noise_ratio))
        self.insert_portion = max(0.0, min(1.0, insert_portion))
        self.substitute_keep_prob = max(0.0, min(1.0, substitute_keep_prob))
        self.random = random.Random(random_seed)

    def __len__(self) -> int:
        return len(self.user_seq)

    def __getitem__(self, index: int):
        items = self.user_seq[index]
        watch_times = self.user_watch_times[index]

        if self.data_type == 'train':
            base_items = items[:-3]
            base_times = watch_times[:-3]
        elif self.data_type == 'valid':
            base_items = items[:-2]
            base_times = watch_times[:-2]
        else:
            base_items = items[:-1]
            base_times = watch_times[:-1]

        base_items = list(base_items)
        base_times = list(base_times)

        if not base_items:
            base_items = [0]
            base_times = [None]

        noise_items, noise_times, noise_labels, positive_items, positive_times = \
            self._build_noise_sequence(base_items, base_times)

        time_ids = _rank_times(base_times)
        noise_time_ids = _rank_times(noise_times)

        original_items_padded = torch.tensor(_pad_sequence(base_items, self.max_len), dtype=torch.long)
        noise_items_padded = torch.tensor(_pad_sequence(noise_items, self.max_len), dtype=torch.long)

        original_time_ids = torch.tensor(_pad_sequence(time_ids, self.max_len), dtype=torch.long)
        noise_time_ids = torch.tensor(_pad_sequence(noise_time_ids, self.max_len), dtype=torch.long)

        positive_items_padded = torch.tensor(_pad_sequence(positive_items, self.max_len), dtype=torch.long)
        positive_times_padded = torch.tensor(_pad_list(positive_times, self.max_len, 0.0), dtype=torch.float)

        noise_labels_padded = _pad_sequence(noise_labels, self.max_len, NOISE_LABEL_TO_ID['norm'])
        noise_mask = [1 if label != NOISE_LABEL_TO_ID['norm'] else 0 for label in noise_labels_padded]

        noise_labels_tensor = torch.tensor(noise_labels_padded, dtype=torch.long)
        noise_mask_tensor = torch.tensor(noise_mask, dtype=torch.float)

        sample = {
            'original_items': original_items_padded,
            'noise_items': noise_items_padded,
            'original_time_ids': original_time_ids,
            'noise_time_ids': noise_time_ids,
            'positive_items': positive_items_padded,
            'positive_times': positive_times_padded,
            'noise_labels': noise_labels_tensor,
            'noise_mask': noise_mask_tensor,
        }
        return sample

    def _build_noise_sequence(self, items: List[int], watch_times: List[int]) -> Tuple[List[int], List[int], List[int], List[int], List[float]]:
        length = len(items)
        noise_items = list(items)
        noise_times = list(watch_times)
        noise_labels = [NOISE_LABEL_TO_ID['norm']] * length
        positive_items = [0] * length
        positive_times = [0.0] * length

        if length == 0:
            return noise_items, noise_times, noise_labels, positive_items, positive_times

        total_noise = max(1, int(round(length * self.noise_ratio)))
        total_noise = min(total_noise, length)

        desired_insert_nodes = int(round(total_noise * self.insert_portion))
        desired_insert_nodes = min(total_noise, desired_insert_nodes)
        if desired_insert_nodes % 2 == 1:
            desired_insert_nodes -= 1

        inserted_nodes = 0
        occupied_positions = set()
        pending_substitutes = []

        candidate_centers = [idx for idx in range(1, length - 1)]
        self.random.shuffle(candidate_centers)

        for center in candidate_centers:
            if inserted_nodes >= desired_insert_nodes:
                break
            left_idx, right_idx = center - 1, center + 1

            if left_idx in occupied_positions or right_idx in occupied_positions:
                pending_substitutes.append(center)
                continue

            if inserted_nodes + 2 > desired_insert_nodes:
                break

            center_item = items[center]
            center_time = watch_times[center] if watch_times else None

            for pos in (left_idx, right_idx):
                positive_items[pos] = items[pos]
                original_time = watch_times[pos] if watch_times else None
                positive_times[pos] = float(original_time if original_time is not None else pos + 1)

                noise_items[pos] = center_item
                if noise_times:
                    noise_times[pos] = center_time

                noise_labels[pos] = NOISE_LABEL_TO_ID['insert']
                occupied_positions.add(pos)

            inserted_nodes += 2

        desired_substitute_nodes = total_noise - inserted_nodes

        available_positions = [idx for idx in range(length) if idx not in occupied_positions]
        self.random.shuffle(available_positions)

        substitute_positions = []
        for pos in pending_substitutes:
            if pos not in occupied_positions and pos < length:
                substitute_positions.append(pos)
                occupied_positions.add(pos)
                if len(substitute_positions) == desired_substitute_nodes:
                    break

        if len(substitute_positions) < desired_substitute_nodes:
            remaining = desired_substitute_nodes - len(substitute_positions)
            for pos in available_positions:
                if pos in occupied_positions:
                    continue
                substitute_positions.append(pos)
                occupied_positions.add(pos)
                if len(substitute_positions) == desired_substitute_nodes:
                    break

        for pos in substitute_positions:
            original_item = items[pos]
            positive_items[pos] = original_item
            original_time = watch_times[pos] if watch_times else None
            positive_times[pos] = float(original_time if original_time is not None else pos + 1)

            replace = self.random.random() > self.substitute_keep_prob
            if replace:
                noise_items[pos] = self._sample_random_item(exclude={original_item})
            else:
                noise_items[pos] = original_item

            noise_labels[pos] = NOISE_LABEL_TO_ID['substitute']

        # Replace missing watch-time entries with positional indices to avoid ``None`` downstream
        if noise_times:
            for idx in range(length):
                if noise_times[idx] is None:
                    noise_times[idx] = idx + 1
        else:
            noise_times = [idx + 1 for idx in range(length)]

        return noise_items, noise_times, noise_labels, positive_items, positive_times

    def _sample_random_item(self, exclude: set) -> int:
        low = 1
        high = self.args.item_size - 2
        if high < low:
            return low
        item = self.random.randint(low, high)
        attempts = 0
        while item in exclude and attempts < 10:
            item = self.random.randint(low, high)
            attempts += 1
        if item in exclude:
            item = (exclude.pop() + 1) % (high + 1)
            if item == 0:
                item = 1
        return item

class SASRecDataset(Dataset):

    def __init__(self, args, user_seq, test_neg_items=None, data_type='train'):
        self.args = args
        self.user_seq_with_time = user_seq
        self.user_seq = [sequence_to_item_ids(seq) for seq in user_seq]
        self.user_watch_times = [sequence_to_watch_times(seq) for seq in user_seq]
        self.test_neg_items = test_neg_items
        self.data_type = data_type
        self.max_len = args.max_seq_length
        if self.test_neg_items is not None and len(self.test_neg_items) != len(self.user_seq):
            raise ValueError("Length of test_neg_items must match number of user sequences.")

    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer, index):
        # make a deep copy to avoid original sequence be modified
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))

        pad_len = self.max_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        input_ids = input_ids[-self.max_len:]
        target_pos = target_pos[-self.max_len:]
        target_neg = target_neg[-self.max_len:]

        assert len(input_ids) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        if self.test_neg_items is not None:
            test_samples = self.test_neg_items[index]
            if len(test_samples) == 0:
                raise ValueError("test_neg_items must provide at least one negative sample per user.")

            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long), # user_id for testing
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                torch.tensor(test_samples, dtype=torch.long),
            )
        else:
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),  # user_id for testing
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
            )

        return cur_rec_tensors

    def __getitem__(self, index):

        user_id = index
        items = self.user_seq[index]

        assert self.data_type in {"train", "valid", "test"}

        # [0, 1, 2, 3, 4, 5, 6]
        # train [0, 1, 2, 3]
        # target [1, 2, 3, 4]

        # valid [0, 1, 2, 3, 4]
        # answer [5]

        # test [0, 1, 2, 3, 4, 5]
        # answer [6]
        if self.data_type == "train":
            input_ids = items[:-3]
            target_pos = items[1:-2]
            answer = [0] # no use

        elif self.data_type == 'valid':
            input_ids = items[:-2]
            target_pos = items[1:-1]
            answer = [items[-2]]

        else:
            input_ids = items[:-1]
            target_pos = items[1:]
            answer = [items[-1]]

        return self._data_sample_rec_task(user_id, items, input_ids, \
                        target_pos, answer, index)

    def __len__(self):
        return len(self.user_seq)

if __name__ == '__main__':
    import argparse
    from utils import get_user_seqs, set_seed
    from torch.utils.data import DataLoader, RandomSampler
    from tqdm import tqdm
    parser = argparse.ArgumentParser()

    parser.add_argument('--data_dir', default='../data/', type=str)
    parser.add_argument('--output_dir', default='output/', type=str)
    parser.add_argument('--data_name', default='Beauty', type=str)
    parser.add_argument('--do_eval', action='store_true')
    parser.add_argument('--model_idx', default=1, type=int, help="model idenfier 10, 20, 30...")

    #data augmentation args
    parser.add_argument('--base_augment_type', default='reorder', type=str, \
                        help="data augmentation types. Chosen from mask, crop, reorder, random.")
    # model args
    parser.add_argument("--model_name", default='CL4SRec', type=str)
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
    parser.add_argument("--batch_size", type=int, default=2, help="number of batch_size")
    parser.add_argument("--epochs", type=int, default=200, help="number of epochs")
    parser.add_argument("--no_cuda", action="store_true")
    parser.add_argument("--log_freq", type=int, default=1, help="per epoch print res")
    parser.add_argument("--seed", default=42, type=int)
    ## contrastive learning related
    parser.add_argument('--temperature', default= 1.0, type=float,
                        help='softmax temperature (default:  1.0)')
    parser.add_argument('--n_views', default=2, type=int, metavar='N',
                        help='Number of augmented data for each sequence')
    parser.add_argument("--cf_weight", type=float, default=0.2, \
                        help="weight of contrastive learning task")
    parser.add_argument("--rec_weight", type=float, default=1.0, \
                        help="weight of contrastive learning task")

    #learning related
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight_decay of adam")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="adam first beta value")
    parser.add_argument("--adam_beta2", type=float, default=0.999, help="adam second beta value")
    parser.add_argument("--gpu_id", type=str, default="0", help="gpu_id")

    args = parser.parse_args()
    set_seed(args.seed)
    args.data_file = args.data_dir + args.data_name + '.txt'
    user_seq, max_item, valid_rating_matrix, test_rating_matrix = \
        get_user_seqs(args.data_file)
    args.item_size = max_item + 2
    train_dataset = RecWithContrastiveLearningDataset(args, user_seq, data_type='train')
    train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=1)
    rec_cf_data_iter = tqdm(enumerate(train_dataloader), total=len(train_dataloader))

    for i, (rec_batch, cf_batch) in rec_cf_data_iter:
        for j in range(len(rec_batch)):
            print("tensor ", j,rec_batch[j])
        print("cf_batch:", cf_batch)
        if i >2:
            break
#     print("----- sasrec ------")
#     train_dataset = SASRecDataset(args, user_seq, data_type='train')
#     train_sampler = RandomSampler(train_dataset)
#     train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=1)
#     rec_cf_data_iter = tqdm(enumerate(train_dataloader), total=len(train_dataloader))

#     for i, rec_batch in rec_cf_data_iter:
#         for j in range(len(rec_batch)):
#             print("tensor ", j,rec_batch[j])
#         if i >2:
#             break
