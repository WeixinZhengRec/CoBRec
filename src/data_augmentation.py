import random
import copy
import itertools
import numpy as np

import math
import torch

WATCH_TIME_FEATURE_DIM = 3
WATCH_TIME_PAD_VECTOR = [0.0] * WATCH_TIME_FEATURE_DIM
TIME_MODLE_DIM = 3

def debias_watch_times(
    watch_times,
    sequence,
    user_id,
    item_mean_bias_stats=None,
    user_mean_bias_stats=None,
    global_item_mean_bias_stats=None,
    global_user_mean_bias_stats=None,
):
    """基于训练集统计的去偏处理，消除数据泄露与分布漂移。

    去偏使用 ``item_mean_bias_stats`` / ``user_mean_bias_stats``，缺失则回退到
    ``global_item_mean_bias_stats`` / ``global_user_mean_bias_stats``。
    """
    assert any([wt is not None for wt in watch_times]), "At least one watch_time should be valid."
    if not watch_times:
        return []
    # 去偏只需要减均值，不需要除以标准差
    log_values = torch.tensor(watch_times, dtype=torch.float64)

    # 用户去偏物品属性
    item_means = torch.zeros_like(log_values)
    user_valid_debias = torch.ones_like(log_values, dtype=torch.int8)
    for idx, item_id in enumerate(sequence):
        if item_mean_bias_stats and item_id in item_mean_bias_stats:
            item_means[idx] = item_mean_bias_stats[item_id]
        elif global_item_mean_bias_stats:
            item_means[idx] = global_item_mean_bias_stats.get('mean', 0.0)
            user_valid_debias[idx] = 0
    debiased_user = log_values - item_means

    # 物品去偏用户习惯
    user_means = torch.zeros_like(log_values)
    item_valid_debias = torch.ones_like(log_values, dtype=torch.int8)
    for idx in range(len(log_values)):
        if user_mean_bias_stats and user_id in user_mean_bias_stats:
            user_means[idx] = user_mean_bias_stats[user_id]
        elif global_user_mean_bias_stats:
            user_means[idx] = global_user_mean_bias_stats.get('mean', 0.0)
            item_valid_debias[idx] = 0
    debiased_item = log_values - user_means

    return debiased_user, debiased_item, user_valid_debias, item_valid_debias

def normalize_watch_times(
    watch_times,
    sequence,
    user_id,
    item_time_stats=None,
    user_time_stats=None,
    global_item_time_stats=None,
    global_user_time_stats=None,
    item_mean_bias_stats=None,
    user_mean_bias_stats=None,
    global_item_mean_bias_stats=None,
    global_user_mean_bias_stats=None,
):
    """基于训练集统计的归一化，消除数据泄露与分布漂移。

    标准化使用去偏后的 ``item_time_stats`` / ``user_time_stats``，缺失则回退到
    ``global_item_time_stats`` / ``global_user_time_stats``。
    去偏使用 ``item_mean_bias_stats`` / ``user_mean_bias_stats``，缺失则回退到
    ``global_item_mean_bias_stats`` / ``global_user_mean_bias_stats``。
    """
    if not watch_times:
        return []
    assert any([wt is not None for wt in watch_times]), "At least one watch_time should be valid."

    debias_user, debias_item, user_valid_debias, item_valid_debias = debias_watch_times(
        watch_times,
        sequence=sequence,
        user_id=user_id,
        item_mean_bias_stats=item_mean_bias_stats,
        user_mean_bias_stats=user_mean_bias_stats,
        global_item_mean_bias_stats=global_item_mean_bias_stats,
        global_user_mean_bias_stats=global_user_mean_bias_stats,
    )
    # 用户归一化
    user_mean, user_std = 0.0, 1.0
    if user_time_stats is not None and user_id is not None:
        stats = user_time_stats.get(user_id)
        if stats:
            user_mean = stats.get('mean', 0.0)
            user_std = stats.get('std', 1.0)
        elif global_user_time_stats:
            user_mean = global_user_time_stats.get('mean', 0.0)
            user_std = global_user_time_stats.get('std', 1.0)
    elif global_user_time_stats:
        user_mean = global_user_time_stats.get('mean', 0.0)
        user_std = global_user_time_stats.get('std', 1.0)
    standardized_user = (debias_user - user_mean) / user_std
    # standardized_user = debias_user - user_mean
    user_probs = torch.special.ndtr(standardized_user)
    # 物品归一化
    item_means, item_stds = torch.zeros_like(debias_item), torch.ones_like(debias_item)
    for idx, item_id in enumerate(sequence):
        if item_time_stats and item_id in item_time_stats:
            stats = item_time_stats[item_id]
            item_means[idx] = stats.get('mean', 0.0)
            item_stds[idx] = stats.get('std', 1.0)
        elif global_item_time_stats:
            item_means[idx] = global_item_time_stats.get('mean', 0.0)
            item_stds[idx] = global_item_time_stats.get('std', 1.0)
    standardized_item = (debias_item - item_means) / item_stds
    # standardized_item = debias_item - item_means
    item_probs = torch.special.ndtr(standardized_item)
    user_probs[user_valid_debias == 0] = 0 # 因为dropout的存在可以表示不确定的意思
    item_probs[item_valid_debias == 0] = 0 # 因为dropout的存在可以表示不确定的意思
    #  +融合
    fused_probs = (user_probs * user_valid_debias + item_probs * item_valid_debias) / \
                  (user_valid_debias + item_valid_debias + 1e-9)
    fused_probs[user_valid_debias + item_valid_debias == 0] = 0.5
    # *融合
    # fused_probs = (user_probs ** user_valid_debias) * (item_probs ** item_valid_debias)
    # fused_probs[user_valid_debias + item_valid_debias == 0] = 0.5 * 0.5
    if WATCH_TIME_FEATURE_DIM == 3:
        return list(zip(user_probs.tolist(), item_probs.tolist(), fused_probs.tolist()))
    elif WATCH_TIME_FEATURE_DIM == 6:
        # 原始数据
        original_probs = torch.tensor([score for score in watch_times if score is not None])
        # 高斯标准化
        original_mean = global_item_mean_bias_stats.get('mean', 0)
        original_std = global_item_mean_bias_stats.get('std', 1)
        original_standardized = (original_probs - original_mean) / original_std
        return list(zip(user_probs.tolist(), item_probs.tolist(), fused_probs.tolist(), 
                        standardized_user.tolist(), standardized_item.tolist(), original_standardized.tolist()))

def select_positions_by_score_linear(scores, threshold, mode, base_rate, split='train'):
    """基于正则化得分按概率选择序列位置。

    参数:
        scores: 正则化后的观看时长得分列表，元素范围为 ``[0, 1]`` 或 ``None``。
        threshold: 用于划分高低得分的阈值；``mode='prefer_low'`` 时阈值越大越容易触发，
            ``mode='prefer_high'`` 时阈值越大越不容易触发。
        mode: 仅支持 ``'prefer_low'`` 或 ``'prefer_high'``，决定更偏向阈值哪一侧的元素。
        base_rate: 取值 0-1 的缩放系数，用于控制总体触发概率强度而无需调整阈值。
        等价于: prefer = relu(linear(scores)),不同的增强方式有不同的linear
    """
    def _score_probability(score, threshold, mode, base_rate):
        """TODO 重构了函数的逻辑,原来的low传入时需要把threshold变成1-threshold
        基于置信度阈值计算得分概率:将原始得分转换为置信度，并根据置信度是否达到阈值来决定是否采用该得分，最终返回基于基础概率和置信度优势计算的概率值。
        
        Args:
            score (float): 原始得分值，范围必须在[0, 1]之间
            threshold (float): 置信度阈值，只有转换后的置信度达到此阈值才会计算非零概率
            mode (str): 得分偏好模式，支持：
                    'prefer_low' - 低分表示高置信度（置信度 = 1 - score）
                    'prefer_high' - 高分表示高置信度（置信度 = score）
                    其他模式 - 直接返回基础概率
            base_rate (float): 基础概率率，用于计算最终概率的基准值
        
        Returns:
            float: 计算得到的概率值，范围在[0, 1]之间
        """
        if score is None:
            return 0.0
        assert 0.0 <= score <= 1.0, "score should be in [0, 1]"
        
        # 计算置信度(可以定义神经网络实现更复杂的映射)
        if mode == 'prefer_low':
            confidence = 1.0 - score
            # confidence = score # inver
        elif mode == 'prefer_high':
            confidence = score
            # confidence = 1.0 - score # inver
        else:
            return min(1.0, base_rate)
        
        # 统一处理逻辑：置信度高于阈值才计算概率
        if confidence >= threshold:
            gap = (confidence - threshold) / max(1 - threshold, 1e-9) # 正则化?重新收缩到[0,1]
            return min(1.0, base_rate * gap)
        else:
            return 0.0
        
    if not scores:
        return []
    positions = []
    for idx, score in enumerate(scores):
        probability = _score_probability(score, threshold, mode, base_rate)
        if split == 'train' and random.random() < probability:
            positions.append(idx)
        elif split != 'train' and probability > 0.95*base_rate: # 消除概率性(整体置信度,其余参数和train时一样,都是统一改这个)
            # print("Eval/Testing select pos score:", score, "prefer mode:", mode)
            positions.append(idx)
    return positions


def expected_probability(alpha: float, beta: float) -> float:
    """
    计算在给定 alpha 和 beta 下，样本被选中的概率期望值。

    参数:
        alpha (float): 指数参数，必须 > 0。
        beta  (float): 阈值参数，必须在 [0, 1] 区间内。

    返回:
        float: 期望概率 E[P(s)]。

    数学公式:
        s = (Φ(X1) + Φ(X2)) / 2，其中 X1, X2 独立标准正态。
        选择概率 P(s) = 0 当 s <= beta，否则 P(s) = s^alpha。
        期望值根据 beta 的位置分段计算。
    """
    # 参数验证
    if not (0 <= beta <= 1):
        raise ValueError("beta 必须在 [0, 1] 范围内")
    if alpha <= 0:
        raise ValueError("alpha 必须为正数")
    # return beta * 4 * (1 - 2**(-alpha-1)) / ((alpha + 1) * (alpha + 2)) # P(s)= beta * (s ** alpha)

    # 边界情况：beta == 1 时，区间为空，期望为 0
    if beta == 1.0:
        return 0.0

    # 分段计算
    if beta <= 0.5:
        # 公式: (4 - 2^(1-alpha)) / ((alpha+1)*(alpha+2)) - 4 * beta^(alpha+2) / (alpha+2)
        term1 = (4 - math.pow(2, 1 - alpha)) / ((alpha + 1) * (alpha + 2))
        term2 = 4 * math.pow(beta, alpha + 2) / (alpha + 2)
        return term1 - term2
    else:
        # 公式: 4 / ((alpha+1)*(alpha+2)) - 4*beta^(alpha+1)/(alpha+1) + 4*beta^(alpha+2)/(alpha+2)
        term1 = 4 / ((alpha + 1) * (alpha + 2))
        term2 = 4 * math.pow(beta, alpha + 1) / (alpha + 1)
        term3 = 4 * math.pow(beta, alpha + 2) / (alpha + 2)
        return term1 - term2 + term3

def select_positions_by_score(scores, threshold, mode, base_rate, split='train'):
    """基于正则化得分按概率选择序列位置。score^alpha * beta，先定alpha再定beta

    参数:
        scores: 正则化后的观看时长得分列表，元素范围为 ``[0, 1]`` 或 ``None``。
        alpha: [1, 5]，指数，负责改变概率分布的形状，让低置信度节点的概率增长更陡峭或平缓。线性为1，温和增强为2，强烈增强为3及以上。2,3,5
        mode: 仅支持 ``'prefer_low'`` 或 ``'prefer_high'``，决定更偏向阈值哪一侧的元素。
        beta: [0.5, 1]，缩放因子，负责整体缩放概率值，用于控制总体触发概率强度。 0.5,0.7,1
    """
    assert mode in ['prefer_low', 'prefer_high'], "mode should be 'prefer_low' or 'prefer_high'"
    alpha,beta=threshold,base_rate
    if not scores:
        return []
    scores = np.array(scores) # TODO 对score归一化??
    if mode == 'prefer_low': # 正常逻辑
    # if mode == 'prefer_high':
        scores = 1.0 - scores
    # probabilities = beta * (scores ** alpha)
    probabilities = np.zeros_like(scores)
    probabilities[scores > beta] = scores[scores > beta] ** alpha
    # TODO beta改成截取
    randoms = np.random.rand(len(scores))
    # 验证/测试阶段：确定性筛选，消除随机性，和第一段完全一致
    if split == 'train':
        positions = np.arange(len(scores))[randoms < probabilities]
    else:
        positions = np.arange(len(scores))[probabilities > 0.95 * beta]
    return positions.tolist()


class CombinatorialEnumerate(object):
    """Given M type of augmentations, and a original sequence, successively call \
    the augmentation 2*C(M, 2) times can generate total C(M, 2) augmentaion pairs. 
    In another word, the augmentation method pattern will repeat after every 2*C(M, 2) calls.
    
    For example, M = 3, the argumentation methods to be called are in following order: 
    a1, a2, a1, a3, a2, a3. Which formed three pair-wise augmentations:
    (a1, a2), (a1, a3), (a2, a3) for multi-view contrastive learning.
    """
    def __init__(self, tao=0.2, gamma=0.7, beta=0.2, \
                item_similarity_model=None, insert_rate=0.3, \
                max_insert_num_per_pos=3, substitute_rate=0.3, n_views=5,
                item_adjustment_model=None, item_time_stats=None,
                user_time_stats=None, global_item_time_stats=None, global_user_time_stats=None,
                item_mean_bias_stats=None, user_mean_bias_stats=None,
                global_item_mean_bias_stats=None, global_user_mean_bias_stats=None,
                insert_score_threshold=0.5,
                substitute_score_threshold=0.5,
                mask_score_threshold=0.5):
        self.data_augmentation_methods = [
            Crop(tao=tao),
              Mask(gamma=gamma, threshold=mask_score_threshold, item_time_stats=item_time_stats,
                  user_time_stats=user_time_stats,
                  global_item_time_stats=global_item_time_stats,
                  global_user_time_stats=global_user_time_stats,
                  item_mean_bias_stats=item_mean_bias_stats,
                  user_mean_bias_stats=user_mean_bias_stats,
                  global_item_mean_bias_stats=global_item_mean_bias_stats,
                  global_user_mean_bias_stats=global_user_mean_bias_stats),
            Reorder(beta=gamma),
            Insert(
                item_similarity_model,
                insert_rate=insert_rate,
                max_insert_num_per_pos=max_insert_num_per_pos,
                score_threshold=insert_score_threshold,
                item_adjustment_model=item_adjustment_model,
                item_time_stats=item_time_stats,
                user_time_stats=user_time_stats,
                global_item_time_stats=global_item_time_stats,
                global_user_time_stats=global_user_time_stats,
                item_mean_bias_stats=item_mean_bias_stats,
                user_mean_bias_stats=user_mean_bias_stats,
                global_item_mean_bias_stats=global_item_mean_bias_stats,
                global_user_mean_bias_stats=global_user_mean_bias_stats,
            ),
            Substitute(
                item_similarity_model,
                substitute_rate=substitute_rate,
                threshold=substitute_score_threshold,
                item_adjustment_model=item_adjustment_model,
                item_time_stats=item_time_stats,
                user_time_stats=user_time_stats,
                global_item_time_stats=global_item_time_stats,
                global_user_time_stats=global_user_time_stats,
                item_mean_bias_stats=item_mean_bias_stats,
                user_mean_bias_stats=user_mean_bias_stats,
                global_item_mean_bias_stats=global_item_mean_bias_stats,
                global_user_mean_bias_stats=global_user_mean_bias_stats,
            ),
        ]
        self.n_views = n_views
        # length of the list == C(M, 2)
        self.augmentation_idx_list = self.__get_augmentation_idx_order()
        self.total_augmentation_samples = len(self.augmentation_idx_list)
        self.cur_augmentation_idx_of_idx = 0     

    def __get_augmentation_idx_order(self):
        augmentation_idx_list = []
        for (view_1, view_2) in itertools.combinations([i for i in range(self.n_views)], 2):
            augmentation_idx_list.append(view_1)
            augmentation_idx_list.append(view_2)
        return augmentation_idx_list

    def __call__(self, sequence, watch_times=None, user_id=None):
        augmentation_idx = self.augmentation_idx_list[self.cur_augmentation_idx_of_idx]
        augment_method = self.data_augmentation_methods[augmentation_idx]
        # keep the index of index in range(0, C(M,2))
        self.cur_augmentation_idx_of_idx += 1
        self.cur_augmentation_idx_of_idx = self.cur_augmentation_idx_of_idx % self.total_augmentation_samples
        # print(augment_method.__class__.__name__)
        return augment_method(sequence, watch_times, user_id=user_id)

class Random(object):
    """Randomly pick one data augmentation type every time call"""
    def __init__(self, tao=0.2, gamma=0.7, beta=0.2, \
                item_similarity_model=None, insert_rate=0.3, \
                max_insert_num_per_pos=3, substitute_rate=0.3,\
                mask_score_threshold=0.5,
                substitute_score_threshold=0.5,
                insert_score_threshold=0.5,
                augment_threshold=-1,
                augment_type_for_short='SIM',
                item_adjustment_model=None,
                item_time_stats=None,
                user_time_stats=None,
                global_item_time_stats=None,
                global_user_time_stats=None,
                item_mean_bias_stats=None,
                user_mean_bias_stats=None,
                global_item_mean_bias_stats=None,
                global_user_mean_bias_stats=None):
        self.augment_threshold = augment_threshold
        self.augment_type_for_short = augment_type_for_short
        self.item_adjustment_model = item_adjustment_model
        self.item_time_stats = item_time_stats
        self.user_time_stats = user_time_stats or {}
        self.global_item_time_stats = global_item_time_stats or {'mean': 0.0, 'std': 1.0}
        self.global_user_time_stats = global_user_time_stats or {'mean': 0.0, 'std': 1.0}
        self.item_mean_bias_stats = item_mean_bias_stats
        self.user_mean_bias_stats = user_mean_bias_stats
        self.global_item_mean_bias_stats = global_item_mean_bias_stats
        self.global_user_mean_bias_stats = global_user_mean_bias_stats
        if self.augment_threshold == -1:
            self.data_augmentation_methods = [
                Crop(tao=tao),
                 Mask(gamma=gamma, threshold=mask_score_threshold, item_time_stats=self.item_time_stats,
                     user_time_stats=self.user_time_stats,
                     global_item_time_stats=self.global_item_time_stats,
                     global_user_time_stats=self.global_user_time_stats,
                     item_mean_bias_stats=self.item_mean_bias_stats,
                     user_mean_bias_stats=self.user_mean_bias_stats,
                     global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                     global_user_mean_bias_stats=self.global_user_mean_bias_stats),
                Reorder(beta=beta),
                Insert(
                    item_similarity_model,
                    insert_rate=insert_rate,
                    max_insert_num_per_pos=max_insert_num_per_pos,
                    score_threshold=insert_score_threshold,
                    item_adjustment_model=self.item_adjustment_model,
                    item_time_stats=self.item_time_stats,
                    user_time_stats=self.user_time_stats,
                    global_item_time_stats=self.global_item_time_stats,
                    global_user_time_stats=self.global_user_time_stats,
                    item_mean_bias_stats=self.item_mean_bias_stats,
                    user_mean_bias_stats=self.user_mean_bias_stats,
                    global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                    global_user_mean_bias_stats=self.global_user_mean_bias_stats,
                ),
                Substitute(
                    item_similarity_model,
                    substitute_rate=substitute_rate,
                    threshold=substitute_score_threshold,
                    item_adjustment_model=self.item_adjustment_model,
                    item_time_stats=self.item_time_stats,
                    user_time_stats=self.user_time_stats,
                    global_item_time_stats=self.global_item_time_stats,
                    global_user_time_stats=self.global_user_time_stats,
                    item_mean_bias_stats=self.item_mean_bias_stats,
                    user_mean_bias_stats=self.user_mean_bias_stats,
                    global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                    global_user_mean_bias_stats=self.global_user_mean_bias_stats,
                ),
            ]
            print("Total augmentation numbers: ", len(self.data_augmentation_methods))
        elif self.augment_threshold > 0:
            print("short sequence augment type:", self.augment_type_for_short)

            def new_insert():
                return Insert(
                    item_similarity_model,
                    insert_rate=insert_rate,
                    max_insert_num_per_pos=max_insert_num_per_pos,
                    augment_threshold=self.augment_threshold,
                    score_threshold=insert_score_threshold,
                    item_adjustment_model=self.item_adjustment_model,
                    item_time_stats=self.item_time_stats,
                    user_time_stats=self.user_time_stats,
                    global_item_time_stats=self.global_item_time_stats,
                    global_user_time_stats=self.global_user_time_stats,
                    item_mean_bias_stats=self.item_mean_bias_stats,
                    user_mean_bias_stats=self.user_mean_bias_stats,
                    global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                    global_user_mean_bias_stats=self.global_user_mean_bias_stats,
                )

            def new_substitute():
                return Substitute(
                    item_similarity_model,
                    substitute_rate=substitute_rate,
                    threshold=substitute_score_threshold,
                    item_adjustment_model=self.item_adjustment_model,
                    item_time_stats=self.item_time_stats,
                    user_time_stats=self.user_time_stats,
                    global_item_time_stats=self.global_item_time_stats,
                    global_user_time_stats=self.global_user_time_stats,
                    item_mean_bias_stats=self.item_mean_bias_stats,
                    user_mean_bias_stats=self.user_mean_bias_stats,
                    global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                    global_user_mean_bias_stats=self.global_user_mean_bias_stats,
                )

            def new_mask():
                return Mask(gamma=gamma, threshold=mask_score_threshold, item_time_stats=self.item_time_stats,
                            user_time_stats=self.user_time_stats,
                            global_item_time_stats=self.global_item_time_stats,
                            global_user_time_stats=self.global_user_time_stats,
                            item_mean_bias_stats=self.item_mean_bias_stats,
                            user_mean_bias_stats=self.user_mean_bias_stats,
                            global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                            global_user_mean_bias_stats=self.global_user_mean_bias_stats)

            def new_reorder():
                return Reorder(beta=gamma)

            def new_crop():
                return Crop(tao=tao)

            self.short_seq_data_aug_methods = []
            if 'I' in self.augment_type_for_short:
                self.short_seq_data_aug_methods.append(new_insert())
            if 'S' in self.augment_type_for_short:
                self.short_seq_data_aug_methods.append(new_substitute())
            # if 'M' in self.augment_type_for_short:
            #     self.short_seq_data_aug_methods.append(new_mask())
            if 'R' in self.augment_type_for_short:
                self.short_seq_data_aug_methods.append(new_reorder())
            if 'C' in self.augment_type_for_short:
                self.short_seq_data_aug_methods.append(new_crop())

            if 'M' in self.augment_type_for_short:
                self.long_seq_data_aug_methods = self.short_seq_data_aug_methods + [new_mask()]
            else:
                self.long_seq_data_aug_methods = self.short_seq_data_aug_methods
            # self.long_seq_data_aug_methods = self.short_seq_data_aug_methods
    def __call__(self, sequence, watch_times=None, user_id=None, wo_time_adaptive=False):
        if self.augment_threshold == -1:
            #randint generate int x in range: a <= x <= b
            augment_method_idx = random.randint(0, len(self.data_augmentation_methods)-1)
            augment_method = self.data_augmentation_methods[augment_method_idx]
            # print(augment_method.__class__.__name__) # debug usage
            return augment_method(sequence, watch_times, user_id=user_id, wo_time_adaptive=wo_time_adaptive)
        elif self.augment_threshold > 0:
            seq_len = len(sequence)
            if seq_len > self.augment_threshold:
                #randint generate int x in range: a <= x <= b
                augment_method_idx = random.randint(0, len(self.long_seq_data_aug_methods)-1)
                augment_method = self.long_seq_data_aug_methods[augment_method_idx]
                # print(augment_method.__class__.__name__) # debug usage
                return augment_method(sequence, watch_times, user_id=user_id, wo_time_adaptive=wo_time_adaptive)
            elif seq_len <= self.augment_threshold:
                #randint generate int x in range: a <= x <= b
                augment_method_idx = random.randint(0, len(self.short_seq_data_aug_methods)-1)
                augment_method = self.short_seq_data_aug_methods[augment_method_idx]
                # print(augment_method.__class__.__name__) # debug usage
                return augment_method(sequence, watch_times, user_id=user_id, wo_time_adaptive=wo_time_adaptive)                

def _ensmeble_sim_models(top_k_one, top_k_two):
    # only support top k = 1 case so far
#     print("offline: ",top_k_one, "online: ", top_k_two)
    if top_k_one[0][1] >= top_k_two[0][1]:
        return [top_k_one[0][0]]
    else:
        return [top_k_two[0][0]]
    
class Insert(object):
    """Insert similar items every time call"""
    def __init__(self, item_similarity_model, insert_rate=0.4, max_insert_num_per_pos=1,
                 augment_threshold=14, score_threshold=0.2, item_adjustment_model=None,
                 item_time_stats=None, user_time_stats=None,
                 global_item_time_stats=None, global_user_time_stats=None,
                 item_mean_bias_stats=None, user_mean_bias_stats=None,
                 global_item_mean_bias_stats=None, global_user_mean_bias_stats=None):
        self.augment_threshold = augment_threshold
        self.score_threshold = score_threshold
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.insert_rate = insert_rate
        self.max_insert_num_per_pos = max_insert_num_per_pos
        self.item_adjustment_model = item_adjustment_model
        self.item_time_stats = item_time_stats
        self.user_time_stats = user_time_stats or {}
        self.global_item_time_stats = global_item_time_stats or {'mean': 0.0, 'std': 1.0}
        self.global_user_time_stats = global_user_time_stats or {'mean': 0.0, 'std': 1.0}
        self.item_mean_bias_stats = item_mean_bias_stats
        self.user_mean_bias_stats = user_mean_bias_stats
        self.global_item_mean_bias_stats = global_item_mean_bias_stats
        self.global_user_mean_bias_stats = global_user_mean_bias_stats
        self.last_noise_labels = None

    def __call__(self, sequence, watch_times=None, user_id=None, wo_time_adaptive=False):
        assert len(sequence) == len(watch_times) if watch_times is not None else True, "Length of sequence and watch_times should be equal."
        copied_sequence = copy.deepcopy(sequence)
        copied_watch_times = copy.deepcopy(watch_times)
        scores = None
        if copied_watch_times is not None and not wo_time_adaptive:
            scores = normalize_watch_times(
                copied_watch_times,
                sequence=copied_sequence,
                item_time_stats=self.item_time_stats,
                user_time_stats=self.user_time_stats,
                user_id=user_id,
                global_item_time_stats=self.global_item_time_stats,
                global_user_time_stats=self.global_user_time_stats,
                item_mean_bias_stats=self.item_mean_bias_stats,
                user_mean_bias_stats=self.user_mean_bias_stats,
                global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.global_user_mean_bias_stats,
            )
            scores = [entry[2] if entry is not None else None for entry in scores]
        insert_idx = []
        if scores:
            insert_idx = select_positions_by_score(
                scores,
                threshold=self.score_threshold,
                mode='prefer_high',
                base_rate=self.insert_rate,
            )
        if not insert_idx:
            if wo_time_adaptive is False:
                return copied_sequence, copied_watch_times
            # 随机选择一些位置进行插入？优化一下
            # insert_nums = int(len(copied_sequence) * (1-self.insert_rate**(self.score_threshold+1))/(self.score_threshold+1))
            insert_nums = int(len(copied_sequence) * expected_probability(alpha=self.score_threshold, beta=self.insert_rate))
            insert_nums = min(insert_nums, len(copied_sequence))
            if insert_nums <= 0:
                insert_idx = []
            else:
                insert_idx = random.sample(range(len(copied_sequence)), k=insert_nums)
        # if self.item_adjustment_model is not None and wo_time_adaptive is False: # base_ssl
        if self.item_adjustment_model is not None:
            insert_idx_set = set(insert_idx)
            # base_times = _ensure_watch_times_length(watch_times, len(copied_sequence))
            new_sequence = []
            new_times = []
            noise_positions = []
            noise_labels = []
            for idx, item in enumerate(copied_sequence):
                time_value = watch_times[idx] if watch_times else None
                if idx in insert_idx_set:
                    # prepend and append duplicates that the adjustment model will rewrite
                    before_pos = len(new_sequence)
                    new_sequence.append(item)
                    new_times.append(time_value)
                    noise_labels.append('insert')
                    noise_positions.append(before_pos)

                    main_pos = len(new_sequence)
                    new_sequence.append(item)
                    new_times.append(time_value)
                    noise_labels.append('norm')

                    after_pos = len(new_sequence)
                    new_sequence.append(item)
                    new_times.append(time_value)
                    noise_labels.append('insert')
                    noise_positions.append(after_pos)
                else:
                    new_sequence.append(item)
                    new_times.append(time_value)
                    noise_labels.append('norm')

            adjusted_sequence = self.item_adjustment_model._apply_item_adjustment_model(
                user_id,
                new_sequence,   
                new_times,
                noise_positions,
            )
            self.last_noise_labels = noise_labels
            return adjusted_sequence, new_times

        insert_count = max(len(insert_idx), 1)
        insert_idx_set = set(insert_idx)
        inserted_sequence = []
        inserted_time = []
        for index, item in enumerate(copied_sequence):
            # 前后都插入
            if index in insert_idx_set:
                max_per_pos = max(1, int(self.max_insert_num_per_pos / insert_count))
                top_k = random.randint(1, max_per_pos)
                if self.ensemble:
                    top_k_one = self.item_sim_model_1.most_similar(item, top_k=top_k, with_score=True)
                    top_k_two = self.item_sim_model_2.most_similar(item, top_k=top_k, with_score=True)
                    # inserted_sequence += _ensmeble_sim_models(top_k_one, top_k_two)
                    inserted_item = _ensmeble_sim_models(top_k_one, top_k_two)
                else:
                    # inserted_sequence += self.item_similarity_model.most_similar(item, top_k=top_k)
                    inserted_item = self.item_similarity_model.most_similar(item, top_k=top_k)
                # 前后都插入
                inserted_sequence += inserted_item
                inserted_time += [watch_times[index] if watch_times else None] * len(inserted_item)
                inserted_sequence.append(item)
                inserted_time.append(watch_times[index] if watch_times else None)
                inserted_sequence += inserted_item # 注释就是插入前面
                inserted_time += [watch_times[index] if watch_times else None] * len(inserted_item)
            else:
                inserted_sequence.append(item)
                inserted_time.append(watch_times[index] if watch_times else None)

        return inserted_sequence, inserted_time

                    
class Substitute(object):
    """Substitute with similar items"""
    def __init__(self, item_similarity_model, substitute_rate=0.1, threshold=0.2,
                 item_adjustment_model=None, item_time_stats=None, user_time_stats=None,
                 global_item_time_stats=None, global_user_time_stats=None,
                 item_mean_bias_stats=None, user_mean_bias_stats=None,
                 global_item_mean_bias_stats=None, global_user_mean_bias_stats=None):
        if type(item_similarity_model) is list:
            self.item_sim_model_1 = item_similarity_model[0]
            self.item_sim_model_2 = item_similarity_model[1]
            self.ensemble = True
        else:
            self.item_similarity_model = item_similarity_model
            self.ensemble = False
        self.substitute_rate = substitute_rate
        self.threshold = threshold
        self.item_adjustment_model = item_adjustment_model
        self.item_time_stats = item_time_stats
        self.user_time_stats = user_time_stats or {}
        self.global_item_time_stats = global_item_time_stats or {'mean': 0.0, 'std': 1.0}
        self.global_user_time_stats = global_user_time_stats or {'mean': 0.0, 'std': 1.0}
        self.item_mean_bias_stats = item_mean_bias_stats
        self.user_mean_bias_stats = user_mean_bias_stats
        self.global_item_mean_bias_stats = global_item_mean_bias_stats
        self.global_user_mean_bias_stats = global_user_mean_bias_stats
        self.last_noise_labels = None

    def __call__(self, sequence, watch_times=None, user_id=None, wo_time_adaptive=False):
        assert len(sequence) == len(watch_times) if watch_times is not None else True, "Length of sequence and watch_times should be equal."
        copied_sequence = copy.deepcopy(sequence)
        copied_watch_times = copy.deepcopy(watch_times)
        scores = None
        if copied_watch_times is not None and not wo_time_adaptive:
            scores = normalize_watch_times(
                copied_watch_times,
                sequence=copied_sequence,
                item_time_stats=self.item_time_stats,
                user_time_stats=self.user_time_stats,
                user_id=user_id,
                global_item_time_stats=self.global_item_time_stats,
                global_user_time_stats=self.global_user_time_stats,
                item_mean_bias_stats=self.item_mean_bias_stats,
                user_mean_bias_stats=self.user_mean_bias_stats,
                global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.global_user_mean_bias_stats,
            )
            scores = [entry[2] if entry is not None else None for entry in scores]
        substitute_idx = []
        if scores:
            substitute_idx = select_positions_by_score(
                scores,
                threshold=self.threshold,
                mode='prefer_low',
                base_rate=self.substitute_rate,
            )
        if not substitute_idx:
            if wo_time_adaptive is False:
                return copied_sequence, copied_watch_times
            # substitute_nums = int(len(copied_sequence) * (1-self.substitute_rate**(self.threshold+1))/(self.threshold+1)) if copied_sequence else 0
            substitute_nums = int(len(copied_sequence) * expected_probability(alpha=self.threshold, beta=self.substitute_rate)) if copied_sequence else 0
            substitute_nums = min(substitute_nums, len(copied_sequence))
            if substitute_nums > 0:
                substitute_idx = random.sample(range(len(copied_sequence)), k=substitute_nums)
            else:
                substitute_idx = []
        substitute_idx = sorted(set(substitute_idx))
        # if self.item_adjustment_model is not None and wo_time_adaptive is False: # base_ssl
        if self.item_adjustment_model is not None:
            # base_times = _ensure_watch_times_length(watch_times, len(copied_sequence))
            noise_labels = ['norm'] * len(copied_sequence)
            for idx in substitute_idx:
                # mark targets that require refinement
                noise_labels[idx] = 'substitute'
            adjusted_sequence = self.item_adjustment_model._apply_item_adjustment_model(
                user_id,
                copied_sequence,
                copied_watch_times,
                substitute_idx,
            )
            self.last_noise_labels = noise_labels
            return adjusted_sequence, copied_watch_times
        for index in substitute_idx:
            if self.ensemble:
                top_k_one = self.item_sim_model_1.most_similar(copied_sequence[index], with_score=True)
                top_k_two = self.item_sim_model_2.most_similar(copied_sequence[index], with_score=True)
                substitute_items = _ensmeble_sim_models(top_k_one, top_k_two)
                copied_sequence[index] = substitute_items[0]
            else:
                copied_sequence[index] = self.item_similarity_model.most_similar(copied_sequence[index])[0]
        return copied_sequence, copied_watch_times

# class Crop(object):
#     """Randomly crop a subseq from the original sequence"""
#     def __init__(self, tao=0.2):
#         self.tao = tao

#     def __call__(self, sequence, watch_times=None, user_id=None):
#         # make a deep copy to avoid original sequence be modified
#         copied_sequence = copy.deepcopy(sequence)
#         sub_seq_length = int(self.tao*len(copied_sequence))
#         #randint generate int x in range: a <= x <= b
#         start_index = random.randint(0, len(copied_sequence)-sub_seq_length-1)
#         if sub_seq_length<1:
#             return [copied_sequence[start_index]]
#         else:
#             cropped_seq = copied_sequence[start_index:start_index+sub_seq_length]
#             return cropped_seq


class Crop(object):
    def __init__(self, tao=0.6, min_length=10):
        self.tao = tao
        self.min_length = min_length

    def __call__(self, sequence, watch_times=None, user_id=None, wo_time_adaptive=False):
        seq_len = len(sequence)
        sub_len = max(self.min_length, int(self.tao * seq_len))
        sub_len = min(sub_len, seq_len)  # 防止浮点误差
        
        max_start = seq_len - sub_len
        if max_start < 0:
            start_index = 0
        else:
            start_index = random.randint(0, max_start)
        
        cropped_seq = sequence[start_index:start_index + sub_len]
        
        # 修正点2：同步处理时间戳
        if watch_times is not None:
            cropped_times = watch_times[start_index:start_index + sub_len]
            return cropped_seq, cropped_times
        return cropped_seq, watch_times

class Mask(object):
    """Randomly mask k items given a sequence"""
    def __init__(self, gamma=0.7, threshold=0.2, item_time_stats=None, user_time_stats=None,
                 global_item_time_stats=None, global_user_time_stats=None,
                 item_mean_bias_stats=None, user_mean_bias_stats=None,
                 global_item_mean_bias_stats=None, global_user_mean_bias_stats=None):
        self.gamma = gamma
        self.threshold = threshold
        self.item_time_stats = item_time_stats
        self.user_time_stats = user_time_stats or {}
        self.global_item_time_stats = global_item_time_stats or {'mean': 0.0, 'std': 1.0}
        self.global_user_time_stats = global_user_time_stats or {'mean': 0.0, 'std': 1.0}
        self.item_mean_bias_stats = item_mean_bias_stats
        self.user_mean_bias_stats = user_mean_bias_stats
        self.global_item_mean_bias_stats = global_item_mean_bias_stats
        self.global_user_mean_bias_stats = global_user_mean_bias_stats

    def __call__(self, sequence, watch_times=None, user_id=None, wo_time_adaptive=False):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        copied_watch_times = copy.deepcopy(watch_times)
        if watch_times is not None and wo_time_adaptive is False:
            scores = normalize_watch_times(
                copied_watch_times,
                sequence=copied_sequence,
                item_time_stats=self.item_time_stats,
                user_time_stats=self.user_time_stats,
                user_id=user_id,
                global_item_time_stats=self.global_item_time_stats,
                global_user_time_stats=self.global_user_time_stats,
                item_mean_bias_stats=self.item_mean_bias_stats,
                user_mean_bias_stats=self.user_mean_bias_stats,
                global_item_mean_bias_stats=self.global_item_mean_bias_stats,
                global_user_mean_bias_stats=self.global_user_mean_bias_stats,
            )
            scores = [entry[2] if entry is not None else None for entry in scores]
            mask_positions = select_positions_by_score(
                scores,
                threshold=self.threshold,
                mode='prefer_low',
                base_rate=self.gamma,
            )
            # BUG 要怎么处理?没有mask positions是要返回原序列，还是随机mask?
            # 直接把mask剔除
            if mask_positions:
                copied_sequence = [item for idx, item in enumerate(copied_sequence) if idx not in mask_positions]
                copied_watch_times = [wt for idx, wt in enumerate(copied_watch_times) if idx not in mask_positions]
            return copied_sequence, copied_watch_times
        return self._random_mask(copied_sequence, copied_watch_times) # 消融版本

    def _random_mask(self, sequence, watch_times=None):
        # mask_nums = int(len(sequence) * (1 - self.gamma**(self.threshold+1))/(self.threshold+1)) # 假设均匀分布
        mask_nums = int(len(sequence) * expected_probability(alpha=self.threshold, beta=self.gamma))
        if mask_nums <= 0:
            return sequence, watch_times
        mask_idx = random.sample(range(len(sequence)), k=mask_nums)
        sequence = [item for idx, item in enumerate(sequence) if idx not in mask_idx]
        if watch_times is not None:
            watch_times = [wt for idx, wt in enumerate(watch_times) if idx not in mask_idx]
        return sequence, watch_times

class Reorder(object):
    """Randomly shuffle a continuous sub-sequence"""
    def __init__(self, beta=0.2):
        self.beta = beta

    def __call__(self, sequence, watch_times=None, user_id=None):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        sub_seq_length = int(self.beta*len(copied_sequence))
        start_index = random.randint(0, len(copied_sequence)-sub_seq_length-1)
        sub_seq = copied_sequence[start_index:start_index+sub_seq_length]
        random.shuffle(sub_seq)
        reordered_seq = copied_sequence[:start_index] + sub_seq + \
                        copied_sequence[start_index+sub_seq_length:]
        assert len(copied_sequence) == len(reordered_seq)
        return reordered_seq

if __name__ == '__main__':
    reorder = Reorder(beta=0.2)
    sequence=[14052, 10908,  2776, 16243,  2726,  2961, 11962,  4672,  2224,
    5727,  4985,  9310,  2181,  3428,  4156, 16536,   180, 12044, 13700]
    rs = reorder(sequence)
    crop = Crop(tao=0.2)
    rs = crop(sequence)
    # rt = RandomType()
    # rs = rt(sequence)
    n_views = 5
    enum_type = CombinatorialEnumerate(n_views=n_views)
    for i in range(40):
        if i == 20:
            print('-------')
        es = enum_type(sequence)