import random
import copy
import itertools
import numpy as np

import torch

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
    return list(zip(user_probs.tolist(), item_probs.tolist(), fused_probs.tolist()))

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


def _ensure_watch_times_length(watch_times, length):
    if not watch_times:
        return [None] * length
    times = list(watch_times)
    if len(times) >= length:
        return times[:length]
    times.extend([None] * (length - len(times)))
    return times


def _rank_watch_times(watch_times):
    if not watch_times:
        return []
    valid = [wt for wt in watch_times if wt is not None]
    if not valid:
        return [idx + 1 for idx in range(len(watch_times))]
    unique_sorted = sorted(set(valid))
    value_to_rank = {value: rank + 1 for rank, value in enumerate(unique_sorted)}
    ranked = []
    for idx, wt in enumerate(watch_times):
        if wt is None:
            ranked.append(idx + 1)
        else:
            ranked.append(value_to_rank[wt])
    return ranked


def _apply_item_adjustment_model(model, sequence, watch_times, noise_positions):
    if model is None or not noise_positions:
        return sequence
    max_seq_length = model.args.max_seq_length

    times = _ensure_watch_times_length(watch_times, len(sequence))

    if isinstance(noise_positions, set):
        noise_positions = sorted(noise_positions)
    else:
        noise_positions = list(noise_positions)
    if not noise_positions:
        return sequence

    seq_length = len(sequence)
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

    pad_len = max_seq_length - len(clipped_sequence)
    if pad_len > 0:
        clipped_sequence.extend([0] * pad_len)
        if clipped_times:
            clipped_times.extend([None] * pad_len)
        else:
            clipped_times = [None] * len(clipped_sequence)

    time_ids = _rank_watch_times(clipped_times)
    # time_ids = clipped_times

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device('cpu')

    input_tensor = torch.tensor(clipped_sequence, dtype=torch.long, device=device).unsqueeze(0)
    time_tensor = torch.tensor(time_ids, dtype=torch.long, device=device).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        encoded = model(input_tensor, time_tensor)
        logits = model.get_logits(encoded).squeeze(0)

    index_tensor = torch.tensor(effective_noise_positions, dtype=torch.long, device=device)
    selected_logits = logits.index_select(0, index_tensor)
    predictions = torch.argmax(selected_logits, dim=-1).tolist()

    for pos, new_item in zip(original_noise_positions, predictions):
        sequence[pos] = int(new_item)

    return sequence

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

            if self.augment_type_for_short == 'SI':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute()]
            elif self.augment_type_for_short == 'SIM':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), ]
            elif self.augment_type_for_short == 'SIR':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_reorder()]
            elif self.augment_type_for_short == 'SIC':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_crop()]
            elif self.augment_type_for_short == 'SIMR':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(),  new_reorder()]
            elif self.augment_type_for_short == 'SIMC':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_crop()]
            elif self.augment_type_for_short == 'SIRC':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_reorder(), new_crop()]
            else:
                print("all aug set for short sequences")
                self.short_seq_data_aug_methods = [
                    new_insert(),
                    new_substitute(),
                    new_crop(),
                    new_mask(),
                    new_reorder(),
                ]
            if 'M' in self.augment_type_for_short:
                self.long_seq_data_aug_methods = self.short_seq_data_aug_methods + [new_mask()]
            # self.long_seq_data_aug_methods = self.short_seq_data_aug_methods
    def __call__(self, sequence, watch_times=None, user_id=None):
        if self.augment_threshold == -1:
            #randint generate int x in range: a <= x <= b
            augment_method_idx = random.randint(0, len(self.data_augmentation_methods)-1)
            augment_method = self.data_augmentation_methods[augment_method_idx]
            # print(augment_method.__class__.__name__) # debug usage
            return augment_method(sequence, watch_times, user_id=user_id)
        elif self.augment_threshold > 0:
            seq_len = len(sequence)
            if seq_len > self.augment_threshold:
                #randint generate int x in range: a <= x <= b
                augment_method_idx = random.randint(0, len(self.long_seq_data_aug_methods)-1)
                augment_method = self.long_seq_data_aug_methods[augment_method_idx]
                # print(augment_method.__class__.__name__) # debug usage
                return augment_method(sequence, watch_times, user_id=user_id)
            elif seq_len <= self.augment_threshold:
                #randint generate int x in range: a <= x <= b
                augment_method_idx = random.randint(0, len(self.short_seq_data_aug_methods)-1)
                augment_method = self.short_seq_data_aug_methods[augment_method_idx]
                # print(augment_method.__class__.__name__) # debug usage
                return augment_method(sequence, watch_times, user_id=user_id)                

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
 
    def __call__(self, sequence, watch_times=None, user_id=None):
        assert len(sequence) == len(watch_times) if watch_times is not None else True, "Length of sequence and watch_times should be equal."
        copied_sequence = copy.deepcopy(sequence)
        copied_watch_times = copy.deepcopy(watch_times)
        scores = None
        if copied_watch_times is not None:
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
        # BUG 如果没有选中任何位置，则随机选择一些位置进行插入？优化一下
        if not insert_idx:
            return copied_sequence, copied_watch_times
            insert_nums = max(int(self.insert_rate * len(copied_sequence)), 1)
            insert_nums = min(insert_nums, len(copied_sequence))
            insert_idx = random.sample(range(len(copied_sequence)), k=insert_nums)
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

            adjusted_sequence = _apply_item_adjustment_model(
                self.item_adjustment_model,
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

    def __call__(self, sequence, watch_times=None, user_id=None):
        assert len(sequence) == len(watch_times) if watch_times is not None else True, "Length of sequence and watch_times should be equal."
        copied_sequence = copy.deepcopy(sequence)
        copied_watch_times = copy.deepcopy(watch_times)
        scores = None
        if copied_watch_times is not None:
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
        if not substitute_idx: # TODO 随机替代?
            return copied_sequence, copied_watch_times
            # substitute_nums = max(int(self.substitute_rate * len(copied_sequence)), 1) if copied_sequence else 0
            # substitute_nums = min(substitute_nums, len(copied_sequence))
            # if substitute_nums > 0:
            #     substitute_idx = random.sample(range(len(copied_sequence)), k=substitute_nums)
            # else:
            #     substitute_idx = []
        substitute_idx = sorted(set(substitute_idx))
        if self.item_adjustment_model is not None:
            # base_times = _ensure_watch_times_length(watch_times, len(copied_sequence))
            noise_labels = ['norm'] * len(copied_sequence)
            for idx in substitute_idx:
                # mark targets that require refinement
                noise_labels[idx] = 'substitute'
            adjusted_sequence = _apply_item_adjustment_model(
                self.item_adjustment_model,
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

class Crop(object):
    """Randomly crop a subseq from the original sequence"""
    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence, watch_times=None, user_id=None):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        sub_seq_length = int(self.tao*len(copied_sequence))
        #randint generate int x in range: a <= x <= b
        start_index = random.randint(0, len(copied_sequence)-sub_seq_length-1)
        if sub_seq_length<1:
            return [copied_sequence[start_index]]
        else:
            cropped_seq = copied_sequence[start_index:start_index+sub_seq_length]
            return cropped_seq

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

    def __call__(self, sequence, watch_times=None, user_id=None):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        copied_watch_times = copy.deepcopy(watch_times)
        if watch_times is not None:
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
            # if mask_positions:
            #     for idx in mask_positions:
            #         copied_sequence[idx] = 0
            #         new_watch_times[idx] = None
            return copied_sequence, copied_watch_times
        return self._random_mask(copied_sequence) # 退化版本

    def _random_mask(self, sequence):
        mask_nums = int(self.gamma * len(sequence))
        if mask_nums <= 0:
            return sequence
        mask_idx = random.sample(range(len(sequence)), k=mask_nums)
        for idx in mask_idx:
            sequence[idx] = 0
        return sequence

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