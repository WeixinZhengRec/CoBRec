import random
import copy
import itertools
import numpy as np

import torch


# def normalize_watch_times(watch_times):
#     """Normalize watch-time values into [0, 1]."""
#     valid = [wt for wt in watch_times if wt is not None]
#     if not valid:
#         return []
#     # log valid data
#     # valid = [np.log1p(wt) for wt in valid]
#     min_wt = min(valid)
#     max_wt = max(valid)
#     if max_wt == min_wt:
#         return [1.0 if wt is not None else None for wt in watch_times]
#     span = max_wt - min_wt
#     normalized = []
#     for wt in watch_times:
#         if wt is None:
#             normalized.append(None)
#         else:
#             normalized.append((wt - min_wt) / span)
#     return normalized

# def log_sigmoid_mapping(watch_times, scale_factor=1.0):
def normalize_watch_times(watch_times, scale_factor=2.0):
    """
    无需训练的概率映射方法
    通过对数变换压缩长尾，再通过Sigmoid映射到(0,1)
    
    参数:
    - watch_times: 观看时长数据 list
    - scale_factor: 控制Sigmoid函数的陡峭程度，默认1.0
    
    返回:
    - probabilities: 概率值 list
    """
    data = [wt for wt in watch_times if wt is not None]
    if not data: return []
    # 将输入list转换为numpy数组进行处理
    np_data = np.array(data)
    
    # 1. 对数变换压缩长尾
    log_data = np.log1p(np_data)  # log(1+x) 避免对0取对数
    
    # 2. 计算数据的统计量用于标准化
    log_mean = np.mean(log_data)
    log_std = np.std(log_data)
    
    # 3. 标准化到接近正态分布
    standardized = (log_data - log_mean) / log_std
    # BUG 这里适配后面的score_probability函数，不采用Sigmoid概率化
    # return standardized.tolist()
    
    # 4. 通过Sigmoid函数映射到(0,1)
    probabilities = 1 / (1 + np.exp(-scale_factor * standardized))
    
    # 将numpy数组转换回list
    return probabilities.tolist()

def select_positions_by_score(scores, threshold, mode, base_rate, split='train'):
    """基于正则化得分按概率选择序列位置。

    参数:
        scores: 正则化后的观看时长得分列表，元素范围为 ``[0, 1]`` 或 ``None``。
        threshold: 用于划分高低得分的阈值；``mode='prefer_low'`` 时阈值越大越容易触发，
            ``mode='prefer_high'`` 时阈值越大越不容易触发。
        mode: 仅支持 ``'prefer_low'`` 或 ``'prefer_high'``，决定更偏向阈值哪一侧的元素。
        base_rate: 取值 0-1 的缩放系数，用于控制总体触发概率强度而无需调整阈值。
    """
    def _score_probability(score, threshold, mode, base_rate):
        if score is None:
            return 0.0
        if mode == 'prefer_low':
            if threshold <= 0:
                return min(1.0, base_rate)
            if score >= threshold:
                return 0.0
            gap = (threshold - score) / max(threshold, 1e-9)
        elif mode == 'prefer_high':
            if threshold >= 1:
                return min(1.0, base_rate)
            if score <= threshold:
                return 0.0
            gap = (score - threshold) / max(1 - threshold, 1e-9)
        else:
            return min(1.0, base_rate)
        return min(1.0, base_rate * gap)
    if not scores:
        return []
    positions = []
    for idx, score in enumerate(scores):
        probability = _score_probability(score, threshold, mode, base_rate)
        if probability <= 0:
            continue
        if random.random() < probability and split == 'train':
            positions.append(idx)
        elif split != 'train' and probability > 0:
            # print("Eval/Testing select pos score:", score, "prefer mode:", mode)
            positions.append(idx)
    return positions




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
                item_adjustment_model=None):
        self.data_augmentation_methods = [
            Crop(tao=tao),
            Mask(gamma=gamma),
            Reorder(beta=gamma),
            Insert(
                item_similarity_model,
                insert_rate=insert_rate,
                max_insert_num_per_pos=max_insert_num_per_pos,
                item_adjustment_model=item_adjustment_model,
            ),
            Substitute(
                item_similarity_model,
                substitute_rate=substitute_rate,
                item_adjustment_model=item_adjustment_model,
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

    def __call__(self, sequence, watch_times=None):
        augmentation_idx = self.augmentation_idx_list[self.cur_augmentation_idx_of_idx]
        augment_method = self.data_augmentation_methods[augmentation_idx]
        # keep the index of index in range(0, C(M,2))
        self.cur_augmentation_idx_of_idx += 1
        self.cur_augmentation_idx_of_idx = self.cur_augmentation_idx_of_idx % self.total_augmentation_samples
        # print(augment_method.__class__.__name__)
        return augment_method(sequence, watch_times)

class Random(object):
    """Randomly pick one data augmentation type every time call"""
    def __init__(self, tao=0.2, gamma=0.7, beta=0.2, \
                item_similarity_model=None, insert_rate=0.3, \
                max_insert_num_per_pos=3, substitute_rate=0.3,\
                augment_threshold=-1,
                augment_type_for_short='SIM',
                item_adjustment_model=None):
        self.augment_threshold = augment_threshold
        self.augment_type_for_short = augment_type_for_short
        self.item_adjustment_model = item_adjustment_model
        if self.augment_threshold == -1:
            self.data_augmentation_methods = [
                Crop(tao=tao),
                Mask(gamma=gamma),
                Reorder(beta=beta),
                Insert(
                    item_similarity_model,
                    insert_rate=insert_rate,
                    max_insert_num_per_pos=max_insert_num_per_pos,
                    item_adjustment_model=self.item_adjustment_model,
                ),
                Substitute(
                    item_similarity_model,
                    substitute_rate=substitute_rate,
                    item_adjustment_model=self.item_adjustment_model,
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
                    item_adjustment_model=self.item_adjustment_model,
                )

            def new_substitute():
                return Substitute(
                    item_similarity_model,
                    substitute_rate=substitute_rate,
                    item_adjustment_model=self.item_adjustment_model,
                )

            def new_mask():
                return Mask(gamma=gamma)

            def new_reorder():
                return Reorder(beta=gamma)

            def new_crop():
                return Crop(tao=tao)

            if self.augment_type_for_short == 'SI':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute()]
            elif self.augment_type_for_short == 'SIM':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_mask()]
            elif self.augment_type_for_short == 'SIR':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_reorder()]
            elif self.augment_type_for_short == 'SIC':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_crop()]
            elif self.augment_type_for_short == 'SIMR':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_mask(), new_reorder()]
            elif self.augment_type_for_short == 'SIMC':
                self.short_seq_data_aug_methods = [new_insert(), new_substitute(), new_mask(), new_crop()]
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

            self.long_seq_data_aug_methods = [
                new_insert(),
                new_crop(),
                new_mask(),
                new_reorder(),
                new_substitute(),
            ]
            self.long_seq_data_aug_methods = self.short_seq_data_aug_methods
    def __call__(self, sequence, watch_times=None):
        if self.augment_threshold == -1:
            #randint generate int x in range: a <= x <= b
            augment_method_idx = random.randint(0, len(self.data_augmentation_methods)-1)
            augment_method = self.data_augmentation_methods[augment_method_idx]
            # print(augment_method.__class__.__name__) # debug usage
            return augment_method(sequence, watch_times)
        elif self.augment_threshold > 0:
            seq_len = len(sequence)
            if seq_len > self.augment_threshold:
                #randint generate int x in range: a <= x <= b
                augment_method_idx = random.randint(0, len(self.long_seq_data_aug_methods)-1)
                augment_method = self.long_seq_data_aug_methods[augment_method_idx]
                # print(augment_method.__class__.__name__) # debug usage
                return augment_method(sequence, watch_times)
            elif seq_len <= self.augment_threshold:
                #randint generate int x in range: a <= x <= b
                augment_method_idx = random.randint(0, len(self.short_seq_data_aug_methods)-1)
                augment_method = self.short_seq_data_aug_methods[augment_method_idx]
                # print(augment_method.__class__.__name__) # debug usage
                return augment_method(sequence, watch_times)                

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
                 augment_threshold=14, score_threshold=0.2, item_adjustment_model=None):
        score_threshold = 0.5 # train
        score_threshold = 0.2
        # score_threshold = 0.95 # eval/test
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
        self.last_noise_labels = None

    def __call__(self, sequence, watch_times=None):
        copied_sequence = copy.deepcopy(sequence)
        if not copied_sequence:
            return copied_sequence
        scores = None
        if watch_times is not None:
            scores = normalize_watch_times(watch_times)
        insert_idx = []
        if scores:
            insert_idx = select_positions_by_score(
                scores,
                threshold=self.score_threshold,
                mode='prefer_high',
                base_rate=self.insert_rate,
            )
        # BUG 如果没有选中任何位置，则随机选择一些位置进行插入？推理时不能这样！
        if not insert_idx:
            return copied_sequence
            insert_nums = max(int(self.insert_rate * len(copied_sequence)), 1)
            insert_nums = min(insert_nums, len(copied_sequence))
            insert_idx = random.sample(range(len(copied_sequence)), k=insert_nums)
        if self.item_adjustment_model is not None:
            insert_idx_set = set(insert_idx)
            base_times = _ensure_watch_times_length(watch_times, len(copied_sequence))
            new_sequence = []
            new_times = []
            noise_positions = []
            noise_labels = []
            for idx, item in enumerate(copied_sequence):
                time_value = base_times[idx] if base_times else None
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
            return adjusted_sequence

        insert_count = max(len(insert_idx), 1)
        insert_idx_set = set(insert_idx)
        inserted_sequence = []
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
                inserted_sequence.append(item)
                inserted_sequence += inserted_item # 注释就是插入前面
            else:
                inserted_sequence.append(item)

        return inserted_sequence

                    
class Substitute(object):
    """Substitute with similar items"""
    def __init__(self, item_similarity_model, substitute_rate=0.1, threshold=0.2,
                 item_adjustment_model=None):
        threshold = 0.5
        threshold = 0.8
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
        self.last_noise_labels = None

    def __call__(self, sequence, watch_times=None):
        copied_sequence = copy.deepcopy(sequence)
        scores = None
        if watch_times is not None and len(watch_times) == len(copied_sequence):
            scores = normalize_watch_times(watch_times)
        substitute_idx = []
        if scores:
            substitute_idx = select_positions_by_score(
                scores,
                threshold=self.threshold,
                mode='prefer_low',
                base_rate=self.substitute_rate,
            )
        if not substitute_idx:
            substitute_nums = max(int(self.substitute_rate * len(copied_sequence)), 1) if copied_sequence else 0
            substitute_nums = min(substitute_nums, len(copied_sequence))
            if substitute_nums > 0:
                substitute_idx = random.sample(range(len(copied_sequence)), k=substitute_nums)
            else:
                substitute_idx = []
        substitute_idx = sorted(set(substitute_idx))
        if self.item_adjustment_model is not None and substitute_idx:
            base_times = _ensure_watch_times_length(watch_times, len(copied_sequence))
            noise_labels = ['norm'] * len(copied_sequence)
            for idx in substitute_idx:
                # mark targets that require refinement
                noise_labels[idx] = 'substitute'
            adjusted_sequence = _apply_item_adjustment_model(
                self.item_adjustment_model,
                copied_sequence,
                base_times,
                substitute_idx,
            )
            self.last_noise_labels = noise_labels
            return adjusted_sequence
        for index in substitute_idx:
            if self.ensemble:
                top_k_one = self.item_sim_model_1.most_similar(copied_sequence[index], with_score=True)
                top_k_two = self.item_sim_model_2.most_similar(copied_sequence[index], with_score=True)
                substitute_items = _ensmeble_sim_models(top_k_one, top_k_two)
                copied_sequence[index] = substitute_items[0]
            else:
                copied_sequence[index] = self.item_similarity_model.most_similar(copied_sequence[index])[0]
        return copied_sequence

class Crop(object):
    """Randomly crop a subseq from the original sequence"""
    def __init__(self, tao=0.2):
        self.tao = tao

    def __call__(self, sequence, watch_times=None):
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
    def __init__(self, gamma=0.7, threshold=0.2):
        threshold = 0.5  # train
        threshold = 0.6
        # threshold = 0.01
        self.gamma = gamma
        self.threshold = threshold

    def __call__(self, sequence, watch_times=None):
        # make a deep copy to avoid original sequence be modified
        copied_sequence = copy.deepcopy(sequence)
        if watch_times is not None:
            scores = normalize_watch_times(watch_times)
            mask_positions = select_positions_by_score(
                scores,
                threshold=self.threshold,
                mode='prefer_low',
                base_rate=self.gamma,
            )
            # BUG 要怎么处理?没有mask positions是要返回原序列，还是随机mask?
            if mask_positions:
                for idx in mask_positions:
                    copied_sequence[idx] = 0
            return copied_sequence
        return self._random_mask(copied_sequence)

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

    def __call__(self, sequence, watch_times=None):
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