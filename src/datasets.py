import random
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from data_augmentation import Crop, Mask, Reorder, Substitute, Insert, Random, CombinatorialEnumerate
from utils import neg_sample, nCr, sequence_to_item_ids, sequence_to_watch_times
import copy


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


class RecWithContrastiveLearningDataset(Dataset):
    def __init__(self, args, user_seq, test_neg_items=None, data_type='train', 
                similarity_model_type='offline'):
        self.args = args
        self.user_seq_with_time = user_seq
        self.user_seq = [sequence_to_item_ids(seq) for seq in user_seq]
        self.user_watch_times = [sequence_to_watch_times(seq) for seq in user_seq]
        self.test_neg_items = test_neg_items
        self.data_type = data_type
        self.max_len = args.max_seq_length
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
            'mask': Mask(gamma=args.gamma),
            'reorder': Reorder(beta=args.beta),
            'substitute': Substitute(
                self.similarity_model,
                substitute_rate=args.substitute_rate,
                item_adjustment_model=item_adjustment_model,
            ),
            'insert': Insert(
                self.similarity_model,
                insert_rate=args.insert_rate,
                max_insert_num_per_pos=args.max_insert_num_per_pos,
                augment_threshold=self.args.augment_threshold,
                item_adjustment_model=item_adjustment_model,
            ),
            'random': Random(
                tao=args.tao,
                gamma=args.gamma,
                beta=args.beta,
                item_similarity_model=self.similarity_model,
                insert_rate=args.insert_rate,
                max_insert_num_per_pos=args.max_insert_num_per_pos,
                substitute_rate=args.substitute_rate,
                augment_threshold=self.args.augment_threshold,
                augment_type_for_short=self.args.augment_type_for_short,
                item_adjustment_model=item_adjustment_model,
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
            ),
        }
        if self.args.base_augment_type not in self.augmentations:
            raise ValueError(f"augmentation type: '{self.args.base_augment_type}' is invalided")
        print(f"Creating Contrastive Learning Dataset using '{self.args.base_augment_type}' data augmentation")
        self.base_transform = self.augmentations[self.args.base_augment_type]
        # number of augmentations for each sequences, current support two
        self.n_views = self.args.n_views

    def _one_pair_data_augmentation(self, input_ids, input_watch_times):
        '''
        provides two positive samples given one sequence
        '''
        augmented_seqs = []
        for i in range(2):
            watch_times = None if not input_watch_times else list(input_watch_times)
            augmented_input_ids = self.base_transform(input_ids, watch_times)
            pad_len = self.max_len - len(augmented_input_ids)
            augmented_input_ids = [0] * pad_len + augmented_input_ids

            augmented_input_ids = augmented_input_ids[-self.max_len:] # 截取多余的部分

            assert len(augmented_input_ids) == self.max_len

            cur_tensors = (
                torch.tensor(augmented_input_ids, dtype=torch.long)
            )
            augmented_seqs.append(cur_tensors)
        return augmented_seqs

    def _prepare_watch_times(self, input_watch_times, length):
        if input_watch_times and len(input_watch_times) == length:
            if any(wt is not None for wt in input_watch_times):
                prepared = [wt if wt is not None else (idx + 1) for idx, wt in enumerate(input_watch_times)]
            else:
                prepared = [idx + 1 for idx in range(length)]
        else:
            prepared = [idx + 1 for idx in range(length)]
        return prepared

    def _mark_watch_times(self, watch_times, indices, mode):
        if not watch_times or not indices:
            return watch_times
        valid = [wt for wt in watch_times if wt is not None]
        if not valid:
            valid = [idx + 1 for idx in range(len(watch_times))]
        if mode == 'high':
            sentinel = max(valid) + 1
        else:
            sentinel = min(valid) - 1
        for idx in indices:
            if 0 <= idx < len(watch_times):
                watch_times[idx] = sentinel
        return watch_times

    def _test_data_augmentation(self, input_ids, input_watch_times):
        augmented_ids = list(input_ids)
        watch_times = self._prepare_watch_times(input_watch_times, len(augmented_ids)) if augmented_ids else []

        # substitute_op = self.augmentations.get('substitute')
        # if substitute_op and augmented_ids:
        #     substituted_ids = substitute_op(augmented_ids, watch_times if watch_times else None)
        #     substituted_indices = [idx for idx, (before, after) in enumerate(zip(augmented_ids, substituted_ids)) if before != after]
        #     augmented_ids = substituted_ids
        #     watch_times = self._mark_watch_times(watch_times, substituted_indices, mode='high')

        # mask_op = self.augmentations.get('mask')
        # if mask_op and augmented_ids:
        #     masked_ids = mask_op(augmented_ids, watch_times if watch_times else None)
        #     watch_times = [wt for i, wt in enumerate(watch_times) if masked_ids[i] != 0]
        #     augmented_ids = [id for id in masked_ids if id != 0]

        insert_op = self.augmentations.get('insert')
        if insert_op and augmented_ids:
            augmented_ids = insert_op(augmented_ids, watch_times if watch_times else None)

        pad_len = self.max_len - len(augmented_ids)
        augmented_ids = [0] * pad_len + augmented_ids
        augmented_ids = augmented_ids[-self.max_len:]

        updated_input_tensor = torch.tensor(augmented_ids, dtype=torch.long)

        return updated_input_tensor, watch_times
    
    def _data_sample_rec_task(self, user_id, items, input_ids, target_pos, answer, index):
        # make a deep copy to avoid original sequence be modified
        copied_input_ids = copy.deepcopy(input_ids)
        target_neg = []
        seq_set = set(items)
        for _ in copied_input_ids:
            target_neg.append(neg_sample(seq_set, self.args.item_size))

        pad_len = self.max_len - len(copied_input_ids)
        copied_input_ids = [0] * pad_len + copied_input_ids
        target_pos = [0] * pad_len + target_pos
        target_neg = [0] * pad_len + target_neg

        copied_input_ids = copied_input_ids[-self.max_len:]
        target_pos = target_pos[-self.max_len:]
        target_neg = target_neg[-self.max_len:]

        assert len(copied_input_ids) == self.max_len
        assert len(target_pos) == self.max_len
        assert len(target_neg) == self.max_len

        if self.test_neg_items is not None:
            test_samples = self.test_neg_items[index]
            if len(test_samples) == 0:
                raise ValueError("test_neg_items must provide at least one negative sample per user.")

            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long), # user_id for testing
                torch.tensor(copied_input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
                torch.tensor(test_samples, dtype=torch.long),
            )
        else:
            cur_rec_tensors = (
                torch.tensor(user_id, dtype=torch.long),  # user_id for testing
                torch.tensor(copied_input_ids, dtype=torch.long),
                torch.tensor(target_pos, dtype=torch.long),
                torch.tensor(target_neg, dtype=torch.long),
                torch.tensor(answer, dtype=torch.long),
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

        assert self.data_type in {"train", "valid", "test"}

        # [0, 1, 2, 3, 4, 5, 6]
        # train [0, 1, 2, 3]
        # target [1, 2, 3, 4]
        if self.data_type == "train":
            input_ids = items[:-3]
            input_watch_times = watch_times[:-3]
            target_pos = items[1:-2]
            answer = [0] # no use
        elif self.data_type == 'valid':
            input_ids = items[:-2]
            target_pos = items[1:-1]
            input_watch_times = watch_times[:-2]
            answer = [items[-2]]

        else:
            items_with_noise, watch_times_with_noise = self._add_noise_interactions(items, watch_times)
            input_ids = items_with_noise[:-1]
            target_pos = items_with_noise[1:]
            answer = [items_with_noise[-1]]
            input_watch_times = watch_times_with_noise[:-1]
        if self.data_type == "train":
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, \
                                            target_pos, answer, index)
            cf_tensors_list = []
            # if n_views == 2, then it's downgraded to pair-wise contrastive learning
            total_augmentaion_pairs = nCr(self.n_views, 2)
            for i in range(total_augmentaion_pairs):
                cf_tensors_list.append(self._one_pair_data_augmentation(input_ids, input_watch_times))
            return (cur_rec_tensors, cf_tensors_list)
        elif self.data_type == 'valid':
            cur_rec_tensors = self._data_sample_rec_task(user_id, items, input_ids, \
                                target_pos, answer, index)
            return cur_rec_tensors
        else:
            cur_rec_tensors = self._data_sample_rec_task(user_id, items_with_noise, input_ids, \
                                target_pos, answer, index)
            # 根据cur_rec_tensors[1]即新的input_ids获取对应的input_watch_times进行增强
            aug_input_ids, watch_times = self._test_data_augmentation(input_ids, input_watch_times)
            rec_tensor_list = list(cur_rec_tensors)
            rec_tensor_list[1] = aug_input_ids
            cur_rec_tensors = tuple(rec_tensor_list)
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
