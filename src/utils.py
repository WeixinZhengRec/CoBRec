# -*- coding: utf-8 -*-

import numpy as np
import math
import random
import os
import json
import pickle
from scipy.sparse import csr_matrix

import torch
import torch.nn.functional as F
from collections import defaultdict

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # some cudnn methods can be random even after fixing the seed
    # unless you tell it to be deterministic
    torch.backends.cudnn.deterministic = True

def nCr(n,r):
    """计算组合数nCr"""
    f = math.factorial
    return f(n) // f(r) // f(n-r)

def check_path(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f'{path} created')

def parse_item_token(token):
    """Parse a token which may include watch-time metadata."""
    if ':' in token:
        item_str, watch_time_str = token.split(':', 1)
        if watch_time_str == '' or watch_time_str is None or watch_time_str.isspace():  # 防止空字符串报错
            raise ValueError(f"Empty watch_time in token: {token}")
        watch_time = float(watch_time_str) # / 1000  # 转换成秒
        return int(item_str), np.log1p(watch_time)
    return int(token), None

def sequence_to_item_ids(sequence):
    """Extract plain item ids from a sequence that may store (item, watch_time)."""
    return [item[0] if isinstance(item, (tuple, list)) else item for item in sequence]

def sequence_to_watch_times(sequence, fill_value=None):
    """Extract watch-time values from a sequence, returning ``fill_value`` when absent."""
    if sequence and isinstance(sequence[0], (tuple, list)):
        return [item[1] for item in sequence]
    return [fill_value for _ in sequence]

def neg_sample(item_set, item_size):  # 前闭后闭
    item = random.randint(1, item_size - 1)
    while item in item_set:
        item = random.randint(1, item_size - 1)
    return item


def generate_test_neg_items(user_seq, item_size, num_negatives=100):
    """Pre-sample fixed negative items for evaluation.

    Ensures that each user receives ``num_negatives`` unique items that are
    not part of their interaction history. Falls back to sampling with
    replacement if the candidate pool is smaller than ``num_negatives``.
    """
    all_items = set(range(1, item_size))
    test_neg_items = []

    for seq in user_seq:
        interacted = set(sequence_to_item_ids(seq))
        candidates = list(all_items - interacted)

        if len(candidates) >= num_negatives:
            negatives = random.sample(candidates, num_negatives)
        else:
            if not candidates:
                raise ValueError(
                    "Cannot sample negatives: user has interacted with all available items."
                )
            repeats = random.choices(candidates, k=num_negatives - len(candidates))
            negatives = candidates + repeats
            negatives = negatives[:num_negatives]

        test_neg_items.append(negatives)

    return test_neg_items

class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, checkpoint_path, patience=7, verbose=False, delta=1e-6):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 1e-6
        """
        self.checkpoint_path = checkpoint_path
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.delta = delta

    def compare(self, score):
        for i in range(len(score)):
            # 有一个指标增加了就认为是还在涨
            if score[i] > self.best_score[i]+self.delta:
                return False
        return True

    def __call__(self, score, model):
        # score HIT@10 NDCG@10

        if self.best_score is None:
            self.best_score = score
            self.score_min = np.array([0]*len(score))
            self.save_checkpoint(score, model)
        elif self.compare(score):
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(score, model)
            self.counter = 0

    def save_checkpoint(self, score, model):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            # ({self.score_min:.6f} --> {score:.6f}) # 这里如果是一个值的话输出才不会有问题
            print(f'Validation score increased.  Saving model ...')
        torch.save(model.state_dict(), self.checkpoint_path)
        self.score_min = score

def kmax_pooling(x, dim, k):
    index = x.topk(k, dim=dim)[1].sort(dim=dim)[0]
    return x.gather(dim, index).squeeze(dim)

def avg_pooling(x, dim):
    return x.sum(dim=dim)/x.size(dim)


def generate_rating_matrix_valid(user_seq, num_users, num_items):
    # three lists are used to construct sparse matrix
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        item_ids = sequence_to_item_ids(item_list)
        for item in item_ids[:-2]: #
            row.append(user_id)
            col.append(item)
            data.append(1)

    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items))

    return rating_matrix

def generate_rating_matrix_test(user_seq, num_users, num_items):
    # three lists are used to construct sparse matrix
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        item_ids = sequence_to_item_ids(item_list)
        for item in item_ids[:-1]: #
            row.append(user_id)
            col.append(item)
            data.append(1)

    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items))

    return rating_matrix

def get_user_seqs(data_file):
    lines = open(data_file).readlines()
    user_seq = []
    item_set = set()
    for line in lines:
        user, items = line.strip().split(' ', 1)
        tokens = [token for token in items.split(' ') if token]
        parsed_items = [parse_item_token(token) for token in tokens]
        user_seq.append(parsed_items)
        item_set |= {item_id for item_id, _ in parsed_items}
    max_item = max(item_set)

    num_users = len(lines)
    num_items = max_item + 2

    valid_rating_matrix = generate_rating_matrix_valid(user_seq, num_users, num_items)
    test_rating_matrix = generate_rating_matrix_test(user_seq, num_users, num_items)
    # 最短序列长度
    print('Min sequence length:', min([len(seq) for seq in user_seq]))
    return user_seq, max_item, valid_rating_matrix, test_rating_matrix

def get_user_seqs_long(data_file):
    lines = open(data_file).readlines()
    user_seq = []
    long_sequence = []
    item_set = set()
    for line in lines:
        user, items = line.strip().split(' ', 1)
        tokens = [token for token in items.split(' ') if token]
        parsed_items = [parse_item_token(token) for token in tokens]
        long_sequence.extend(sequence_to_item_ids(parsed_items)) # 后面的都是采的负例
        user_seq.append(parsed_items)
        item_set |= {item_id for item_id, _ in parsed_items}
    max_item = max(item_set)

    return user_seq, max_item, long_sequence

def get_user_seqs_and_sample(data_file, sample_file):
    lines = open(data_file).readlines()
    user_seq = []
    item_set = set()
    for line in lines:
        user, items = line.strip().split(' ', 1)
        tokens = [token for token in items.split(' ') if token]
        parsed_items = [parse_item_token(token) for token in tokens]
        user_seq.append(parsed_items)
        item_set |= {item_id for item_id, _ in parsed_items}
    max_item = max(item_set)

    lines = open(sample_file).readlines()
    sample_seq = []
    for line in lines:
        user, items = line.strip().split(' ', 1)
        tokens = [token for token in items.split(' ') if token]
        sample_items = [parse_item_token(token)[0] for token in tokens]
        sample_seq.append(sample_items)

    assert len(user_seq) == len(sample_seq)

    return user_seq, max_item, sample_seq

def get_item2attribute_json(data_file):
    item2attribute = json.loads(open(data_file).readline())
    attribute_set = set()
    for item, attributes in item2attribute.items():
        attribute_set = attribute_set | set(attributes)
    attribute_size = max(attribute_set) # 331
    return item2attribute, attribute_size

def get_metric(pred_list, topk=10):
    NDCG = 0.0
    HIT = 0.0
    MRR = 0.0
    # [batch] the answer's rank
    for rank in pred_list:
        MRR += 1.0 / (rank + 1.0)
        if rank < topk:
            NDCG += 1.0 / np.log2(rank + 2.0)
            HIT += 1.0
    return HIT /len(pred_list), NDCG /len(pred_list), MRR /len(pred_list)

def precision_at_k_per_sample(actual, predicted, topk):
    num_hits = 0
    for place in predicted:
        if place in actual:
            num_hits += 1
    return num_hits / (topk + 0.0)

def precision_at_k(actual, predicted, topk):
    sum_precision = 0.0
    num_users = len(predicted)
    for i in range(num_users):
        act_set = set(actual[i])
        pred_set = set(predicted[i][:topk])
        sum_precision += len(act_set & pred_set) / float(topk)

    return sum_precision / num_users

def recall_at_k(actual, predicted, topk):
    sum_recall = 0.0
    num_users = len(predicted)
    true_users = 0
    for i in range(num_users):
        act_set = set(actual[i])
        pred_set = set(predicted[i][:topk])
        if len(act_set) != 0:
            sum_recall += len(act_set & pred_set) / float(len(act_set))
            true_users += 1
    return sum_recall / true_users


def mrr_at_k(actual, predicted, topk):
    sum_mrr = 0.0
    num_users = len(predicted)
    true_users = 0
    for i in range(num_users):
        act_set = set(actual[i])
        if len(act_set) == 0:
            continue
        true_users += 1
        for rank, item in enumerate(predicted[i][:topk]):
            if item in act_set:
                sum_mrr += 1.0 / (rank + 1.0)
                break
    if true_users == 0:
        return 0.0
    return sum_mrr / true_users


def apk(actual, predicted, k=10):
    """
    Computes the average precision at k.
    This function computes the average precision at k between two lists of
    items.
    Parameters
    ----------
    actual : list
             A list of elements that are to be predicted (order doesn't matter)
    predicted : list
                A list of predicted elements (order does matter)
    k : int, optional
        The maximum number of predicted elements
    Returns
    -------
    score : double
            The average precision at k over the input lists
    """
    if len(predicted)>k:
        predicted = predicted[:k]

    score = 0.0
    num_hits = 0.0

    for i,p in enumerate(predicted):
        if p in actual and p not in predicted[:i]:
            num_hits += 1.0
            score += num_hits / (i+1.0)

    if not actual:
        return 0.0

    return score / min(len(actual), k)


class GateScoreVisualizer:
    """Collect and visualize gate scores vs. watch_time[1] across epochs."""

    def __init__(self, save_dir: str, filename_prefix: str = "gate_scores") -> None:
        self.save_dir = save_dir
        self.filename_prefix = filename_prefix
        os.makedirs(self.save_dir, exist_ok=True)
        # epoch -> user_id -> list[{'item_id', 'watch_time', 'gate_score'}]
        self.epoch_records = defaultdict(lambda: defaultdict(list))
        # epoch -> { 'per_user': {uid: {'watch_time_mean', 'gate_score_mean'}}, 'overall': {...} }
        self.epoch_stats = {}

    def record(self, epoch: int, user_ids: torch.Tensor, item_ids: torch.Tensor,
               watch_time_one: torch.Tensor, gate_scores: torch.Tensor, mask: torch.Tensor) -> None:
        """Store per-position tuples for one batch and update epoch stats."""
        # move to cpu for serialization
        user_ids = user_ids.cpu().numpy()
        item_ids = item_ids.cpu().numpy()
        watch_time_one = watch_time_one.cpu().numpy()
        gate_scores = gate_scores.cpu().detach().numpy()
        mask = mask.cpu().numpy().astype(bool)

        # ensure epoch slot exists with expected structure
        if epoch not in self.epoch_stats:
            self.epoch_stats[epoch] = {"per_user": {}, "overall": {}}
        else:
            # migrate legacy shape if any
            if "per_user" not in self.epoch_stats[epoch]:
                self.epoch_stats[epoch] = {"per_user": {}, "overall": {}}

        entries = self.epoch_records[epoch]
        per_user_watch = defaultdict(list)
        per_user_gate = defaultdict(list)
        batch_size, seq_len = item_ids.shape
        for b in range(batch_size):
            uid = int(user_ids[b])
            for l in range(seq_len):
                if not mask[b, l]:
                    continue
                wt_val = float(watch_time_one[b, l])
                gs_val = float(gate_scores[b, l])
                entries[uid].append({
                    "item_id": int(item_ids[b, l]),
                    "watch_time": wt_val,
                    "gate_score": gs_val,
                })
                per_user_watch[uid].append(wt_val)
                per_user_gate[uid].append(gs_val)

        # aggregate per-user means for this call
        per_user_stats = {}
        for uid in per_user_watch:
            w_list = per_user_watch[uid]
            g_list = per_user_gate[uid]
            per_user_stats[uid] = {
                "watch_time_mean": float(np.mean(w_list)),
                "gate_score_mean": float(np.mean(g_list)),
            }

        # merge with previous stats in the same epoch by weighted average on counts
        epoch_stat = self.epoch_stats[epoch]
        for uid, stats in per_user_stats.items():
            prev = epoch_stat["per_user"].get(uid)
            if prev is None:
                epoch_stat["per_user"][uid] = {**stats, "count": len(per_user_watch[uid])}
            else:
                total_count = prev.get("count", 0) + len(per_user_watch[uid])
                wt_mean = (prev["watch_time_mean"] * prev.get("count", 0) + stats["watch_time_mean"] * len(per_user_watch[uid])) / total_count
                gs_mean = (prev["gate_score_mean"] * prev.get("count", 0) + stats["gate_score_mean"] * len(per_user_watch[uid])) / total_count
                epoch_stat["per_user"][uid] = {
                    "watch_time_mean": float(wt_mean),
                    "gate_score_mean": float(gs_mean),
                    "count": total_count,
                }

        # update overall mean based on per-user means
        all_users = epoch_stat["per_user"].values()
        if all_users:
            epoch_stat["overall"] = {
                "watch_time_mean": float(np.mean([u["watch_time_mean"] for u in all_users])),
                "gate_score_mean": float(np.mean([u["gate_score_mean"] for u in all_users])),
            }

    def finalize(self) -> None:
        """Persist collected data and optionally plot epoch-level trends."""
        # convert defaultdicts to plain dicts for serialization
        serializable_records = {
            epoch: {int(uid): items for uid, items in user_dict.items()}
            for epoch, user_dict in self.epoch_records.items()
        }

        records_path = os.path.join(self.save_dir, f"{self.filename_prefix}_records.json")
        with open(records_path, "w") as fp:
            json.dump(serializable_records, fp, indent=2)

        stats_path = os.path.join(self.save_dir, f"{self.filename_prefix}_stats.json")
        with open(stats_path, "w") as fp:
            json.dump(self.epoch_stats, fp, indent=2)

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skip gate-score plot.")
            return

        if not self.epoch_stats:
            return

        epochs = sorted(self.epoch_stats.keys())

        # gather per-point values for scatter and aggregate stats per epoch
        epoch_watch = {}
        epoch_gate = {}
        for e in epochs:
            for uid, items in self.epoch_records[e].items():
                # 抽样展示
                if random.random() > 0.2:
                    continue
                if e not in epoch_watch:
                    epoch_watch[e] = []
                    epoch_gate[e] = []
                epoch_watch[e].append(np.mean([rec["watch_time"] for rec in items]))
                epoch_gate[e].append(np.mean([rec["gate_score"] for rec in items]))

        fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)

        # watch_time scatter + error bars
        ax = axes[0]
        for e in epochs:
            ax.scatter([e] * len(epoch_watch[e]), epoch_watch[e], s=6, alpha=0.25, color="tab:blue")
        ax.errorbar(epochs, np.mean(epoch_watch[e]), yerr=np.std(epoch_watch[e]), fmt="o", color="tab:blue", ecolor="tab:blue", capsize=3, label="watch_time[1] mean±std")
        ax.set_xlabel("epoch")
        ax.set_ylabel("watch_time[1]")
        ax.set_xticks(epochs)
        ax.legend()

        # gate score scatter + error bars
        ax = axes[1]
        for e in epochs:
            ax.scatter([e] * len(epoch_gate[e]), epoch_gate[e], s=6, alpha=0.25, color="tab:orange")
        ax.errorbar(epochs, np.mean(epoch_gate[e]), yerr=np.std(epoch_gate[e]), fmt="o", color="tab:orange", ecolor="tab:orange", capsize=3, label="gate score mean±std")
        ax.set_xlabel("epoch")
        ax.set_ylabel("gate score")
        ax.set_xticks(epochs)
        ax.legend()

        plt.tight_layout()
        plot_path = os.path.join(self.save_dir, f"{self.filename_prefix}_trend.png")
        plt.savefig(plot_path)
        plt.close(fig)

def mapk(actual, predicted, k=10):
    """
    Computes the mean average precision at k.
    This function computes the mean average prescision at k between two lists
    of lists of items.
    Parameters
    ----------
    actual : list
             A list of lists of elements that are to be predicted
             (order doesn't matter in the lists)
    predicted : list
                A list of lists of predicted elements
                (order matters in the lists)
    k : int, optional
        The maximum number of predicted elements
    Returns
    -------
    score : double
            The mean average precision at k over the input lists
    """
    return np.mean([apk(a, p, k) for a, p in zip(actual, predicted)])

def ndcg_k(actual, predicted, topk):
    res = 0
    for user_id in range(len(actual)):
        k = min(topk, len(actual[user_id]))
        idcg = idcg_k(k)
        dcg_k = sum([int(predicted[user_id][j] in
                         set(actual[user_id])) / math.log(j+2, 2) for j in range(topk)])
        res += dcg_k / idcg
    return res / float(len(actual))


# Calculates the ideal discounted cumulative gain at k
def idcg_k(k):
    res = sum([1.0/math.log(i+2, 2) for i in range(k)])
    if not res:
        return 1.0
    else:
        return res

