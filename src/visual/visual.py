import json
import math

# 加载json文件
def load_json(file_path):
    with open(file_path, 'r') as f:
        data = json.load(f)
    return data

file_path = './CoSeRec-KuaiRand-u10-i10-0_records.json'
EPOCH = [0]
data = load_json(file_path)

epochs = data.keys()
watch_seq = {} # user: watch_time
gate_seq = {}  # user: gate_time
for epoch in epochs:
    if int(epoch) not in EPOCH:
        continue
    for uid, iids in data[epoch].items():
        u_watch_seq = [iid["watch_time"] for iid in iids]
        watch_seq.setdefault(uid, []).extend(u_watch_seq)
        u_gate_seq = [iid["gate_score"] for iid in iids]
        gate_seq.setdefault(uid, []).extend(u_gate_seq)

watches = [w for ws in watch_seq.values() for w in ws]
gates = [g for gs in gate_seq.values() for g in gs]
# 分析两者相关性
from scipy.stats import pearsonr, spearmanr
pearson_corr, _ = pearsonr(watches, gates)
spearman_corr, _ = spearmanr(watches, gates)
# 用一条直线去拟合数据，几乎没有解释力。
print(f"Pearson correlation: {pearson_corr}")	
# 数据的排名顺序有极其微弱的同向趋势。
print(f"Spearman correlation: {spearman_corr}")

# 针对每个用户统计相关性，观察是否大多数用户存在正相关
user_corr = {}
for uid, ws in watch_seq.items():
    gs = gate_seq.get(uid, [])
    if len(ws) != len(gs) or len(ws) < 2:
        continue  # 长度不匹配或样本不足时跳过
    p, _ = pearsonr(ws, gs)
    s, _ = spearmanr(ws, gs)
    # 当全部值相同会产生 nan，此时跳过
    if any(math.isnan(val) for val in (p, s)):
        continue
    user_corr[uid] = {"pearson": p, "spearman": s}

total_users = len(user_corr)
positive_pearson = sum(1 for u in user_corr.values() if u["pearson"] > 0)
positive_spearman = sum(1 for u in user_corr.values() if u["spearman"] > 0)

print(f"Users with valid correlation: {total_users}")
print(f"Positive Pearson users: {positive_pearson}/{total_users}")
print(f"Positive Spearman users: {positive_spearman}/{total_users}")

# 通用平均
# Pearson correlation: -0.02190309582017034
# Spearman correlation: 0.07329321601189168
# 分析： 从结果来看，观看时间与门控分数之间的相关性较弱，Pearson相关系数接近于0，表明两者之间几乎没有线性关系；Spearman相关系数也较低，说明两者的排序关系也不强。这可能意味着观看时间并不是影响门控分数的主要因素，或者两者之间存在复杂的非线性关系，需要进一步的分析和研究。
