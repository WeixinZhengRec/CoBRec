# CUDA_VISIBLE_DEVICES=0 python main.py --data_name KuaiRand-1k --gpu_id 1 --max_seq_length 200 --full_sort
# nohup bash run.sh > core10.log 2>&1 &
# python main.py --data_name cose-u10-i10 --gpu_id 0 --max_seq_length 100 --cf_weight 0.03 --epoch 1000 \
# >& cose-u10-i10.log
# python main.py --data_name ours-u10-i10 --gpu_id 0 --max_seq_length 100 --cf_weight 0.03 --epoch 1000 --use_item_adjustment \
# >& ours-u10-i10-SIM-inserttwo-bert4rec.log
# nohup bash run_wo.sh > /dev/null 2>&1 &
# ps aux | grep main.py
# dataset='ours-u10-i10'
# dataset='KuaiRec-u5-i5'
# python main.py --data_name $dataset --gpu_id 1 --max_seq_length 100 --cf_weight 0.03 --epoch 1000 --use_item_adjustment --full_sort \
# >& $dataset-SIM-conf22_65-ui-3tsas-dropout-gate-newfused-proj.log
# python main.py --data_name $dataset --gpu_id 1 --max_seq_length 100 --do_eval --use_item_adjustment


#!/usr/bin/env bash
dataset='KuaiRand-u10-i10'
dataset='KuaiRec-u5-i5'
dataset='KuaiSAR-u20-i20' # u10i10 debug ms to s
dataset='UniKRec-u5-i5'

gpu_id=1

# shared defaults
max_seq_length=100
cf_weight=0.03
epochs=1000
# 越小对原序列破坏越小，且序列更多但是序列差异越小(总增强数一定时,rate越大,threshold应该越大,也越稳定)
insert_rate=0.4
substitute_rate=0.1
mask_rate=0.7
insert_score_threshold=0.5
substitute_score_threshold=0.5
mask_score_threshold=0.5

# kuairand在origin fusion+no proj下的最好参数:0.8,0.4,0.4
# kuairand在user norm+no proj下的最好参数:65_2_2
case "$dataset" in
  KuaiRand-u10-i10)
    # 很差!!!原始模型cf_weight0.03好
    insert_score_threshold=0.8
    substitute_score_threshold=0.4
    mask_score_threshold=0.4
    insert_rate=0.5
    substitute_rate=0.7
    mask_rate=0.8

    insert_score_threshold=3
    substitute_score_threshold=3
    mask_score_threshold=3
    insert_rate=0.7
    substitute_rate=0.6 # 0.1
    mask_rate=0.4
    # 每个视图控制总增强30%-50%节点，下面是保守设置
    # insert_rate=0.6
    # substitute_rate=0.7
    # mask_rate=0.6
    # insert_score_threshold=0.7
    # substitute_score_threshold=0.6
    # mask_score_threshold=0.7
    ;;
  KuaiSAR-u20-i20|KuaiSAR-u10-i10)
    # insert_rate=0.7
    # substitute_rate=0.8
    # mask_rate=0.1
    # insert_score_threshold=0.1
    # substitute_score_threshold=0.9
    # mask_score_threshold=0.3
    insert_score_threshold=2
    substitute_score_threshold=2
    mask_score_threshold=2
    insert_rate=0.7
    substitute_rate=0.5
    mask_rate=0.7
    ;;
  KuaiRec-u5-i5|UniKRec-u5-i5)
    # cf_weight=0.01
    # cf_weight=0
    # insert_score_threshold=0.9
    # substitute_score_threshold=0.6
    # mask_score_threshold=0.6
    insert_score_threshold=2
    substitute_score_threshold=2
    mask_score_threshold=2
    insert_rate=0.7
    substitute_rate=0.5
    mask_rate=0.5
    ;;
  *)
    echo "Dataset '$dataset' not recognized, using shared defaults."
    ;;
esac
# ours:22_65->88_65
# mkdir ./wolog
mkdir -p ./wolog
log_suffix="${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-onlyhead_gate-time_allgate-time_emb"
log_file="./wolog/wogate-fddeias-clip-validadd-${dataset}-${log_suffix}.log"

# python main.py --data_name $dataset --gpu_id 1 --max_seq_length "$max_seq_length" --do_eval --use_item_adjustment --full_sort
# exit 0
  # --enable_watch_time_gate \
echo "Running dataset '$dataset'. Logging to $log_file"
python main.py \
  --data_name "$dataset" \
  --gpu_id "$gpu_id" \
  --max_seq_length "$max_seq_length" \
  --cf_weight "$cf_weight" \
  --epochs "$epochs" \
  --gamma "$mask_rate" \
  --insert_rate "$insert_rate" \
  --substitute_rate "$substitute_rate" \
  --insert_score_threshold "$insert_score_threshold" \
  --substitute_score_threshold "$substitute_score_threshold" \
  --mask_score_threshold "$mask_score_threshold" \
  --full_sort \
  --use_item_adjustment \
  --enable_time_model \
  --enable_diff_time_model \
>& "$log_file"
