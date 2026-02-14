# nohup bash params.sh > /dev/null 2>&1 &
# ps aux | grep main.py

#!/usr/bin/env bash
dataset='KuaiRand-u10-i10'
# dataset='KuaiRec-u5-i5'
# dataset='KuaiSAR-u20-i20' # u20i20 debug ms to s

gpu_id=0

# shared defaults
max_seq_length=100
cf_weight=0.03
epochs=1000
# 越小对原序列破坏越小，且序列更多但是序列差异越小(总增强数一定时,rate越大,threshold应该越大,也越稳定)
# insert_rate=0.4 # [0.1,0.9]
# substitute_rate=0.1 # [0.1,0.9]
# mask_rate=0.7 # [0.1,0.9]
# insert_score_threshold=0.5 # [0,1]
# substitute_score_threshold=0.5 # [0,1]
# mask_score_threshold=0.5 # [0,1]

# rate_array_08=($(seq 0.1 0.1 0.8))
# rate_array_09=($(seq 0.1 0.1 0.9))
# threshold_array=($(seq 0.1 0.2 1.0))

rate_array_08=($(seq 0.1 0.1 1.0))
rate_array_09=($(seq 0.1 0.3 1.0))
threshold_array=($(seq 1 1 5))
# 按照范围随机采样生成多组参数进行训练
# 循环10次，每次生成一组新的参数
for i in {1..20}
do
  insert_rate=${rate_array_08[RANDOM % ${#rate_array_08[@]}]}
  substitute_rate=${rate_array_09[RANDOM % ${#rate_array_09[@]}]}
  mask_rate=${rate_array_09[RANDOM % ${#rate_array_09[@]}]}

  # insert_rate=0.5
  # substitute_rate=0.7
  # mask_rate=0.7

  # insert_score_threshold=${threshold_array[RANDOM % ${#threshold_array[@]}]}
  # substitute_score_threshold=${threshold_array[RANDOM % ${#threshold_array[@]}]}
  # mask_score_threshold=${threshold_array[RANDOM % ${#threshold_array[@]}]}

  insert_score_threshold=${threshold_array[RANDOM % ${#threshold_array[@]}]}
  substitute_score_threshold=${threshold_array[RANDOM % ${#threshold_array[@]}]}
  mask_score_threshold=${threshold_array[RANDOM % ${#threshold_array[@]}]}

  insert_score_threshold=2
  substitute_score_threshold=2
  mask_score_threshold=2

  log_suffix="${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}"
  log_file="2rate-${dataset}-${log_suffix}-weightloss.log"

  # python main.py --data_name $dataset --gpu_id 1 --max_seq_length "$max_seq_length" --do_eval --use_item_adjustment --full_sort
  # exit 0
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
    --use_item_adjustment \
    --full_sort \
    --enable_watch_time_gate \
    --enable_time_model \
  >& "$log_file"
done
