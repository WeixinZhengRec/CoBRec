# nohup bash run_jointmain.sh > /dev/null 2>&1 &
# pkill -f "run_jointmain.sh"
# pkill -f "python joint_main.py"
# ps aux | grep main.py

#!/usr/bin/env bash
# dataset='KuaiRand-u10-i10'
# dataset='KuaiRec-u5-i5'
# dataset='KuaiSAR-u20-i20' # u10i10 debug ms to s
dataset='UniKRec-u5-i5'

gpu_id=1

# shared defaults
max_seq_length=100
cf_weight=0.03 # 0.03
epochs=1000
adj_stage1_epochs=250
adj_weight=0.1
# 越小对原序列破坏越小，且序列更多但是序列差异越小(总增强数一定时,rate越大,threshold应该越大,也越稳定)

# kuairand在origin fusion+no proj下的最好参数:0.8,0.4,0.4
# kuairand在user norm+no proj下的最好参数:65_2_2
insert_score_threshold=2
substitute_score_threshold=2
mask_score_threshold=2
case "$dataset" in
  KuaiRand-u10-i10)
    insert_rate=0.7
    substitute_rate=0.6 # 0.1
    mask_rate=0.4
    ;;
  KuaiSAR-u20-i20|KuaiSAR-u10-i10)
    # insert_rate=0.7
    # substitute_rate=0.5
    # mask_rate=0.7
    insert_rate=0.7
    substitute_rate=0.6
    mask_rate=0.8
    ;;
  KuaiRec-u5-i5|UniKRec-u5-i5)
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
log_suffix="${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-joint_s1${adj_stage1_epochs}"
log_file="./wolog/jointmain-attnhead-onlykv-${dataset}-${log_suffix}.log"

  # --enable_diff_time_model \
  # --enable_time_model \
# python main.py --data_name $dataset --gpu_id 1 --max_seq_length "$max_seq_length" --do_eval --use_item_adjustment --full_sort
# exit 0
echo "Running dataset '$dataset'. Logging to $log_file"
python joint_main.py \
  --data_name "$dataset" \
  --gpu_id "$gpu_id" \
  --max_seq_length "$max_seq_length" \
  --cf_weight "$cf_weight" \
  --epochs "$epochs" \
  --adj_stage1_epochs "$adj_stage1_epochs" \
  --adj_weight "$adj_weight" \
  --gamma "$mask_rate" \
  --insert_rate "$insert_rate" \
  --substitute_rate "$substitute_rate" \
  --insert_score_threshold "$insert_score_threshold" \
  --substitute_score_threshold "$substitute_score_threshold" \
  --mask_score_threshold "$mask_score_threshold" \
  --full_sort \
  --use_item_adjustment \
  --enable_watch_time_gate \
  --augment_threshold 10 \
  --do_eval
# >& "$log_file"
