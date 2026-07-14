# nohup bash run_jointmain_th.sh > /dev/null 2>&1 &
# pkill -f "run_jointmain_th.sh"
# pkill -f "python joint_main.py"
# ps aux | grep main.py

#!/usr/bin/env bash
datasets=(
  'KuaiRand-u10-i10'
  'UniKRec-u5-i5'
  'KuaiSAR-u20-i20'
)

datasets=('UniKRec-u5-i5')

gpu_id=1

# shared defaults
max_seq_length=100
cf_weight=0.03
epochs=1000
adj_stage1_epochs=250
adj_weight=0.1
score_threshold=2
for dataset in "${datasets[@]}"; do
  case "$dataset" in
    KuaiRand-u10-i10)
      insert_rate=0.75
      substitute_rate=0.6
      mask_rate=0.45
      peak=30
      ;;
    KuaiSAR-u20-i20|KuaiSAR-u10-i10)
      insert_rate=0.7
      substitute_rate=0.6
      mask_rate=0.8
      peak=30
      ;;
    KuaiRec-u5-i5|UniKRec-u5-i5)
      # insert_rate=0.7
      # substitute_rate=0.5
      # mask_rate=0.7
      insert_rate=0.65
      substitute_rate=0.7
      mask_rate=0.8
      peak=80
      ;;
    *)
  esac
  
  mkdir -p ./1dynamic/thlog_aug10_qk_fronzenb_tanhproj
  for score_threshold in 1 2 3; do
    if [ "$score_threshold" -eq 2 ]; then
      continue
    fi
    echo "Running dataset '$dataset' with score_threshold='$score_threshold'. insert_rate='$insert_rate', substitute_rate='$substitute_rate', mask_rate='$mask_rate'"

    insert_score_threshold=$score_threshold
    substitute_score_threshold=$score_threshold
    mask_score_threshold=$score_threshold

    log_suffix="${peak}dra_nxt${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-joint_s1${adj_stage1_epochs}_aw${adj_weight}"
    log_file="./1dynamic/thlog_aug10_qk_fronzenb_tanhproj/jointmain-attnhead-onlykv-${dataset}-${log_suffix}.log"

    echo "Running dataset '$dataset'. Logging to $log_file"
    cmd=(
      python joint_main.py
      --data_name "$dataset"
      --gpu_id "$gpu_id"
      --max_seq_length "$max_seq_length"
      --cf_weight "$cf_weight"
      --epochs "$epochs"
      --adj_stage1_epochs "$adj_stage1_epochs"
      --adj_weight "$adj_weight"
      --gamma "$mask_rate"
      --insert_rate "$insert_rate"
      --substitute_rate "$substitute_rate"
      --insert_score_threshold "$insert_score_threshold"
      --substitute_score_threshold "$substitute_score_threshold"
      --mask_score_threshold "$mask_score_threshold"
      --full_sort
      --use_item_adjustment
      --enable_watch_time_gate
      --augment_threshold 10
      --temperature 0.7
      --use_dynamic_cf_weight
      --cf_peak_epoch "$peak"
    )
    "${cmd[@]}" > "$log_file" 2>&1
  done
done