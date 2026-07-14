# nohup bash run_jointmain_params.sh > /dev/null 2>&1 &
# pkill -f "run_jointmain_params.sh"
# pkill -f "python joint_main.py"
# ps aux | grep main.py

#!/usr/bin/env bash
datasets=(
  'KuaiRec-u5-i5'
  'KuaiRand-u10-i10'
  'KuaiSAR-u20-i20'
)
gpu_id=0
short_aug_types=(
  'SI'
  'SM'
  'IM'
)

# shared defaults
max_seq_length=100
cf_weight=0.03
# cf_weight=0.1
# cf_weight=0
epochs=1000
adj_stage1_epochs=250
adj_weight=0.1
score_threshold=2
cf_peak_epoch=30
# 越小对原序列破坏越小，且序列更多但是序列差异越小(总增强数一定时,rate越大,threshold应该越大,也越稳定)
# 选择通用参数组（调模型时切换：G1/G2/G3/G4/G5）-考虑多样性与准确性
for dataset in "${datasets[@]}"; do
case "$dataset" in
    KuaiRand-u10-i10)
      insert_rate=0.75
      substitute_rate=0.6
      mask_rate=0.45
      ;;
    KuaiSAR-u20-i20|KuaiSAR-u10-i10)
      insert_rate=0.7
      substitute_rate=0.6
      mask_rate=0.8
      ;;
    KuaiRec-u5-i5|UniKRec-u5-i5)
      insert_rate=0.7
      substitute_rate=0.5
      mask_rate=0.7
      ;;
    *)
      echo "Dataset '$dataset' not recognized, using shared defaults."
      ;;
  esac
  echo "Running dataset '$dataset' with exp group '$exp_group'. insert_rate='$insert_rate', substitute_rate='$substitute_rate', mask_rate='$mask_rate'"

  insert_score_threshold=$score_threshold
  substitute_score_threshold=$score_threshold
  mask_score_threshold=$score_threshold

  # ours:22_65->88_65
  # mkdir ./wolog
  mkdir -p ./1dynamic/comauglog_aug10_qk_fronzenb_tanhproj
  log_suffix="30dra_nxt${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-joint_s1${adj_stage1_epochs}_aw${adj_weight}"

  for short_aug in "${short_aug_types[@]}"; do
    log_file="./1dynamic/comauglog_aug10_qk_fronzenb_tanhproj/jointmain-attnhead-onlykv-${dataset}-${log_suffix}-short${short_aug}.log"

    echo "Running dataset '$dataset' short_aug='$short_aug'. Logging to $log_file"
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
      --cf_peak_epoch "$cf_peak_epoch"
      --augment_type_for_short "$short_aug"
    )
    "${cmd[@]}" > "$log_file" 2>&1
  done

done