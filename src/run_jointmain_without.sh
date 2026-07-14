# nohup bash run_jointmain_without.sh > /dev/null 2>&1 &
# pkill -f "run_jointmain_without.sh"
# pkill -f "python joint_main.py"
# ps aux | grep main.py

#!/usr/bin/env bash
datasets=(
  'UniKRec-u5-i5'
  'KuaiRand-u10-i10'
  'KuaiSAR-u20-i20'
)
# datasets=('KuaiRand-u10-i10')
# datasets=('KuaiSAR-u20-i20')
# datasets=(
#   'KuaiSAR-u20-i20'
#   'KuaiRand-u10-i10'
# )
datasets=('UniKRec-u5-i5')
# peak=80

gpu_id=0

# shared defaults
max_seq_length=100
cf_weight=0.03
epochs=1000
adj_stage1_epochs=250
adj_weight=0.1


insert_score_threshold=2
substitute_score_threshold=2
mask_score_threshold=2

# 越小对原序列破坏越小，且序列更多但是序列差异越小(总增强数一定时,rate越大,threshold应该越大,也越稳定)
for dataset in "${datasets[@]}"; do
  case "$dataset" in
    KuaiRand-u10-i10)
      # insert_rate=0.7
      # substitute_rate=0.6
      # mask_rate=0.4
      insert_rate=0.75
      substitute_rate=0.6
      mask_rate=0.45
      peak=30
      ;;
    KuaiSAR-u20-i20|KuaiSAR-u10-i10)
      insert_rate=0.7
      substitute_rate=0.6
      mask_rate=0.8
      # insert_rate=0.2
      # substitute_rate=0.2
      # mask_rate=0.2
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
      echo "Dataset '$dataset' not recognized, using shared defaults."
      ;;
  esac
  echo "Running dataset '$dataset'. insert_rate='$insert_rate', substitute_rate='$substitute_rate', mask_rate='$mask_rate'"
  mkdir -p ./1dynamic/withoutlog_aug10_qk_fronzenb_tanhproj

  for ablation in no_item_adjustment wo_time_adaptive base_ssl no_time_gate; do
    log_suffix="${peak}dra_nxt${ablation}-${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-joint_s1${adj_stage1_epochs}_aw${adj_weight}"
    
    log_file="./1dynamic/withoutlog_aug10_qk_fronzenb_tanhproj/jointmain-attnhead-onlykv-${dataset}-${log_suffix}.log"

    echo "Running dataset '$dataset' ablation '$ablation'. Logging to $log_file"

    use_item_adjustment_flag="--use_item_adjustment"
    wo_time_adaptive_flag=""
    enable_time_gate_flag="--enable_watch_time_gate"

    if [[ "$ablation" == "no_item_adjustment" ]]; then
      use_item_adjustment_flag=""
      continue
    elif [[ "$ablation" == "wo_time_adaptive" ]]; then
      wo_time_adaptive_flag="--wo_time_adaptive"
      # continue
    elif [[ "$ablation" == "base_ssl" ]]; then
      wo_time_adaptive_flag="--wo_time_adaptive"
      # 改了joint_main的186行赋值逻辑和数据增强的call条件
      continue
    elif [[ "$ablation" == "no_time_gate" ]]; then
      enable_time_gate_flag=""
      continue
    fi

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
      $use_item_adjustment_flag \
      $wo_time_adaptive_flag \
      $enable_time_gate_flag \
      --augment_threshold 10 \
      --temperature 0.7 \
      --use_dynamic_cf_weight \
      --cf_peak_epoch "$peak" \
    >& "$log_file"
  done
done
