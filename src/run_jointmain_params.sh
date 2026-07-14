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
# datasets=('KuaiRand-u10-i10') # G4 20
# datasets=('KuaiSAR-u20-i20') # G6, peak 30
datasets=('UniKRec-u5-i5') # G3 80
# datasets=('TsinghuaU-u5-i5')

gpu_id=1

# shared defaults
max_seq_length=100
cf_weight=0.03
# cf_weight=0.1
# cf_weight=0
epochs=1000
adj_stage1_epochs=250
adj_weight=0.1
score_threshold=2
# 越小对原序列破坏越小，且序列更多但是序列差异越小(总增强数一定时,rate越大,threshold应该越大,也越稳定)
# 选择通用参数组（调模型时切换：G1/G2/G3/G4/G5）-考虑多样性与准确性
for dataset in "${datasets[@]}"; do
  case "$dataset" in
    KuaiRand-u10-i10)
      peak=30
      ;;
    KuaiSAR-u20-i20|KuaiSAR-u10-i10)
      peak=30
      ;;
    KuaiRec-u5-i5|UniKRec-u5-i5)
      peak=80
      ;;
    *)
  esac
  # for exp_group in G1 G2 G3 G4 G5 G6 G7 ; do
  # for exp_group in G4 ; do
  # for exp_group in G8 G9 G10 G11 G12 ; do
  # for exp_group in G13 G14 G15 G16 G17 ; do
  # for exp_group in G14 G3 G6 G4 G7 ; do
  for exp_group in G14 G6 G7 ; do
  # for exp_group in G15 G17 G6 ; do
    # 通用参数组定义（所有rate均为0.05整数倍，无无效步长）
    case "$exp_group" in
      G0) insert_rate=-1; substitute_rate=-1; mask_rate=-1 ;;
      G5) insert_rate=0.65; substitute_rate=0.45; mask_rate=0.60 ;;
      G3) insert_rate=0.70; substitute_rate=0.50; mask_rate=0.70 ;;
      G1) insert_rate=0.70; substitute_rate=0.55; mask_rate=0.50 ;;
      G2) insert_rate=0.70; substitute_rate=0.60; mask_rate=0.40 ;;
      G6) insert_rate=0.70; substitute_rate=0.60; mask_rate=0.80 ;;
      G4) insert_rate=0.75; substitute_rate=0.60; mask_rate=0.45 ;;
      G7) insert_rate=0.65; substitute_rate=0.70; mask_rate=0.80 ;;
      G8) insert_rate=0.75; substitute_rate=0.75; mask_rate=0.80 ;;
      G9) insert_rate=0.80; substitute_rate=0.80; mask_rate=0.80 ;;
      G10) insert_rate=0.60; substitute_rate=0.70; mask_rate=0.90 ;;
      G11) insert_rate=0.70; substitute_rate=0.80; mask_rate=0.90 ;;
      G12) insert_rate=0.80; substitute_rate=0.80; mask_rate=0.90 ;;
      G13) insert_rate=0.90; substitute_rate=0.50; mask_rate=0.50 ;;
      G14) insert_rate=0.40; substitute_rate=0.40; mask_rate=0.40 ;;
      G15) insert_rate=0.20; substitute_rate=0.20; mask_rate=0.20 ;;
      G16) insert_rate=0.70; substitute_rate=0.20; mask_rate=0.20 ;;
      G17) insert_rate=0.90; substitute_rate=0.30; mask_rate=0.20 ;;
      *) echo "Unknown exp group: $exp_group"; exit 1 ;;
    esac
    echo "Running dataset '$dataset' with exp group '$exp_group'. insert_rate='$insert_rate', substitute_rate='$substitute_rate', mask_rate='$mask_rate'"

    insert_score_threshold=$score_threshold
    substitute_score_threshold=$score_threshold
    mask_score_threshold=$score_threshold

    # ours:22_65->88_65
    # mkdir ./wolog
    mkdir -p ./1dynamic/paramslog_aug10_qk_fronzenb_tanhproj_final
    log_suffix="${peak}dra_nxt${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-joint_s1${adj_stage1_epochs}_aw${adj_weight}"
    log_file="./1dynamic/paramslog_aug10_qk_fronzenb_tanhproj_final/jointmain-attnhead-onlykv-${dataset}-${log_suffix}.log"

      # --use_dynamic_cf_weight
      # --cf_peak_epoch 20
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