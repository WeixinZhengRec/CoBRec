# nohup bash run_jointmain_wcs_ablation.sh > ./1dynamic/wcs_ablation_qk_fronzenb_tanhproj/runner.log 2>&1 &
# pkill -f "run_jointmain_wcs_ablation.sh"
# pkill -f "python joint_main.py"
# ps aux | grep joint_main.py

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CONDA_ENV="${CONDA_ENV:-clipRec}"
gpu_id="${GPU_ID:-0}"

# Override example: DATASETS="KuaiRand-u10-i10 KuaiSAR-u20-i20" bash run_jointmain_wcs_ablation.sh
if [[ -n "${DATASETS:-}" ]]; then
  read -r -a datasets <<< "$DATASETS"
else
  datasets=(
    'KuaiRand-u10-i10'
    'KuaiSAR-u20-i20'
    'KuaiRec-u5-i5'
  )
fi

# shared defaults
max_seq_length="${MAX_SEQ_LENGTH:-100}"
cf_weight="${CF_WEIGHT:-0.03}"
epochs="${EPOCHS:-1000}"
adj_stage1_epochs="${ADJ_STAGE1_EPOCHS:-250}"
adj_weight="${ADJ_WEIGHT:-0.1}"

if [[ -n "${ABLATIONS:-}" ]]; then
  read -r -a ablation_list <<< "$ABLATIONS"
else
  ablation_list=(full wo_wcs_cgae wo_wcs_all)
fi

insert_score_threshold="${INSERT_SCORE_THRESHOLD:-2}"
substitute_score_threshold="${SUBSTITUTE_SCORE_THRESHOLD:-2}"
mask_score_threshold="${MASK_SCORE_THRESHOLD:-2}"

log_dir="./1dynamic/wcs_ablation_qk_fronzenb_tanhproj"
mkdir -p "$log_dir"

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
      insert_rate=0.65
      substitute_rate=0.7
      mask_rate=0.8
      peak=80
      ;;
    *)
      echo "Dataset '$dataset' not recognized, using shared defaults."
      insert_rate=0.7
      substitute_rate=0.6
      mask_rate=0.7
      peak=80
      ;;
  esac

  for ablation in "${ablation_list[@]}"; do
    extra_flags=(--use_item_adjustment --enable_watch_time_gate)
    if [[ "$ablation" == "wo_wcs_cgae" ]]; then
      extra_flags+=(--wo_wcs_cgae)
    elif [[ "$ablation" == "wo_wcs_all" ]]; then
      extra_flags+=(--wo_wcs_cgae --wo_time_adaptive)
    fi

    log_suffix="${peak}dra_nxt${ablation}-${substitute_rate}${substitute_score_threshold}_${insert_rate}${insert_score_threshold}_${mask_rate}${mask_score_threshold}-joint_s1${adj_stage1_epochs}_aw${adj_weight}"
    log_file="${log_dir}/jointmain-attnhead-onlykv-${dataset}-${log_suffix}.log"

    echo "Running dataset '$dataset' ablation '$ablation' with conda env '$CONDA_ENV'. Logging to $log_file"

    conda run -n "$CONDA_ENV" python joint_main.py \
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
      "${extra_flags[@]}" \
      --augment_threshold 10 \
      --temperature 0.7 \
      --use_dynamic_cf_weight \
      --cf_peak_epoch "$peak" \
      >& "$log_file"
  done
done
