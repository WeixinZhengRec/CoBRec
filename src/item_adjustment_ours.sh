#!/usr/bin/env bash
# Run the reverse-noise item adjustment model on the ours-u10-i10 dataset.
# dataset='ours-u10-i10'
# dataset='KuaiRec-u5-i5'
dataset='KuaiSAR-u10-i10'
python item_adjustment_main.py \
  --data_name $dataset \
  --gpu_id 1 \
  --max_seq_length 100 \
  --output_dir output/ 
# nohup bash item_adjustment_ours.sh > /dev/null 2>&1 &
# pkill -f "python item_adjustment_main.py"
# ps aux | grep item_adjustment_main.py