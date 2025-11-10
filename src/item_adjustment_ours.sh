#!/usr/bin/env bash
# Run the reverse-noise item adjustment model on the ours-u10-i10 dataset.
python item_adjustment_main.py \
  --data_name ours-u10-i10 \
  --gpu_id 0 \
  --max_seq_length 100 \
  --output_dir output/ 
# nohup bash item_adjustment_ours.sh > /dev/null 2>&1 &
# pkill -f "python item_adjustment_main.py"