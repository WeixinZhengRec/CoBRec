# CUDA_VISIBLE_DEVICES=0 python main.py --data_name KuaiRand-1k --gpu_id 1 --max_seq_length 200 --full_sort
# nohup bash run.sh > core10.log 2>&1 &
# python main.py --data_name cose-u10-i10 --gpu_id 0 --max_seq_length 100 --cf_weight 0.03 --epoch 1000 \
# >& cose-u10-i10.log
# python main.py --data_name ours-u10-i10 --gpu_id 0 --max_seq_length 100 --cf_weight 0.03 --epoch 1000 --use_item_adjustment \
# >& ours-u10-i10-SIM-inserttwo-bert4rec.log
# nohup bash run.sh > /dev/null 2>&1 &
dataset='KuaiRand-u10-i10'
dataset='KuaiRec-u5-i5'
# python main.py --data_name $dataset --gpu_id 0 --max_seq_length 100 --cf_weight 0.03 --epoch 1000 --use_item_adjustment \
# >& $dataset-SIM-inserttwo-bert4rec-lognorm-conf22_65-ui-3tsas-dropout-gate.log
python main.py --data_name $dataset --gpu_id 0 --max_seq_length 100 --do_eval --use_item_adjustment --log_gate_score --enable_watch_time_gate