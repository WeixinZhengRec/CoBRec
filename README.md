# CoSeRec

Contrastive Self-supervised Sequential Recommendation with Robust Augmentation.

## Requirements

- Python >= 3.7
- PyTorch >= 1.2.0
- tqdm == 4.26.0

## Data

The repository ships with three cleaned datasets in `data/`:

- `data/KuaiRec.txt`
- `data/KuaiRand.txt`
- `data/KuaiSAR.txt`

These files are the inputs used by the current Python entry points under `src/`.

## Run

All commands should be launched from the `src/` directory.

The three main dataset commands are:

```bash
python joint_main.py --data_name KuaiRec-u5-i5 --gpu_id 1 --max_seq_length 100 --cf_weight 0.03 --epochs 1000 --adj_stage1_epochs 250 --adj_weight 0.1 --gamma 0.5 --insert_rate 0.7 --substitute_rate 0.5 --insert_score_threshold 2 --substitute_score_threshold 2 --mask_score_threshold 2 --full_sort --use_item_adjustment --enable_watch_time_gate --augment_threshold 10 --do_eval

python joint_main.py --data_name KuaiRand-u10-i10 --gpu_id 1 --max_seq_length 100 --cf_weight 0.03 --epochs 1000 --adj_stage1_epochs 250 --adj_weight 0.1 --gamma 0.4 --insert_rate 0.7 --substitute_rate 0.6 --insert_score_threshold 2 --substitute_score_threshold 2 --mask_score_threshold 2 --full_sort --use_item_adjustment --enable_watch_time_gate --augment_threshold 10 --do_eval

python joint_main.py --data_name KuaiSAR-u20-i20 --gpu_id 1 --max_seq_length 100 --cf_weight 0.03 --epochs 1000 --adj_stage1_epochs 250 --adj_weight 0.1 --gamma 0.8 --insert_rate 0.7 --substitute_rate 0.6 --insert_score_threshold 2 --substitute_score_threshold 2 --mask_score_threshold 2 --full_sort --use_item_adjustment --enable_watch_time_gate --augment_threshold 10 --do_eval
```

## Evaluation

The training scripts save logs and checkpoints under the directories configured inside each shell script. Evaluation is handled by the corresponding Python entry points and the `--do_eval` flag in the launch scripts.

