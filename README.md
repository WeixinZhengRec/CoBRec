# CoBRec

Coarse-to-Fine Augmentation for Short-Video Sequential Recommendation via Watch-Duration Confidence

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

## Train

All commands should be launched from the `src/` directory.

The three main dataset commands are:

```bash
python main.py --data_name KuaiRec-u5-i5 --gamma 0.8 --insert_rate 0.65 --substitute_rate 0.7

python main.py --data_name KuaiRand-u10-i10 --gamma 0.45 --insert_rate 0.75 --substitute_rate 0.6

python main.py --data_name KuaiSAR-u20-i20 --gamma 0.8 --insert_rate 0.7 --substitute_rate 0.6
```

## Evaluation

The Python entry points save logs and checkpoints under the directories configured in code. Evaluation is handled by the corresponding `--do_eval` flag.

