# CoSeRec AI Agent Guide

## Big Picture
- This workspace extends CoSeRec with watch-time-aware sequence modeling and augmentation confidence scoring.
- Main pipeline: data loading/splitting and watch-time stats (`src/datasets.py`) -> SASRec-style model forward (`src/models.py`) -> recommendation + contrastive/joint losses (`src/trainers.py`).
- There are two entry families: baseline-style training (`src/main.py`) and joint recommendation + adjustment training (`src/joint_main.py`).

## Code Layout
- Run Python entry points from `src/` so relative imports like `from datasets import ...` resolve.
- `src/main.py` builds `RecWithContrastiveLearningDataset` + `CoSeRecTrainer`; `src/joint_main.py` builds `RecWithAdjustmentDataset` + `CoSeRecAdjustmentTrainer`.
- Keep argparse/log naming in sync: `show_args_info`, `args_str`, `args.log_file`, and `args.checkpoint_path` are relied on by scripts and evaluation flows.
- `src/datasets.py` controls split semantics and tensor contracts; preserve its output tuple shapes when changing datasets or trainer loops.

## Data Assumptions
- Dataset text files are read from `data/` by default, but some dataset names are remapped to absolute local paths in `src/main.py` and `src/joint_main.py` (`KuaiRec`, `KuaiRand`, `KuaiSAR`, `UniKRec`). Do not silently remove this behavior.
- Sequence split convention in `src/datasets.py`: train uses `items[:-3]`, valid uses `items[:-2]` with answer `items[-2]`, test uses `items[:-1]` with answer `items[-1]`.
- Padding uses `0`; mask token remains `max_item + 1`.
- If `--full_sort` is off, `test_neg_items` length must match user count exactly.

## Training & Evaluation
- Quick start: `cd src && bash sports.sh`.
- Typical training script: `cd src && bash run.sh` (watch-time-aware CoSeRec path).
- Joint path script: `cd src && bash run_jointmain.sh`.
- Manual eval examples:
	- `cd src && python main.py --data_name Sports_and_Outdoors --full_sort --do_eval --model_idx 0`
	- `cd src && python main.py --data_name KuaiRec-u5-i5 --do_eval --use_item_adjustment --enable_watch_time_gate`
- There is no dedicated unit-test suite in this repo; `src/test.sh` is an evaluation runner script, not a test framework.

## Augmentation & Similarity Details
- `args.base_augment_type` and `args.augment_type_for_short` select augmentation behavior through `RecWithContrastiveLearningDataset.augmentations`.
- Offline similarity cache path is `data/<dataset>_<similarity_model_name>_similarity.pkl`.
- Watch-time feature width is centralized in `src/data_augmentation.py` (`WATCH_TIME_FEATURE_DIM`, `WATCH_TIME_PAD_VECTOR`); reuse these constants instead of hardcoded vectors.

## Extending Safely
- Preserve dataset/trainer contracts:
	- Train loader yields `(rec_batch, cf_batches)`.
	- Eval/test loader yields `rec_batch` only.
	- Rec tuple has 7 fields for full-sort path and 8 fields when sampled negatives are attached.
- Do not return raw variable-length watch-time lists from dataset outputs; keep fixed-size padded tensors to avoid DataLoader collate failures.
- Keep reproducibility hooks (`set_seed`, argparse defaults, output naming) stable unless intentionally changing experiment protocol.

## Debug Tips
- Inspect runtime flags via `show_args_info` first; many "wrong result" issues are misconfigured toggles (`--enable_watch_time_gate`, `--enable_time_model`, `--use_item_adjustment`).
- If sampled evaluation crashes, check `test_neg_items` per-user lengths and tuple field counts from `src/datasets.py`.
- If CUDA is tight, reduce `--batch_size` or `--max_seq_length` before changing model code.
- For project overview/details, link to root docs instead of duplicating content: `README.md`, `src/README.md`, and `TUASRec.md`.
