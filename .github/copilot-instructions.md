# CoSeRec AI Agent Guide

## Big Picture
- CoSeRec couples a SASRec-style transformer (`src/models.py`) with contrastive augmentations (`src/data_augmentation.py`) to learn sequence representations for recommendation.
- Training orchestrates three data flows: sequential data prep (`src/datasets.py`), model forward pass, and contrastive loss via `CoSeRecTrainer` (`src/trainers.py`).
- Item similarity drives substitute/insert augmentations through cached offline metrics (`OfflineItemSimilarity`) blended with online embedding-based scores after warm-up.

## Code Layout
- Run all Python entry points from `src/` so that relative imports (`from datasets import ...`) resolve.
- `main.py` wires argparse → data loaders → trainer; keep new flags synced with `show_args_info` logging and `args_str` naming for checkpoints/logs.
- `models.py` exposes `SASRecModel` plus similarity helpers; augmentations should call `OnlineItemSimilarity.update_embedding_matrix` after training epochs (handled in trainer).
- `datasets.py` encodes the train/valid/test split convention (last 3 interactions held out) and bundles contrastive views alongside recommendation tensors.

## Data Assumptions
- Dataset files (`data/*.txt`) store `<user_id> item1 item2 ...` with space delimiters; final three items are reserved for valid/test inside loaders.
- Padding uses `0`; the mask token is `max_item + 1`. Keep any new tokens consistent with these conventions.
- Negative items for evaluation are pre-sampled when `--full_sort` is omitted; updating sampling logic must retain `generate_test_neg_items` contract (per-user length match).

## Training & Evaluation
- Default workflow: `cd src && bash sports.sh` (or `beauty.sh`, `yelp.sh`, `run.sh`); scripts set dataset-specific hyper-parameters plus GPU ids.
- Manual run example: `python main.py --data_name Sports_and_Outdoors --gpu_id 0 --full_sort` for full ranking metrics.
- `--do_eval --model_idx <n>` loads `output/CoSeRec-<dataset>-<n>.pt` and swaps to the test matrix before scoring.
- Checkpoints, logs, and metrics are namespaced under `src/output/` using `args_str`; keep this naming if you introduce new models so evaluation scripts stay compatible.

## Augmentation & Similarity Details
- `args.base_augment_type` controls the view generator; valid keys mirror `datasets.RecWithContrastiveLearningDataset.augmentations`.
- `--augment_threshold` and `--augment_type_for_short` switch augmentation sets between short vs long sequences; ensure new augmenters respect this API.
- Offline similarity caches live at `data/<dataset>_<similarity_model_name>_similarity.pkl`; first run autogenerates them, so long-running jobs should precompute or vendor the pickle.
- After `--augmentation_warm_up_epoches`, the trainer rebuilds the train loader using hybrid (offline+online) similarity—avoid mutating `RecWithContrastiveLearningDataset` without considering this refresh path.

## Extending Safely
- When adding features to `CoSeRecTrainer.iteration`, preserve the tuple shapes returned by the dataset (`(rec_batch, cf_batches)` for training, single tuple elsewhere).
- Adjusting loss weights? Keep `args.cf_weight`/`args.rec_weight` aligned with argparse defaults so scripts remain reproducible.
- For longer sequences or new domains, bump `--max_seq_length` alongside the position embedding size (`nn.Embedding(args.max_seq_length, ...)`).
- Use `utils.set_seed` early in new entry points to match reproducibility expectations across scripts.

## Debug Tips
- Inspect runtime configs via the banner printed by `show_args_info`; mismatched flags usually surface there.
- Similarity issues often stem from missing pickle files—rerun with `--similarity_model_name Random` to isolate augmentation logic before regenerating metrics.
- If CUDA memory is tight, drop `--batch_size` or increase `--log_freq` to monitor convergence without flooding logs.
