# Solar Filament Segmentation Challenge 2026 — Mask DINO at native resolution

Final submission: `release/submission_final.csv` (five-fold out-of-fold PQ 0.4777 on the 707 training photos; private leaderboard 0.39, 21st; public 0.41).
Technical report: `docs/technical_report.pdf` (see [Errata](#errata-technical-report)).

## Reproduce the predictions without retraining

1. Environment (Python 3.10, CUDA 12.8, one GPU with 16 GB): `pip install -r requirements.txt`, then install
   detectron2 0.6 (commit `a2f4a87`) and Mask DINO as described in `docs/REPRODUCE.md` (clone `IDEA-Research/MaskDINO` at commit `3831d85` into `external/MaskDINO`, apply `patches/maskdino_filament.patch`, copy `patches/point_mask.py`, build the CUDA ops).
2. Put the competition data where `src/filament_dataset.py` looks for it (`FILAMENT_ROOT`, or `datasets/filament-segmentation-2026/MAGFiLO_1.0_Kaggle_2026`; `/kaggle/input/...` is detected automatically).
3. Run `notebooks/pipeline_from_weights.ipynb`. It joins the weights in `release/weights/` (10 files in parts below 100 MB, SHA-256 in `MANIFEST.json`), runs the full inference pipeline, writes the CSV and compares it with `release/submission_final.csv`. The default runs 3 test images as a check; set `N_IMAGES = None` for the full run (about 10 h). The notebook's last cell recomputes the OOF PQ of the final setting from `release/oof_swa2_a0.75.json`. Part A of the notebook shows the training side (data and folds, 10 training runs, SWA, OOF predictions, post-processing search); it is off by default and runs with `RUN_TRAINING = True`.

## Layout

| Path | Content |
|---|---|
| `src/` | Modules: data, training, inference (`predict_submit.py`), fusion (`ensemble.py`), vote score (`vote_rescore.py`), SWA (`swa_average.py`), post-processing, PQ metric |
| `configs/` | Training and inference configs (one per fold and seed) |
| `patches/` | Our changes to Mask DINO (gradient checkpointing in the encoder, among others). The patch imports `point_mask.py`, but its memory-saving mask loss (`POINT_MASK`) is off in the 10 final models; it was used only in a rejected higher-resolution mask experiment (`configs/maskdino_filament_r50_full2048_hires_pm.yaml`) |
| `release/` | Weights, final CSV, OOF predictions, final post-processing settings |
| `scripts/` | Experiment drivers behind every number in the report; `reproduce_final.sh` rebuilds the CSV from the weights on the command line |
| `data/folds.csv` | Photo-level fold assignment |
| `docs/` | `REPRODUCE.md` (training and evaluation commands), decision rules |

Training (about 8 h per run, 5 folds × 2 seeds) is in Part A of the notebook and in `docs/REPRODUCE.md`; the trained weights are provided, so retraining is not needed.

## Errata (technical report)

The technical report (`docs/technical_report.pdf`) is kept as submitted. Three statements in it are wrong:

- **Memory.** The 10 final models do not use the point-sampled mask loss of `patches/point_mask.py` (`POINT_MASK` is off). The mask loss is Mask DINO's default, computed on 12,544 sampled points. The model fits in 16 GB through gradient checkpointing in the encoder, gradient accumulation (1 × 8), and fewer queries (300 → 150 object queries, 100 → 50 denoising queries).
- **Inference time.** One fold (2 models × 8 views) takes 41–43 s per image, so all five folds take about 210 s per image. The "41 s per image" in the report is the time for one fold. The total for the test set (about 10 h) is correct.
- **Reference.** The U-Net IoU of 0.70 on MAGFiLO is from A. Reche and C. Cid, Acta Astronautica 249, 381–398 (2026), [doi:10.1016/j.actaastro.2026.07.010](https://doi.org/10.1016/j.actaastro.2026.07.010), not from the Flat U-Net paper [7].

## License

The code, including the Mask DINO patches in `patches/`, is released under the Apache License 2.0 (`LICENSE`; copyright and scope in `NOTICE`). The trained weights in `release/weights/` and the predictions in `release/` (OOF and final CSV) are provided to reproduce the competition results; other uses are subject to the terms of the MAGFiLO dataset and of the competition. Mask DINO and Detectron2 keep their own licenses.
