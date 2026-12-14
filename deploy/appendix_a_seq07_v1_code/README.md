# Appendix A Seq07 validation rerun

This package reruns Appendix A.2-A.5 under one documented protocol because the
available historical artifacts do not identify the seed and all fixed settings
for every row in the submitted tables.

## Frozen protocol

- Sequence_07 validation only, 230 frames; training seed 0.
- YOLOX-X, input 800x1440, batch size 2, one GPU, FP16, 80 epochs, original
  initialization checkpoint, and the same optimization/native augmentation
  settings as `exps/su_t_reid_c0.py`. Training seed 0 is an integer set by the
  package's dedicated Exp file; it is not passed through the string-based CLI
  override parser. The zoom intervals remain the values in the C0 Exp file.
- SCA scale ranges remain zoom-in [1.10, 1.30], zoom-out [0.75, 0.90], and
  zoom-in probability 0.50. Each A.2-A.4 comparison varies only the named
  parameter; all other augmentation settings remain at p=0.60, blur p=0.15,
  and color p=0.
- Tracking uses the Fixed SU-T configuration in `exps/su_t_reid_fixed.py` and
  the frozen command-line settings below; only `--conf` changes in A.5.
- HOTA, CLEAR/MOTA/IDSW/Frag, and Identity/IDF1 are recomputed with the
  project-pinned TrackEval checkout and the same validation GT.

This is a controlled re-evaluation of the appendix sensitivity tables. It does
not use Sequences 09-11 and does not change the final test results.

## Run

Copy this folder under `SU-T_B/deploy/` on the Linux machine, activate the
existing `su_t` environment, and from the SU-T_B repository root run:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python deploy/appendix_a_seq07_v1_code/tools/run_appendix_a.py --dry-run
python deploy/appendix_a_seq07_v1_code/tools/run_appendix_a.py \
  --trackeval /path/to/TrackEval
```

By default, the script expects the initialization and Re-ID checkpoints under
`pretrained/` in the repository and the baseline detector checkpoint under
`YOLOX_outputs/baseline_seed0/`. Override these paths for your local layout:

```bash
python deploy/appendix_a_seq07_v1_code/tools/run_appendix_a.py \
  --trackeval /path/to/TrackEval \
  --init-checkpoint /path/to/pretrained/Checkpoint.pth.tar \
  --baseline-checkpoint /path/to/YOLOX_outputs/baseline_seed0/best_ckpt.pth.tar \
  --reid-checkpoint /path/to/pretrained/ReID-Checkpoint.pth
```

Training is sequential and may take substantial GPU time: the A.2-A.4 tables
contain 15 rows but only 13 distinct seed-0 detector configurations. The
identical reference configuration (scale p=0.60, blur p=0.15, color p=0) is
trained once and its checkpoint is reported in the corresponding reference
row of each table. A.5 reuses the selected SCA detector checkpoint and changes
only the inference confidence threshold; it does not retrain for each
threshold. Logs, per-run tracking predictions, and raw TrackEval products are
local outputs and are not part of the curated public results.

The script does not delete existing run output. If an output directory already
contains a checkpoint, it reuses that checkpoint; otherwise, an unmarked
existing output causes the script to stop for inspection. For a clean
reproduction, start with fresh experiment output directories or independently
verify any checkpoint before allowing it to be reused.

## Expected outputs

`deploy/appendix_a_seq07_v1_code/results/` will contain the frozen protocol,
run manifest, `metrics.csv`, and grouped `mean_sd.csv`. Each result is a single
seed-0 observation; the SD cells are deliberately blank and must not be read as
zero variability. Metric percentages are reported to three decimal places. A
`COMPLETE.json` is written only after all expected predictions and metrics pass
validation.

## Completed validation results

The sanitized, completed Seq07 validation tables are in `reported_results/`.
They contain 26 metric rows across A.2-A.5 and one seed (seed 0); standard
deviations are therefore left blank. `COMPLETE.json` records hashes of the
inputs and source files by filename, without exposing workstation paths.
Prediction files, raw logs, annotations, and model weights are not included.
These are validation sensitivity results and must not be presented as test-set
performance.
