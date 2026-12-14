# SCAF-Tracking: SCA and CAF for Underwater Fish MOT

Research code for our study of **Scale-Controlled Augmentation (SCA)** and
**Confidence-Adaptive Fusion (CAF)** for underwater multi-fish tracking. This
repository contains the SCA/CAF changes built on the SU-T tracking framework;
it is not the original SU-T repository or a mirror of its paper results.

## Research components

- **SCA** applies controlled scale transformations during detector training
  and synchronizes each transformation with the bounding-box annotations. Its
  implementation is in `yolox/data/data_augment.py` and
  `yolox/data/datasets/mosaicdetection.py`; the experiment configuration is
  `exps/SU-T-ReID-E1.py`.
- **CAF** adapts the Re-ID appearance-fusion scale according to detection
  confidence. Its tracking implementation and options are in
  `trackers/association.py`, `tools/su_tracker.py`, and `utils/args.py`.
  `exps/su_t_reid_p1.py` enables CAF, while
  `exps/su_t_reid_fixed.py` provides the fixed-fusion comparison.

These components address different stages: SCA changes detector training
augmentation; CAF changes confidence-conditioned appearance fusion during
association.

## Repository contents

| Path | Contents |
|---|---|
| `exps/` | SCA, CAF, and fixed-fusion experiment configurations |
| `trackers/`, `tools/`, `utils/` | Tracking and association implementation |
| `yolox/` | Detector and synchronized augmentation implementation |
| `deploy/appendix_a_seq07_v1_code/` | Appendix A validation rerun script, instructions, and sanitized results |
| `docs/boxmot/` | Seq07 validation-selected BoxMOT settings for comparison trackers |
| `docs/RELEASE_AUDIT.md` | Scope and limitations of the release checks |

## Data and checkpoints

The MFT25 dataset is **not included** in this repository. It is available from
the [Zenodo record](https://zenodo.org/records/24554325) under restricted
access. To request access, contact **uuhu02889@gmail.com**. Dataset access is
subject to the terms specified by the dataset authors and Zenodo record.

Pretrained weights are also not included; obtain them from the relevant
official distribution channels and follow their terms. Do not commit dataset
files, annotations, or model weights to this repository. After obtaining the
dataset, the code expects it under the YOLOX data directory (commonly
`datasets/mft25/`); set `YOLOX_DATADIR` if using another location. Keep required
pretrained files in a local `pretrained/` directory.

## Environment

The included `conda_env.yaml` records a Linux/CUDA environment snapshot. It has
not been verified as a portable, clean-install recipe. Install a compatible
PyTorch/CUDA environment, then install this checkout and its dependencies as
required by your platform. GPU training and evaluation require CUDA-capable
hardware. TrackEval is an external dependency and is not vendored here.

## Run the experiments

Run commands from the repository root after preparing the dataset and local
checkpoints. A typical SCA detector training command is:

```bash
python tools/train.py \
  -f exps/SU-T-ReID-E1.py \
  -b 2 -d 1 --fp16 \
  -c pretrained/Checkpoint.pth.tar
```

To evaluate tracking with the CAF configuration, use the corresponding trained
detector and Re-ID weights:

```bash
python tools/su_tracker.py \
  -f exps/su_t_reid_p1.py \
  -b 1 -d 1 --fp16 --fuse \
  -c YOLOX_outputs/<experiment>/best_ckpt.pth.tar \
  --fast_reid_weights pretrained/ReID-Checkpoint.pth
```

Exact dataset split, evaluation, and parameter settings depend on the
experiment. See the Appendix A package README for the frozen Seq07 validation
protocol and rerun command. The checked-in Appendix A tables are validation
sensitivity results for seed 0, not test-set results or multi-seed estimates.

## Validation-selected comparison settings

The nine comparison trackers' selected BoxMOT settings are provided as
machine-readable JSON in `docs/boxmot/`. Selection used mean HOTA over SCA
detector seeds 0, 1, and 2 on Sequence 07 validation. These files document
selected settings and validation summaries; they do not replace each
tracker's implementation or claim a clean end-to-end reproduction.

## Attribution and related work

This work builds on **SU-T**, which introduced the MFT25 benchmark and the
underwater fish tracking framework. Please also cite SU-T when using its
dataset or code, and follow the MFT25 dataset terms:

> Weiran Li, Yeqiang Liu, Qiannan Guo, Yijie Wei, Hwa Liang Leo, and Zhenbo Li.
> *When Trackers Date Fish: A Benchmark and Framework for Underwater Multiple
> Fish Tracking.* Proceedings of the AAAI Conference on Artificial
> Intelligence, 2026. [Project](https://vranlee.github.io/SU-T/) ·
> [Paper](https://arxiv.org/abs/2507.06400) ·
> [Upstream code](https://github.com/vranlee/SU-T)

The SCA/CAF paper citation should be added here once its final bibliographic
information is available. This repository retains the upstream SU-T license
and third-party notices; see `LICENSE` and the notices distributed alongside
the dependencies.

## Release scope

This is a curated research-code release. It excludes MFT25 files, annotations,
weights, predictions, and training logs. Runtime installation and full
end-to-end reproduction have not been independently verified in a clean
environment; see `docs/RELEASE_AUDIT.md` for details.
