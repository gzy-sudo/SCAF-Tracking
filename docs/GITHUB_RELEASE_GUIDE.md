# GitHub release preparation (SCA/CAF paper)

This repository is research code based on the upstream SU-T project. It is not
a redistribution package for MFT25 or pretrained weights. Keep the upstream
`LICENSE` and all third-party license/notice files.

## Dataset and weights

Do not add local dataset copies, annotations, videos, or checkpoints to Git.
Download MFT25 from the official project links in the root README and follow
the dataset's own terms. Keep the expected directory name `MFT25/` locally;
that path is ignored by Git. Pretrained files belong under `pretrained/` and
are also ignored. Record the exact public download location and checksums in
the release documentation if redistribution is not authorized.

Before upload, verify that no local MFT25 copies or model weights are tracked:

```bash
git status --short --untracked-files=all
git ls-files | grep -E '^(datasets|MFT25|shared_tracking_inputs|trackeval_data)/'
git ls-files | grep -E '\.(pth|pth\.tar|pt|ckpt)$'
```

These checks should produce no local dataset or weight entries. The upstream
`motmetrics` package contains small benchmark fixture files, including
`gt.txt`; preserve those upstream test fixtures rather than treating them as
MFT25 data.

## Intended paper-code scope

Keep the upstream SU-T source and licenses, plus only the reviewed files needed
to reproduce the SCA/CAF paper:

- SCA implementation: `yolox/data/data_augment.py`,
  `yolox/data/datasets/mosaicdetection.py`, and the paper's SCA experiment
  configuration. Use the paper configuration, not the local replacement
  `exps/SU-T-ReID.py` unless it has been verified and made portable.
- CAF implementation and its minimal dependencies: `trackers/association.py`,
  `trackers/SUT_reid_UKF.py`, `trackers/geometry_safety.py`,
  `tools/su_tracker.py`, `utils/args.py`, and the exact CAF/fixed experiment
  configurations referenced by the manuscript.
- Appendix-A rerun source and instructions under
  `deploy/appendix_a_seq07_v1_code/`; include result tables only after checking
  that the run is complete and that the files contain no local paths or GT.
- Concise environment/install instructions, dataset/checkpoint instructions,
  commands, expected outputs, and machine-readable selected settings.

The BoxMOT validation-selected settings for the nine comparison trackers are
published as JSON under `docs/boxmot/`. They record the BoxMOT version, Seq07
validation split, selection metric (mean HOTA over SCA detector seeds 0, 1, and
2), tie rule, selected parameter values, and validation summary statistics.

Exclude failed or exploratory pilots, diagnostic traces, local predictions,
GT, logs, caches, compiled extensions, generated archives, and manuscript or
reviewer files. The top-level `.gitignore` is a safety net, not a substitute
for reviewing the exact files being staged.

## Before upload

1. Create/fork an author-owned GitHub repository. This checkout's `origin` has
   historically pointed at the upstream SU-T repository; verify it before any
   push and never push this research modification to the upstream remote.
2. Review every modified tracked file (`git diff --name-only`) and every
   selected untracked source file. Do not use `git add -A` in this mixed
   experiment workspace.
3. Do not add `external/TrackEval` as a normal directory: it is a nested Git
   checkout. Document its tested revision or add a proper submodule.
4. Replace absolute machine paths in public configs/scripts with CLI options
   or documented relative paths. Confirm dependency versions in a clean
   environment.
5. Run focused SCA/CAF tests and at least one documented end-to-end command on
   the declared environment. State clearly which checks were not run.
6. Inspect the staged list, scan it for secrets and private files, and confirm
   all included third-party licenses/notices before commit.

Do not publish the current working tree wholesale: it contains local data,
weights, outputs, and exploratory experiments that are not part of the paper
release.
