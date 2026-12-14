# Upload audit (2026-12-14)

Scope: this curated source folder only. The original experimental workspace
was not modified. No GitHub repository was created, committed, or pushed.

## Checks completed

- All 348 Python source files parse successfully. An inherited OC-SORT
  docstring has an invalid-escape warning; this is not a syntax failure.
- The Appendix-A public results have 26 rows, seed 0, 13 distinct training
  configurations, and a complete status. The metrics and summary file SHA-256
  hashes match their sanitized completion metadata.
- Both BoxMOT selected-configuration JSON files parse successfully and contain
  the nine trackers' Seq07 validation selections (BoxMOT 26.0.0).
- No local MFT25 dataset copy, model checkpoint, experimental prediction,
  video, archive, training log, or nested Git checkout was found in this folder.
- A common-token-pattern scan found no GitHub/OpenAI/AWS tokens or private-key
  headers. Pattern scanning is not a guarantee that all secrets are absent.
- Removed the Conda machine-specific installation prefix and replaced the
  personal Windows dataset paths in the dataset-analysis example with relative
  paths. Dataset/checkpoint files remain separately obtained resources.
- Upstream license files are retained. The root README explicitly separates
  the extension from the original SU-T documentation and results.

## Limitations and inherited files

- No GPU training/tracking, clean-environment installation, or full paper
  reproduction was performed during this upload audit. A syntax check does
  not establish runtime correctness or reproducibility.
- `conda_env.yaml` is an exported Linux/CUDA environment snapshot, not a
  verified portable installer. Resolve platform/package availability before
  claiming a clean installation has been tested.
- FastReID's inherited examples/configurations and generated Cython C sources
  still contain upstream example/build-machine paths. They are not the
  researcher's private data or the paper's primary execution settings. They
  have been retained to avoid silently changing third-party source.
- FastReID demo test images and motmetrics test fixtures are inherited sample
  assets, not MFT25 data. Retaining upstream notices does not constitute an
  independent legal review of every bundled asset's redistribution rights.
- BoxMOT JSON files expose selected parameters and validation summaries, not
  a tested end-to-end implementation of every baseline experiment.

This folder is suitable for source-code upload with the above limitations
disclosed; it is not certified as a fully reproduced publication release.
