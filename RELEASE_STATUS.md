# Release candidate status

This directory was prepared from the SU-T source tracked at the local base
revision, with the selected SCA/CAF source changes and Appendix-A runner
overlaid. It is a separate copy; the original `E:\SU-T_B` checkout was not
modified by this packaging step.

The candidate intentionally excludes local datasets, annotations, pretrained
weights, generated predictions/results, logs, archives, nested TrackEval
checkout, manuscript files, and exploratory pilot directories. The original
upstream `exps/SU-T-ReID.py` is retained from the base revision; the local
machine-specific replacement was not copied.

This is **not yet a verified publication release**:

- Sanitized Appendix-A Seq07 validation tables and completion metadata are now
  included under `deploy/appendix_a_seq07_v1_code/reported_results/`. The
  original run also had workstation paths and raw prediction files; those were
  not copied. See the package README for the exact shared-checkpoint protocol.
- Full training/tracking reproduction and clean-environment dependency install
  have not been verified from this folder.
- Review the final file list, confirm all required licenses/notices, and run the
  release checks in `docs/GITHUB_RELEASE_GUIDE.md` before uploading.
- This folder has no Git metadata. Initialize it as a new repository or connect
  it to an author-owned GitHub repository only after those checks.
