# Source selection and scope

## Source

This repository is a curated code distribution of `JIIP-text-2026-11-26`, supplied as `JIIP_extension_package(1).zip`. The exact source archive SHA-256 and per-file provenance are in `SOURCE_MANIFEST.json`.

The seven files in `code/`, `reproduce_campaign.py`, all eight `archive_inputs/` files, and the material-property CSV are retained from that release. The material runner's default output directory is changed to `runs/argon_B`; its numerical computation is unchanged. Existing postprocessing and rendering algorithms are retained, with portable output locations and explicit external-input arguments where needed.

Historical absolute workspace prefixes in three plotting provenance JSON files are replaced with the logical prefix `original_workspace/`. These strings identify where source material was located during the original extraction; they are not paths that a user needs to create. The recorded source hashes, numerical values, and plotting inputs are unchanged.

## Included reference data

The illustrated GitHub README adds nine PNG exports under `docs/readme_assets/`, regenerated from the retained inputs with the supplied plotting workflow. These documentation assets are recorded separately from the original retained scientific sources in `SOURCE_MANIFEST.json`. The manuscript PDF supplied for README context is not part of the published code/data selection. CSV files disable Git text normalization so that their original LF/CRLF bytes and recorded input hashes survive cloning on every platform.

The compact NPZ/NPY arrays, CSV tables, metadata, and small expected results are intentional scientific inputs and test fixtures. They allow a fresh clone to reproduce the published diagnostics, figures, and tables without downloading a separate data archive or running a training campaign. The three main diagnostic NPZ files keep the physical quadrature and the original saved-state reconstruction.

`verification_diagnostics/results/` contains reference results. Recomputed results belong in `build/diagnostics` or another explicitly selected output directory. `material_extension/results/argon_B/analysis/` contains only the retained CSV for Table 7; it is not a complete argon trajectory archive.

The CSV row named `argon_higher_Re_proposal` supplies frozen argon properties. The executed experiment runner explicitly uses Reynolds number `5e7`; the historical row name does not change that value. Other rows in the CSV do not represent additional executed experiments.

## Omitted material

- Manuscript PDFs, LaTeX article/publisher template, presentations, and review images.
- Compiled figure exports, build logs, caches, historical manuscript revisions, and execution-session status/recovery records.
- The session-specific `run_authorized_campaign.py` and `resume_authorized_campaign.py`; the portable `reproduce_campaign.py` is retained.
- Large generated campaign outputs, checkpoints, and full trajectories. Fresh execution writes these under `runs/`.
- Original-source equivalence checkers, extraction/audit scripts, and older analysis helpers that require the separate original A/B archives or the entire historical release tree. Their original validation records remain in the full reproducibility package; their checks were not weakened to make the smaller repository pass.
- Older TensorFlow implementations and any separately supplied solver sources outside this selected release.

The code here can rerun the four five-seed data-variation studies and the one-seed argon experiment. It can reproduce the principal A/B saved-data diagnostics, but it does not include a complete retraining route for the original two ten-seed studies. Adding such a route would require the matching original source, target construction, and complete initialization records.

## What was checked during packaging

The lightweight checks compare recomputed diagnostic metrics against retained references, regenerate all seven table fragments, and check command interfaces without starting training or a PDE integration. Figure rendering is checked separately. GitHub Actions runs the lightweight checks; the workflow must be uploaded before its first hosted run.

No scientific parameter, physical model, viscosity convention, training algorithm, metric definition, or existing numerical result was changed as part of repository preparation.
