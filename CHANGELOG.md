# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

## [0.0.1rc1] - 2026-12-17

First pre-release on PyPI, as `phoenix-spatial` (`pip install --pre phoenix-spatial`). The import name stays
`phoenix`.

### Added

- Publishing to PyPI: `.github/workflows/release.yaml` builds once and uploads with trusted publishing, to PyPI when a
  GitHub release is published and to TestPyPI when the workflow is run by hand, as a dry run. `docs/releasing.md` is
  the step-by-step release checklist.
- Package metadata: SPDX `license = "PolyForm-Noncommercial-1.0.0"` with `license-files` (PEP 639) in place of the
  proprietary-license classifier, plus `Development Status :: 3 - Alpha` and a changelog URL.
- Basic tool, preprocessing and plotting functions
- `SpatialDataset(native_mpp=...)` to override the H&E pixel size.
- Installation guide at `docs/installation.md`; the README install section now links to it.

### Changed

- The distribution is renamed to `phoenix-spatial` (the `phoenix` names on PyPI and Read the Docs are taken), and the
  docs move to <https://phoenix-spatial.readthedocs.io>.
- `spatialrefinery[segmentation]` is now a regular dependency on the PyPI release (`>=0.0.1rc1`) instead of a git
  reference, so the package can be uploaded to PyPI.
- The sdist no longer includes `phoenix_demo.ipynb`, `scripts/` or `slurm_scripts/`; they stay in the repository.
- **Breaking:** the `full` extra is removed. A plain `pip install` now pulls everything phoenix needs (torch,
  torchvision, timm, h5py, spatialdata, pytorch-lightning, segmentation), with torch unpinned. The
  `torch==2.12.1` / `torchvision==0.27.1` pin for the CUDA 13 flash-attn wheel, and `vector-quantize-pytorch`, moved
  to the new `optimized` extra. Replace `uv sync --extra full` with `uv sync` (or `uv sync --extra optimized` for the
  H100 stack).

### Fixed

- `SpatialDataset` now takes the H&E pixel size from the store's `spatialdata_io_reader` attributes (`source_mpp` for
  `xenium`, `source_he_mpp` for `he`). H&E-only stores, whose transformations are identity, were assumed to be 1.0
  um/px, so their 112 px crop covered ~25 um instead of 112 um. **Predictions on H&E-only stores change** and should be
  regenerated; Xenium stores are bit-identical. A store with neither the attributes nor a micron-scaled
  `nucleus_boundaries` now raises instead of silently assuming 1.0 um/px.

[unreleased]: https://github.com/peng-lab/phoenix/compare/v0.0.1rc1...HEAD
[0.0.1rc1]: https://github.com/peng-lab/phoenix/releases/tag/v0.0.1rc1
