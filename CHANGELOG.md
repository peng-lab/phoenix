# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/
[semantic versioning]: https://semver.org/

## [Unreleased]

### Added

- Basic tool, preprocessing and plotting functions
- `SpatialDataset(native_mpp=...)` to override the H&E pixel size.
- Installation guide at `docs/installation.md`; the README install section now links to it.

### Changed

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
