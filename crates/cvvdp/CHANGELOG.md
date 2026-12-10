# Changelog

All notable changes to `cvvdp` are documented here.

## [Unreleased]

### QUEUED BREAKING CHANGES

## [0.1.0] - 2026-12-10

### Added
- Pure-Rust, `#![forbid(unsafe_code)]`, `no_std + alloc` CPU implementation of ColorVideoVDP (`pycvvdp` v0.5.7 parity within `<= 1e-3` JOD) with multi-arch SIMD via `archmage`, `magetypes`, and `magemath`.
- Still-image scoring (`Cvvdp::score`, `score_u16`, `score_from_linear_planes`, cached-reference `warm_reference` / `score_with_warm_ref`), per-pixel masked-error diffmaps (`score_with_diffmap`, `score_and_diffmap`), and bit-exact low-RAM strip evaluation (`new_strip`, `score_strip`).
- Zero-copy `zenpixels 0.6` ingress (`score_view`, `warm_reference_view`, `score_with_warm_ref_view`, `score_with_diffmap_view`).
- Opt-in `zenpsy` feature (`zenpsy-api 0.1`):
  - `cvvdp::zenpsy::Cvvdp` with prepared references and single-pass checkpointed incremental `PatchSession` RDO (`update_patch_checkpointed`, zero steady-state allocations on probe/rollback/commit).
  - `cvvdp::zenpsy::CvvdpSpatial` exposing cached-reference JOD scoring and native `"diffmap"` (`D_px`) spatial distortion maps.
- Streaming video scoring (`VideoScorer`, `score_video*`, `TempFilter::{Default, HpTrans, GradTrans}`, `TempPadding::{Replicate, Symmetric, Valid}`, and nominal-fps resampling).
- Built-in display model and viewing-geometry preset registry (`DisplayPreset::Standard4k`, `StandardFhd`, `StandardHdrPq`, `StandardHdrHlg`, `StandardHdrLinear`, `CustomDisplay`).
