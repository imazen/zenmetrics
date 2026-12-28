# Changelog

All notable changes to `cvvdp` are documented here.

## [Unreleased]

### QUEUED BREAKING CHANGES

## [0.1.1] - Unreleased

### Added
- Upgrade optional `zenpsy-api` dependency and `zenpsy-testkit` dev-dependency to `0.1.3`.
- Emit `cvvdp.distortion` (`ScoreScale::LinearEnergy`, `Direction::Lower`, `perfect = 0.0`) on `CvvdpSpatial` alongside `cvvdp` (`Psychophysical`).
- Implement `StagedPatchSession` (`as_staged`, `as_staged_mut`, `stage_patch`, `commit_staged`, `discard_staged`, `has_staged`) on `CvvdpPatchSession` with exact checkpoint capture, panic-safe rollback guards, and zero steady-state heap allocations.
- Implement `Metric::preferred_input_format() -> InputFormatPreference::LinearRgbF32Planar` on `Cvvdp` and `CvvdpSpatial`, and `WarmReference::evaluate_shared(&self)` on `PreparedCvvdp` and `PreparedCvvdpSpatial`.
- Make `Cvvdp` and `PreparedCvvdpSpatial` `Sync + RefUnwindSafe` (replacing internal `Cell<Option<u32>>` strip state with `AtomicU32`) so `PreparedCvvdpSpatial::evaluate_shared(&self)` can run concurrently across threads.
- Honor `EvalOpts::with_max_threads(Some(n))` (running strictly single-threaded without starting Rayon workers so any thread ceiling `n >= 1` is respected) on `CvvdpSpatial` and its resource planner.
- Native Display P3, HDR PQ/HLG, and RGB16 ingress (`#142`), `MapRequest::NamedSet` and `skip_scores` map-only evaluation (`#135`), and closed-form pre-allocation resource planning (`#134`) in the `zenpsy` adapter.

### Changed
- Account for both undo and staged-best checkpoints in `CvvdpPatchSession::plan_patch` upper bounds, include per-call candidate scratch for `PreparedCvvdpSpatial::evaluate_shared` in `WarmEvaluate` resource plans, and bound native runtime/allocator residency in resource plans.

### Fixed
- Validate out-of-bounds and empty patch rectangles explicitly on `CvvdpPatchSession` (`ErrorKind::DimensionMismatch`) before clamping.
- Satisfy Rust 1.101 `clippy::unnecessary_lazy_evaluations` lint.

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
