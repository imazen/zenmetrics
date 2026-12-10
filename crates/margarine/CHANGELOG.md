# Changelog

All notable changes to `margarine` are documented here.

## [Unreleased]

### QUEUED BREAKING CHANGES

## [0.1.0] - 2026-12-10

### Added
- Initial crates.io release of `margarine`, a `#![forbid(unsafe_code)]`, row-streamed SIMD Malta Butteraugli-lineage perceptual distance metric (`simd-row-malta`, 128-row / 512-column strip geometry, primary max pooling plus 5-norm `max`/`p1`/`p2`/`p3`/`p6` reporting).
- Native JXL-RDO library surface (enabled by default via `jxl-rdo`):
  - Direct independently strided linear-sRGB (`JxlInput::jxlrgb`) pull ingress — bit-exact (`0` error) vs canonical `simd-row-malta` across all map cells and all 5 norms.
  - Exact standard JXL-XYB (`XybMode::Exact`) pull ingress composing `I_B * (255 / I_J) * M_B * inv(M_J)` directly into raw Butteraugli absorbances (`<= 1.03e-5` scalar error vs canonical fixtures across 18 SDR/HDR configs), plus opt-in `XybMode::ExperimentalLocal`.
  - Immutable `Arc`-backed `MargarineRef` reference cache with real zero-copy parent-cache region slicing (`compare_region` / `MargarineRegion`), score-only row streaming without full-frame diffmap allocation, and `how-far` cancellation checkpoints.
- Opt-in `zenpsy` feature (`zenpsy-api 0.1` + `zenpixels 0.6`): `MargarineMetric`, `PreparedMargarine`, and `MargarineRegion` implementing `Metric`, `PrepareReference`, `WarmReference`, and `PrepareRegion` with `"diffmap"` spatial map support.
- Optional `cli` feature (`margarine` binary) and `linear-steering` feature (`margarine-steer` binary), keeping third-party image decoders (`image`) out of library consumers' dependency trees.
