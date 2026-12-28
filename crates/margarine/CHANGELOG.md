# Changelog

All notable changes to `margarine` are documented here.

## [Unreleased]

### QUEUED BREAKING CHANGES

## [0.1.1] - Unreleased

### Added
- Upgrade optional `zenpsy-api` dependency and `zenpsy-testkit` dev-dependency to `0.1.3`.
- Honor `EvalOpts::with_max_threads(Some(n))` (running strictly single-threaded without starting Rayon workers so any thread ceiling `n >= 1` is respected) across `MargarineMetric`, `PreparedMargarine`, `MargarineRegion`, and resource planning.
- Implement `Metric::preferred_input_format() -> InputFormatPreference::LinearRgbF32Planar` on `MargarineMetric`.
- Implement `WarmReference::evaluate_shared(&self)` on `PreparedMargarine` and `MargarineRegion` for concurrent read-only evaluation against a shared prepared reference.
- Support full SDR Display P3 and BT.2020 (`RGB8`/`RGB16`/`RGBF32` sRGB and linear) inputs, `MapRequest::NamedSet`, `skip_scores` map-only evaluation, and closed-form pre-allocation resource planning in the `zenpsy` adapter (`#134`, `#135`).

### Changed
- Bound native worker and allocator residency in resource plans (`context_init` and parallel upper bounds).

## [0.1.0] - 2026-12-10

### Added
- Initial crates.io release of `margarine`, a `#![forbid(unsafe_code)]`, row-streamed SIMD Malta Butteraugli-lineage perceptual distance metric (`simd-row-malta`, 128-row / 512-column strip geometry, primary max pooling plus 5-norm `max`/`p1`/`p2`/`p3`/`p6` reporting).
- Native JXL-RDO library surface (enabled by default via `jxl-rdo`):
  - Direct independently strided linear-sRGB (`JxlInput::jxlrgb`) pull ingress — bit-exact (`0` error) vs canonical `simd-row-malta` across all map cells and all 5 norms.
  - Exact standard JXL-XYB (`XybMode::Exact`) pull ingress composing `I_B * (255 / I_J) * M_B * inv(M_J)` directly into raw Butteraugli absorbances (`<= 1.03e-5` scalar error vs canonical fixtures across 18 SDR/HDR configs), plus opt-in `XybMode::ExperimentalLocal`.
  - Immutable `Arc`-backed `MargarineRef` reference cache with real zero-copy parent-cache region slicing (`compare_region` / `MargarineRegion`), score-only row streaming without full-frame diffmap allocation, and `how-far` cancellation checkpoints.
- Opt-in `zenpsy` feature (`zenpsy-api 0.1` + `zenpixels 0.6`): `MargarineMetric`, `PreparedMargarine`, and `MargarineRegion` implementing `Metric`, `PrepareReference`, `WarmReference`, and `PrepareRegion` with `"diffmap"` spatial map support.
- Optional `cli` feature (`margarine` binary) and `linear-steering` feature (`margarine-steer` binary), keeping third-party image decoders (`image`) out of library consumers' dependency trees.
