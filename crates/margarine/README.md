# margarine

Pure safe-Rust (`#![forbid(unsafe_code)]`), row-streamed Butteraugli-lineage perceptual image distance metric (`simd-row-malta`, 128-row / 512-column strip geometry) with native JXL-RDO planar/XYB ingress and `zenpsy-api 0.1.3` support. Lower scores mean less distortion (`0.0` = identical).

Margarine is designed for encoder rate-distortion optimization and large-image scoring where full-frame Butteraugli's memory footprint is prohibitive (~4× scoring throughput and ~¼ peak RAM on large frames compared to full-frame Butteraugli).

## Quick Start

Compare linear-sRGB planar images directly with reusable reference caching (`MargarineRef`) and reusable scratch (`MargarineScratch`):

```rust
use margarine::{
    JxlInput, MapRequest, MargarineRef, MargarineScratch, Planes, RdoConfig, Rect,
};

let (w, h) = (32, 32);
let r = vec![0.25f32; w * h];
let g = vec![0.50f32; w * h];
let b = vec![0.75f32; w * h];
let mut dist_r = r.clone();
dist_r[w * 16 + 16] = 0.40;

let ref_planes = Planes::new([&r, &g, &b], w, h, [w; 3])?;
let dist_planes = Planes::new([&dist_r, &g, &b], w, h, [w; 3])?;

let reference = MargarineRef::new(JxlInput::jxlrgb(ref_planes), RdoConfig::default())?;
let mut scratch = MargarineScratch::default();

// Full-frame score-only evaluation (streams all 5 norms without allocating a diffmap):
let eval = reference.compare(
    JxlInput::jxlrgb(dist_planes),
    &mut scratch,
    MapRequest::None,
)?;
assert!(eval.norms.max > 0.0);

// Zero-copy parent-cache region comparison (borrows immutable parent planes):
let tile = Rect {
    x: 0,
    y: 0,
    width: 16,
    height: 16,
};
let sub_planes = Planes::new([&dist_r, &g, &b], 16, 16, [w; 3])?;
let sub_eval = reference.compare_region(
    tile,
    JxlInput::jxlrgb(sub_planes),
    &mut scratch,
    MapRequest::None,
)?;
assert!(sub_eval.norms.max >= 0.0);
# Ok::<(), margarine::RdoError>(())
```

## Key Capabilities

- **Strided linear-sRGB (`jxlrgb`) ingress:** Independent per-plane `f32` strides with checked bounds and active-only finite validation (NaN padding ignored); bit-exact (`0` error) vs canonical `simd-row-malta` across all map cells and all 5 norms (`max`, `p1`, `p2`, `p3`, `p6`).
- **Direct JXL-XYB (`JxlInput::jxl_xyb`) ingress:** Exact composition `I_B * (255 / I_J) * M_B * inv(M_J)` directly into raw Butteraugli absorbances (`<= 1.03e-5` scalar error vs canonical fixtures across 18 SDR/HDR configs), plus opt-in `XybMode::ExperimentalLocal` (skips adaptation blur; clearly separated and rejected if mixed with exact mode).
- **Zero-copy parent-cache `PrepareRegion`:** `MargarineRef` caches 10 frequency planes + 2 reference mask planes per scale behind `Arc`; regions borrow parent planes with zero reference recomputation or cropped-pixel allocation.
- **Score-only streaming reductions:** Evaluates all 5 norms (`max`, `p1`, `p2`, `p3`, `p6`) in row strips without allocating a full-resolution diffmap unless `MapRequest::Diffmap` is requested.
- **`zenpsy-api 0.1.3` + `zenpixels 0.6` (`zenpsy` feature):** Exposes `margarine::zenpsy::{MargarineMetric, PreparedMargarine, MargarineRegion}` implementing `Metric` (`preferred_input_format() == LinearRgbF32Planar`), `PrepareReference`, `WarmReference` (including `evaluate_shared`), and `PrepareRegion` with `"diffmap"` spatial map support (including map-only `skip_scores`), single-thread `max_threads(Some(1))` execution, closed-form resource planning, orientation refusal, and `how-far` cancellation.

## Feature Flags

| Feature | Default | Description |
|---|:-:|---|
| `jxl-rdo` | yes | Native planar linear-sRGB / JXL-XYB library API, `MargarineRef`, regions, and `how-far` cancellation |
| `rayon` | yes | Multi-threaded strip/tile parallelism |
| `zenpsy` | no | `zenpsy-api 0.1.3` + `zenpixels 0.6` adapter (`MargarineMetric`, `PreparedMargarine`, `MargarineRegion`) |
| `avx512` | no | Compatibility feature (runtime AVX-512 dispatch is always enabled via `archmage` / `magetypes`) |
| `cli` | no | Standalone `margarine` PNG/JPEG/BMP CLI binary (pulls optional `image` via `image-io`) |

## Production Supply Chain

`margarine` itself is Pure safe-Rust (`#![forbid(unsafe_code)]`); default library builds (`jxl-rdo` + `rayon`) carry zero third-party image-codec dependencies and zero external `butteraugli` crate dependency:

- `archmage`, `magetypes` (safe SIMD dispatch)
- `imgref`, `rgb` (strided pixel views and RGB sample types)
- `enough`, `how-far` (cooperative cancellation)
- Optional: `rayon` (`rayon`), `zenpsy-api`, `bytemuck` (`zenpsy`), `image` (`image-io` / `cli` / `linear-steering`)

## License & Provenance

Licensed under **BSD-3-Clause** (`LICENSE`).

Margarine builds on eight frozen Butteraugli modules (`vendor/butteraugli/`, BSD-3-Clause, matching Google's libjxl / `imazen/butteraugli` lineage) paired with row-streamed SIMD Malta kernels.
