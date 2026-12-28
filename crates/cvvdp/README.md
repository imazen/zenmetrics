# cvvdp

Pure safe-Rust (`#![forbid(unsafe_code)]`) CPU implementation of [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) (`pycvvdp` v0.5.7 parity within `<= 1e-3` JOD) for still-image and streaming video perceptual quality assessment, with multi-architecture SIMD via `archmage`, `magetypes`, and `magemath`. Supports `no_std + alloc` (including `wasm32`) when built with `--no-default-features --features alloc`.

## Quick Start

Score an sRGB image pair (JOD in `[0, 10]`, where `10.0` means imperceptible difference):

```rust
use cvvdp::{Cvvdp, CvvdpParams};

let (w, h) = (64u32, 64u32);
let reference = vec![128u8; (w * h * 3) as usize];
let distorted = vec![120u8; (w * h * 3) as usize];

let mut scorer = Cvvdp::new(w, h, CvvdpParams::default())?;
let jod: f32 = scorer.score(&reference, &distorted)?;
# Ok::<(), cvvdp::Error>(())
```

### Zero-Copy `zenpixels 0.6` Views & Cached References

Pass borrowed `PixelView` frames (packed or strided) or cache the reference pyramid across repeated encoder iterations:

```rust
use cvvdp::{Cvvdp, CvvdpParams};

let (w, h) = (64u32, 64u32);
let reference = vec![128u8; (w * h * 3) as usize];
let candidate = vec![122u8; (w * h * 3) as usize];

let mut scorer = Cvvdp::new(w, h, CvvdpParams::default())?;
scorer.warm_reference(&reference)?;
let jod = scorer.score_with_warm_ref(&candidate)?;
let mut diffmap = Vec::new();
let jod_map = scorer.score_with_warm_ref_diffmap(&candidate, &mut diffmap)?;
assert_eq!(diffmap.len(), (w * h) as usize);
# Ok::<(), cvvdp::Error>(())
```

## `zenpsy-api 0.1.3` Integration (Incremental RDO & Spatial Maps)

Enable the `zenpsy` feature to use `cvvdp` through the shared `zenpsy-api 0.1.3` contract on `zenpixels 0.6` frames (preferred input format `LinearRgbF32Planar`; SDR sRGB/Display P3, RGB16, and native HDR PQ/HLG/linear are accepted directly):

- **`cvvdp::zenpsy::Cvvdp`**: Prepared full-frame JOD + `cvvdp.distortion` (`LinearEnergy`) scoring (`evaluate_shared` for concurrent read-only scoring), plus single-pass checkpointed incremental `PatchSession` and `StagedPatchSession` evaluation with bit-exact rollback and zero steady-state allocations on probe/stage/rollback/commit.
- **`cvvdp::zenpsy::CvvdpSpatial`**: Cached-reference JOD + `cvvdp.distortion` (`LinearEnergy`) scoring (`evaluate_shared`, single-thread `max_threads(Some(1))` support) plus opt-in native `"diffmap"` (`D_px`) per-pixel distortion maps (including map-only `skip_scores`) and closed-form pre-allocation resource planning.

## Display Models, Strip Mode & Streaming Video

- **Display models & viewing geometry:** `Cvvdp::with_geometry` accepts `DisplayModel` (`STANDARD_4K`, `STANDARD_FHD`, `STANDARD_HDR_PQ`, `STANDARD_HDR_HLG`, `STANDARD_HDR_LINEAR`) and `DisplayGeometry` (or named presets via `cvvdp::presets`).
- **Low-RAM strip mode:** `Cvvdp::new_strip` + `score_strip` / `score_with_warm_ref_strip` evaluates large frames strip-by-strip with bit-identical output to full-frame scoring.
- **Streaming video:** `VideoScorer::new` + `push_frame` + `finish` (or `score_video*`) holds only the active temporal-filter window in memory, supporting `TempFilter::{Default, HpTrans, GradTrans}`, `TempPadding::{Replicate, Symmetric, Valid}`, and nominal-fps resampling.

## Feature Flags

| Feature | Default | Description |
|---|:-:|---|
| `std` | yes | Runtime CPU SIMD detection and `std` support (`no_std + alloc` when disabled) |
| `parallel` | yes | Rayon per-band parallelism (implies `std`) |
| `avx512` | no | Opt-in 16-lane AVX-512 pyramid, LUT gather, and transcendental dispatch |
| `zenpsy` | no | `zenpsy-api 0.1.3` `Cvvdp` (`PatchSession` / `StagedPatchSession`) and `CvvdpSpatial` (`diffmap`) adapters |
| `pixels` | no | Additional `zenpixels-convert` pixel-format conversions |
| `alloc` | no | Explicit `no_std + alloc` marker for WebAssembly / embedded builds |

## Production Supply Chain

`cvvdp` itself is Pure safe-Rust (`#![forbid(unsafe_code)]`), with a small dependency tree:

- `archmage`, `magetypes`, `magemath` (safe SIMD dispatch & transcendentals)
- `zenpixels` (pixel format & strided view interchange)
- `serde_json` (`alloc`-only parser for bundled `data/*.json` display presets)
- Optional: `rayon` (`parallel`), `zenpsy-api` (`zenpsy`), `zenpixels-convert` (`pixels`)

## License & Attribution

Dual-licensed under **MIT OR Apache-2.0** (`LICENSE-MIT`, `LICENSE-APACHE`).

Based on [ColorVideoVDP](https://github.com/gfxdisp/ColorVideoVDP) (`pycvvdp` v0.5.7) by Rafal K. Mantiuk, Param Hanji, Maliha Ashraf, Yuta Asano, and Alexandre Chapiro (MIT License).
