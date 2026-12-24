#![forbid(unsafe_code)]

//! Codec encode dispatch for the sweep driver.
//!
//! Each codec gets its own `encode_*` function that takes the source RGB8
//! image, the integer quality, and the per-cell knob tuple JSON, and
//! returns the encoded bytes. The functions exist as a thin orchestration
//! layer — they translate JSON into typed builder calls and never modify
//! codec source.
//!
//! Knob coverage per codec (zenmetrics-cli 0.3.0):
//!
//! ## zenpng 0.1.4 (lossless; no `__expert` gate — all knobs are public)
//! `q` is ignored (PNG is lossless; for lossy-ish behaviour use
//! `near_lossless_bits`). Public builders: `compression` (u32 effort 0..=200,
//! or named preset string `"none"|"fastest"|"turbo"|"fast"|"balanced"|
//! "thorough"|"high"|"aggressive"|"intense"|"crush"|"maniac"|"brag"|
//! "minutes"`), `near_lossless_bits` (u8 0..=4 — rounds N LSBs per sample),
//! `parallel` (bool — multi-thread screening + refinement), `max_threads`
//! (u64; `0` = no limit, `1` = fully single-threaded). `filter` only has
//! one variant (`Auto`) so it isn't exposed.
//!
//! ## zenjpeg 0.8.4 (`__expert` + `trellis` enabled, path dep on sibling repo)
//! Public builders: `subsampling` (`"444"` / `"422"` / `"420"` / `"440"`),
//! `progressive` (bool), `sharp_yuv` (bool), `effort` (u8, clamped to
//! 0..=2 by zenjpeg's generic-effort API). Quality is fed through
//! `with_generic_quality(q as f32)` so cross-codec sweeps see calibrated
//! quality on the same scale as the other zen codecs.
//!
//! Expert (via `EncoderConfig::with_internal_params`):
//! `optimize_huffman` (bool), `aq_enabled` (bool), `deringing` (bool),
//! `auto_optimize` (bool, trellis-feature), `chroma_distance_scale` (f32,
//! clamped 0.1..=5.0 by builder), `pre_blur` (f32 sigma),
//! `quant_source` (string: `"jpegli"` / `"mozjpeg_default"`),
//! `progressive_mode` (string: `"baseline"` / `"progressive"` /
//! `"progressive_mozjpeg"` / `"progressive_search"` — richer alternative
//! to the bool `progressive` knob, kept for back-compat),
//! `huffman` (string: `"optimize"` / `"fixed"` / `"fixed_annex_k"` —
//! richer than `optimize_huffman`),
//! `tiny_file_mode` (string: `"auto"` / `"off"` / `"force"`),
//! `downsampling_method` (string: `"box"` / `"gamma_aware"` /
//! `"gamma_aware_iterative"`),
//! `restart_mcu_rows` (u16, 0 disables),
//! `chroma_quality` (u64 → `Some(Some(q as u8))`, null clears),
//! `optimization` (string preset: `"jpegli_baseline"` /
//! `"jpegli_progressive"` / `"mozjpeg_baseline"` / `"mozjpeg_progressive"` /
//! `"mozjpeg_max_compression"` / `"hybrid_baseline"` /
//! `"hybrid_progressive"` / `"hybrid_max_compression"`),
//! `trellis` (bool or object — `TrellisConfig` fields `lambda1` /
//! `lambda2` / `dc` / `delta_dc_weight` / `speed` plus the AQ-coupling
//! group `coupling_*`; replaces the removed `hybrid` knob, which now
//! errors with a migration hint),
//! `progressive_mode` also accepts `"smallest"` / `"smallest_search"`
//! (zenjpeg's exact entropy-stage minimizers).
//!
//! Per-plane quantization (decorrelated-plane research stimuli, 2026-09-24):
//! `chroma_distance_scales` (`[cb, cr]`, each 0.1..=5.0, refused outside —
//! `[X, B]` under `xyb`), `plane_tables` (`{"m": [y, cb, cr], "chroma_mask":
//! "all"|"lf"|"hf"}`: exact Annex K tables times per-plane multipliers,
//! 0..=256, `m = 0` = all-ones; 16-bit DQT; `q` does not move them) and
//! `allow_16bit_quant_tables` (bool). The two table policies refuse each
//! other and `chroma_distance_scale` / `quant_source` / `chroma_quality`.
//!
//! ## zenavif per-plane chroma (2026-09-24)
//! `chroma_q` (`[u, v]` qindex deltas, each -64..=63) on `backend=svt-rs`
//! only (`avif-svt`): zenavif `SvtParams::chroma_q` -> zenav1-svt's
//! `ChromaQOverride`. Part of the cell identity (zenavif fingerprint).
//!
//! ## zenjpegai (`jpegai` feature, 2026-09-24)
//! `model_id` (0..=3) and `beta_displacement_log` (`[luma, chroma]`, each in
//! the encoder's -1069..=702, lower = coarser). `q` is ignored. Needs
//! `ZENJPEGAI_MODELS` pointing at the upstream checkpoints (not
//! redistributed); a missing directory is a loud error.
//!
//! **Plan-driven zenjpeg sweeps** (`--plan rd_core|modes_full`
//! [`--plan-budget N`]) bypass the JSON knob grid entirely: cells come
//! from `zenjpeg::encode::sweep` (curated provenance-stamped axes,
//! fingerprint dedup, validity filtering, main-effects-first ordering,
//! budget ladder). See `super::plan`.
//!
//! ## zenwebp 0.4.5 (`__expert` enabled)
//! Public builders: `method`, `segments`, `sns_strength`, `filter_strength`,
//! `lossless`. Expert (via `LossyConfig::with_internal_params`):
//! `partition_limit`, `multi_pass_stats`, `smooth_segment_map`, `sharp_yuv`
//! (`"off"` / `"on"`).
//!
//! ## zenavif 0.1.7 (`__expert` enabled)
//! Public builders: `speed` (0..=10), `lossless`. Expert (via
//! `EncoderConfig::with_internal_params`): `partition_range` (`[min, max]`
//! pair, members in {4, 8, 16, 32, 64}), `complex_prediction_modes`,
//! `lrf`, `fast_deblock`.
//!
//! ## zenjxl 0.2.1 (`__expert` enabled, but `JxlEncoderConfig` does not
//! currently expose `with_internal_params` for the lossy path — internal
//! knobs live on `jxl_encoder::LossyConfig` and are not reachable from
//! the wrapper). The wrapper handles: `effort` (1..=10), `lossless`,
//! `noise`, `distance`. For lossy, the sweep also drops down to
//! `jxl_encoder::LossyConfig` directly when any expert knob is present:
//! `butteraugli_iters`, `zensim_iters`, `ssim2_iters`, `pixel_domain_loss`,
//! `patches`, `gaborish`, `error_diffusion`, `denoise`, `lf_frame`,
//! `force_strategy` (u8 or null), `progressive` ("off"/"dc-only"/"two-pass").
//! These bypass the macro-knob `effort` bundling so the picker can compose
//! independent decisions (e.g. effort=5 DCT search + 2 butteraugli iters
//! without LZ77).
//!
//! Adding a codec or knob is a local change to this file: extend the
//! match arms, document it in the module header, and add a test under
//! `tests/cli.rs` if the encoder behaviour is observable.

use crate::decode::Rgb8Image;
use serde_json::{Map, Value};
use std::error::Error;
use std::time::Instant;

/// Codec selector for the sweep CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum CodecKind {
    /// `zenpng` lossless PNG encoder.
    Zenpng,
    /// `zenjpeg` JPEG encoder (jpegli-style).
    Zenjpeg,
    /// `zenwebp` lossy/lossless WebP encoder.
    Zenwebp,
    /// `zenavif` AV1-still encoder via ravif.
    Zenavif,
    /// `zenjxl` JPEG XL encoder via jxl-encoder.
    Zenjxl,
    /// `zengif` quantizer-driven GIF encoder (plan-only sweeps).
    Zengif,
    /// `zentiff` lossless TIFF encoder (plan-only sweeps).
    Zentiff,
    /// `zenjpegai` JPEG AI (learned) encoder; `--features jpegai` and
    /// `ZENJPEGAI_MODELS`. `q` is ignored: rate is `model_id` plus
    /// `beta_displacement_log`.
    Zenjpegai,
}

impl CodecKind {
    pub fn name(self) -> &'static str {
        match self {
            CodecKind::Zenpng => "zenpng",
            CodecKind::Zenjpeg => "zenjpeg",
            CodecKind::Zenwebp => "zenwebp",
            CodecKind::Zenavif => "zenavif",
            CodecKind::Zenjxl => "zenjxl",
            CodecKind::Zengif => "zengif",
            CodecKind::Zentiff => "zentiff",
            CodecKind::Zenjpegai => "zenjpegai",
        }
    }
}

/// Encoded output bundle.
#[derive(Debug)]
pub struct EncodedCell {
    pub bytes: Vec<u8>,
    pub encode_ms: f64,
}

// ── Recognized knob names per codec ──────────────────────────────────────
//
// Every name a codec's `encode_*` reads MUST appear in its list, and any
// knob NOT in the list is a hard `encode()` error (see
// [`reject_unknown_knobs`]). A silently-ignored knob is the worst failure
// mode for a source-informing sweep: a cell labelled `{"xyb":true}` whose
// encoder quietly drops the unknown key and emits the YCbCr default writes
// thousands of mislabelled rows into the training parquet that look correct.
// When you add a `knobs.get("foo")` to an `encode_*`, add `"foo"` here.
const PNG_KNOBS: &[&str] = &[
    "compression",
    "near_lossless_bits",
    "parallel",
    "max_threads",
    "quantize",
];
const JPEG_KNOBS: &[&str] = &[
    // public builders
    "subsampling",
    "progressive",
    "sharp_yuv",
    "effort",
    // XYB color-mode axes (EncoderConfig::xyb)
    "xyb",
    "xyb_subsampling",
    // expert / InternalParams
    "optimize_huffman",
    "aq_enabled",
    "deringing",
    "auto_optimize",
    "chroma_distance_scale",
    "pre_blur",
    "quant_source",
    "progressive_mode",
    "huffman",
    "tiny_file_mode",
    "downsampling_method",
    "restart_mcu_rows",
    "chroma_quality",
    "optimization",
    "trellis",
    // Per-plane quantization (decorrelated-plane research stimuli).
    "chroma_distance_scales",
    "plane_tables",
    "allow_16bit_quant_tables",
    // Tombstone: recognized so encode_jpeg can emit the migration error
    // pointing at "trellis" (HybridConfig was removed from zenjpeg).
    "hybrid",
];
const WEBP_KNOBS: &[&str] = &[
    "method",
    "segments",
    "sns_strength",
    "filter_strength",
    "partition_limit",
    "multi_pass_stats",
    "smooth_segment_map",
    "sharp_yuv",
];
const AOM_KNOBS: &[&str] = &["backend", "speed", "bd", "chroma"];
const AVIF_KNOBS: &[&str] = &[
    "speed",
    "lossless",
    // AV1 encoder backend: "zenravif" (default) | "svt-rs" (zenavif's
    // Av1Backend::SvtRs; needs the `avif-svt` feature, else a loud error —
    // never a silent fallback to zenravif, which would mislabel the cell).
    "backend",
    // Chroma subsampling: "420" | "444" (string or JSON number). Absent = the
    // backend's own default -- zenravif 4:4:4, svt-rs and aom-rs 4:2:0 -- so
    // every cell declared before this knob existed keeps its exact identity.
    // Wired 2026-09-04 to close the (backend x chroma) confound in
    // `benchmarks/avif_backend_selection_2026-09-03.md` Q2/§4.1.
    "chroma",
    "partition_range",
    "lrf",
    "fast_deblock",
    // Per-plane chroma delta-q `[u, v]` (svt-rs only; zenavif
    // `SvtParams::chroma_q` -> zenav1-svt `ChromaQOverride`).
    "chroma_q",
];
const JXL_KNOBS: &[&str] = &[
    "distance",
    "noise",
    "effort",
    "denoise",
    "gaborish",
    "patches",
    "pixel_domain_loss",
    "error_diffusion",
    "lf_frame",
    "lz77",
    "butteraugli_iters",
    "zensim_iters",
    "ssim2_iters",
    "force_strategy",
    "max_strategy_size",
    "progressive",
];

// zengif / zentiff are wired for plan-driven sweeps only (`--plan`),
// where cells come from the codec's own planner; they have no JSON
// `--knob-grid` vocabulary, so their recognized-knob set is empty and
// the JSON `encode()` dispatch routes them to a plan-only error.
// JPEG AI: `model_id` (0..=3, the trained rate point) and
// `beta_displacement_log` `[luma, chroma]` (each in the encoder's
// -1069..=702, lower = coarser) — the per-component quantizer shift.
const JPEGAI_KNOBS: &[&str] = &["model_id", "beta_displacement_log"];
const GIF_KNOBS: &[&str] = &[];
const TIFF_KNOBS: &[&str] = &[];

impl CodecKind {
    /// The set of knob names this codec recognizes.
    fn recognized_knobs(self) -> &'static [&'static str] {
        match self {
            CodecKind::Zenpng => PNG_KNOBS,
            CodecKind::Zenjpeg => JPEG_KNOBS,
            CodecKind::Zenwebp => WEBP_KNOBS,
            CodecKind::Zenavif => AVIF_KNOBS,
            CodecKind::Zenjxl => JXL_KNOBS,
            CodecKind::Zengif => GIF_KNOBS,
            CodecKind::Zentiff => TIFF_KNOBS,
            CodecKind::Zenjpegai => JPEGAI_KNOBS,
        }
    }
}

/// Reject any knob the codec does not recognize. An unknown knob is a hard
/// error rather than a silent no-op so a typo or an unsupported axis can
/// never masquerade as the encoder default in the output parquet.
fn reject_unknown_knobs(
    codec: CodecKind,
    knobs: &Map<String, Value>,
) -> Result<(), Box<dyn Error>> {
    let allowed = if codec == CodecKind::Zenavif
        && knobs.get("backend").and_then(Value::as_str) == Some("aom-rs")
    {
        AOM_KNOBS
    } else {
        codec.recognized_knobs()
    };
    for key in knobs.keys() {
        if !allowed.contains(&key.as_str()) {
            let mut names: Vec<&str> = allowed.to_vec();
            names.sort_unstable();
            return Err(format!(
                "unknown {} knob {key:?}; recognized knobs: {}",
                codec.name(),
                names.join(", ")
            )
            .into());
        }
    }
    Ok(())
}

/// Encode `source` with `codec`, quality `q`, and knob assignment `knobs`.
/// Errors propagate as `Box<dyn Error>` so the sweep runner can record a
/// per-cell failure without halting the rest of the grid.
pub fn encode(
    codec: CodecKind,
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    reject_unknown_knobs(codec, knobs)?;
    match codec {
        CodecKind::Zenpng => encode_png(source, q, knobs),
        CodecKind::Zenjpeg => encode_jpeg(source, q, knobs),
        CodecKind::Zenwebp => encode_webp(source, q, knobs),
        CodecKind::Zenavif => encode_avif(source, q, knobs),
        CodecKind::Zenjxl => encode_jxl(source, q, knobs),
        CodecKind::Zenjpegai => encode_jpegai(source, q, knobs),
        // gif/tiff are plan-only: their cells come from the codec's own
        // sweep planner (`--plan`), never from a `--knob-grid` product.
        CodecKind::Zengif | CodecKind::Zentiff => Err(format!(
            "{} sweeps are plan-only: use --plan rd_core|modes_full|scalar_dense \
             (no --knob-grid vocabulary is defined for {})",
            codec.name(),
            codec.name()
        )
        .into()),
    }
}

// ── zenpng ──────────────────────────────────────────────────────────────

#[cfg(all(feature = "sweep", feature = "png"))]
fn encode_png(
    source: &Rgb8Image,
    _q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    use enough::Unstoppable;
    use imgref::ImgRef;
    use zenpng::{Compression, EncodeConfig};

    // PNG is lossless — `q` is ignored. For lossy-ish behaviour, use the
    // `near_lossless_bits` knob (rounds N LSBs per sample, 0..=4).

    let mut cfg = EncodeConfig::default();

    // Compression: accepts a numeric effort (0..=200) or one of the named
    // presets. Numeric form is preferred for sweep grids since it's
    // continuous; the preset strings are accepted for grid readability.
    if let Some(v) = knobs.get("compression") {
        let comp = match v {
            Value::Number(n) => Compression::Effort(n.as_u64().unwrap_or(13).min(200) as u32),
            Value::String(s) => match s.as_str() {
                "none" => Compression::None,
                "fastest" => Compression::Fastest,
                "turbo" => Compression::Turbo,
                "fast" => Compression::Fast,
                "balanced" => Compression::Balanced,
                "thorough" => Compression::Thorough,
                "high" => Compression::High,
                "aggressive" => Compression::Aggressive,
                "intense" => Compression::Intense,
                "crush" => Compression::Crush,
                "maniac" => Compression::Maniac,
                "brag" => Compression::Brag,
                "minutes" => Compression::Minutes,
                other => {
                    return Err(format!(
                        "zenpng compression must be a 0..=200 effort or one of \
                         none|fastest|turbo|fast|balanced|thorough|high|aggressive|\
                         intense|crush|maniac|brag|minutes; got {other:?}"
                    )
                    .into());
                }
            },
            _ => {
                return Err(
                    "zenpng compression must be a number (0..=200) or preset string".into(),
                );
            }
        };
        cfg = cfg.with_compression(comp);
    }

    if let Some(b) = knobs.get("near_lossless_bits").and_then(Value::as_u64) {
        cfg = cfg.with_near_lossless_bits(b.min(4) as u8);
    }
    if let Some(b) = knobs.get("parallel").and_then(Value::as_bool) {
        cfg = cfg.with_parallel(b);
    }
    if let Some(t) = knobs.get("max_threads").and_then(Value::as_u64) {
        cfg.max_threads = t as usize;
    }

    // Build an ImgRef<Rgb<u8>> over the source buffer without copying.
    let pixels: &[rgb::Rgb<u8>] = bytemuck_cast_rgb(&source.pixels);
    let img = ImgRef::new(pixels, source.width as usize, source.height as usize);

    // Optional palette/quantize knob: "iq{N}" = imagequant, "zq{N}" =
    // zenquant, N = max colors (2..=256). Present → indexed (palette) PNG;
    // absent → truecolor lossless. This is the one lossy PNG axis.
    let quantize = match knobs.get("quantize") {
        None => None,
        Some(Value::String(s)) => Some(parse_png_quantize(s)?),
        Some(_) => {
            return Err("zenpng quantize must be a string like \"iq256\" or \"zq64\"".into());
        }
    };

    let start = Instant::now();
    let bytes = match quantize {
        None => zenpng::encode_rgb8(img, None, &cfg, &Unstoppable, &Unstoppable)
            .map_err(|e| format!("zenpng encode failed: {e}"))?,
        Some((backend, max_colors)) => {
            use rgb::Rgba;
            // Widen RGB → RGBA (opaque) for the indexed encoder.
            let rgba: Vec<Rgba<u8>> = img
                .pixels()
                .map(|p| Rgba::new(p.r, p.g, p.b, 255u8))
                .collect();
            let rgba_img = ImgRef::new(&rgba, img.width(), img.height());
            let quantizer: Box<dyn zenpng::Quantizer> = match backend {
                PngQuantBackend::Imagequant => {
                    Box::new(zenpng::ImagequantQuantizer::default().with_max_colors(max_colors))
                }
                PngQuantBackend::Zenquant => {
                    Box::new(zenpng::ZenquantQuantizer::new().with_max_colors(max_colors))
                }
            };
            zenpng::encode_indexed(
                rgba_img,
                &cfg,
                &*quantizer,
                None,
                &Unstoppable,
                &Unstoppable,
            )
            .map_err(|e| format!("zenpng indexed encode failed: {e}"))?
        }
    };
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(EncodedCell { bytes, encode_ms })
}

/// Palette backend selected by the `quantize` knob.
#[cfg(all(feature = "sweep", feature = "png"))]
#[derive(Clone, Copy)]
enum PngQuantBackend {
    Imagequant,
    Zenquant,
}

/// Parse a `quantize` knob value (`"iq{N}"` / `"zq{N}"`, N = 2..=256) into
/// a (backend, max_colors) pair. Mirrors `zenpng::sweep`'s cell-id grammar.
#[cfg(all(feature = "sweep", feature = "png"))]
fn parse_png_quantize(s: &str) -> Result<(PngQuantBackend, u16), Box<dyn Error>> {
    let (backend, n) = if let Some(n) = s.strip_prefix("iq") {
        (PngQuantBackend::Imagequant, n)
    } else if let Some(n) = s.strip_prefix("zq") {
        (PngQuantBackend::Zenquant, n)
    } else {
        return Err(format!(
            "zenpng quantize must start with `iq` (imagequant) or `zq` (zenquant); got {s:?}"
        )
        .into());
    };
    let max_colors: u16 = n
        .parse()
        .map_err(|e| format!("zenpng quantize color count in {s:?}: {e}"))?;
    if !(2..=256).contains(&max_colors) {
        return Err(format!("zenpng quantize colors {max_colors} out of range 2..=256").into());
    }
    Ok((backend, max_colors))
}

#[cfg(not(all(feature = "sweep", feature = "png")))]
fn encode_png(
    _source: &Rgb8Image,
    _q: f64,
    _knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    Err("zenpng encode is disabled (rebuild with `--features sweep,png`)".into())
}

// ── zenjpeg ─────────────────────────────────────────────────────────────

/// Parse the `"trellis"` knob: `true` → `TrellisConfig::default()`;
/// an object overrides individual fields on top of the default
/// (`lambda1`, `lambda2`, `dc`, `delta_dc_weight`, `speed`
/// ("thorough" | "adaptive" | integer level 0..=10), and the AQ-coupling
/// group `coupling_scale` / `coupling_exponent` / `coupling_threshold` /
/// `coupling_max_adjustment` / `coupling_chroma_mul`). A nonzero
/// `coupling_scale` is the old "hybrid" coupling; zenjpeg's curated
/// sweep steps clamp it via `coupling_max_adjustment` (unclamped
/// coupling is a validated quality-destruction mode on high-AQ content).
/// A two-element JSON array of numbers, e.g. `[1.0, 2.5]`.
#[cfg(all(feature = "sweep", feature = "jpeg"))]
fn parse_f64_pair(v: &Value, name: &str) -> Result<[f64; 2], Box<dyn Error>> {
    match v.as_array().map(Vec::as_slice) {
        Some([a, b]) => match (a.as_f64(), b.as_f64()) {
            (Some(a), Some(b)) if a.is_finite() && b.is_finite() => Ok([a, b]),
            _ => Err(format!("zenjpeg {name} entries must be finite numbers; got {v}").into()),
        },
        _ => Err(format!("zenjpeg {name} must be a two-element array; got {v}").into()),
    }
}

/// Which chroma coefficients a `plane_tables` cell coarsens.
#[cfg(all(feature = "sweep", feature = "jpeg"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChromaMask {
    /// Every coefficient.
    All,
    /// Low frequencies only: row + col <= 2 (zigzag positions 0..=5).
    Lf,
    /// High frequencies only: row + col > 2 (zigzag positions 6..=63).
    Hf,
}

/// The `plane_tables` knob: exact per-plane quantization tables for
/// decorrelated-plane research stimuli.
///
/// `{"m": [y, cb, cr], "chroma_mask": "all" | "lf" | "hf"}` (mask optional,
/// default `"all"`). Each plane's table is the JPEG Annex K base matrix
/// (luma for Y, chroma for Cb and Cr) times its multiplier `m`, rounded and
/// clamped to 1..=32767, written verbatim (`ScalingParams::Exact`, 16-bit
/// DQT allowed). `m = 0` is the all-ones (finest) table: the plane is left
/// as close to lossless as JPEG allows. With a mask, chroma coefficients
/// outside it use step 1. Quality `q` does not move the tables (they are
/// exact); the knob tuple is the cell's quantization identity.
#[cfg(all(feature = "sweep", feature = "jpeg"))]
#[derive(Clone, Copy, Debug, PartialEq)]
struct PlaneTables {
    m: [f64; 3],
    mask: ChromaMask,
}

#[cfg(all(feature = "sweep", feature = "jpeg"))]
impl PlaneTables {
    /// Largest multiplier accepted: Annex K's biggest base entry (121) times
    /// this stays under the 16-bit DQT ceiling, so no entry clamps.
    const MAX_M: f64 = 256.0;

    fn from_knob(v: &Value) -> Result<Self, Box<dyn Error>> {
        let obj = v
            .as_object()
            .ok_or_else(|| format!("zenjpeg plane_tables must be an object; got {v}"))?;
        for k in obj.keys() {
            if k != "m" && k != "chroma_mask" {
                return Err(format!(
                    "zenjpeg plane_tables: unknown field {k:?} (expected m, chroma_mask)"
                )
                .into());
            }
        }
        let m = match obj.get("m").and_then(Value::as_array).map(Vec::as_slice) {
            Some([y, cb, cr]) => {
                let mut out = [0f64; 3];
                for (o, x) in out.iter_mut().zip([y, cb, cr]) {
                    let f = x
                        .as_f64()
                        .filter(|f| f.is_finite() && (0.0..=Self::MAX_M).contains(f))
                        .ok_or_else(|| {
                            format!(
                                "zenjpeg plane_tables.m entries must be numbers in 0..={}; \
                                 got {x}",
                                Self::MAX_M
                            )
                        })?;
                    *o = f;
                }
                out
            }
            _ => {
                return Err(format!(
                    "zenjpeg plane_tables.m must be [y, cb, cr]; got {:?}",
                    obj.get("m")
                )
                .into());
            }
        };
        let mask = match obj.get("chroma_mask").map(|x| x.as_str()) {
            None | Some(Some("all")) => ChromaMask::All,
            Some(Some("lf")) => ChromaMask::Lf,
            Some(Some("hf")) => ChromaMask::Hf,
            Some(other) => {
                return Err(format!(
                    "zenjpeg plane_tables.chroma_mask must be all|lf|hf; got {other:?}"
                )
                .into());
            }
        };
        Ok(Self { m, mask })
    }

    fn build(&self) -> Box<zenjpeg::encode::tuning::EncodingTables> {
        use zenjpeg::encoder::{MozjpegTables, QuantTablePreset};
        // Quality 50 is libjpeg's 100% scale: the Annex K matrices verbatim.
        let mut t = MozjpegTables::generate_ex(50, QuantTablePreset::JpegAnnexK, false);
        let planes = [&mut t.quant.c0, &mut t.quant.c1, &mut t.quant.c2];
        for (ci, plane) in planes.into_iter().enumerate() {
            let m = self.m[ci];
            for (i, q) in plane.iter_mut().enumerate() {
                // Row-major coefficient order (zenjpeg `EncodingTables`).
                let (row, col) = (i / 8, i % 8);
                let in_mask = ci == 0
                    || match self.mask {
                        ChromaMask::All => true,
                        ChromaMask::Lf => row + col <= 2,
                        ChromaMask::Hf => row + col > 2,
                    };
                *q = if m == 0.0 || !in_mask {
                    1.0
                } else {
                    (f64::from(*q) * m).round().clamp(1.0, 32767.0) as f32
                };
            }
        }
        t
    }
}

#[cfg(all(feature = "sweep", feature = "jpeg"))]
fn parse_trellis_knob(
    v: &Value,
) -> Result<zenjpeg::encode::trellis::TrellisConfig, Box<dyn Error>> {
    use zenjpeg::encode::trellis::{AqCoupling, TrellisConfig, TrellisSpeedMode};
    let mut t = TrellisConfig::default();
    match v {
        Value::Bool(true) => Ok(t),
        Value::Bool(false) => {
            t.enabled = false;
            Ok(t)
        }
        Value::Object(o) => {
            if let Some(x) = o.get("lambda1").and_then(Value::as_f64) {
                t.lambda_log_scale1 = x as f32;
            }
            if let Some(x) = o.get("lambda2").and_then(Value::as_f64) {
                t.lambda_log_scale2 = x as f32;
            }
            if let Some(b) = o.get("dc").and_then(Value::as_bool) {
                t.dc_enabled = b;
            }
            if let Some(x) = o.get("delta_dc_weight").and_then(Value::as_f64) {
                t.delta_dc_weight = x as f32;
            }
            match o.get("speed") {
                None => {}
                Some(Value::String(s)) => {
                    t.speed_mode = match s.as_str() {
                        "thorough" => TrellisSpeedMode::Thorough,
                        "adaptive" => TrellisSpeedMode::Adaptive,
                        other => {
                            return Err(format!(
                                "zenjpeg trellis.speed must be thorough|adaptive|0..=10; \
                                 got {other:?}"
                            )
                            .into());
                        }
                    };
                }
                Some(Value::Number(n)) => {
                    let level = n
                        .as_u64()
                        .ok_or("zenjpeg trellis.speed level must be an integer 0..=10")?;
                    t.speed_mode = TrellisSpeedMode::Level(level.min(10) as u8);
                }
                Some(other) => {
                    return Err(format!(
                        "zenjpeg trellis.speed must be thorough|adaptive|0..=10; got {other}"
                    )
                    .into());
                }
            }
            let mut coupling = AqCoupling::OFF;
            if let Some(x) = o.get("coupling_scale").and_then(Value::as_f64) {
                coupling.scale = x as f32;
            }
            if let Some(x) = o.get("coupling_exponent").and_then(Value::as_f64) {
                coupling.exponent = x as f32;
            }
            if let Some(x) = o.get("coupling_threshold").and_then(Value::as_f64) {
                coupling.threshold = x as f32;
            }
            if let Some(x) = o.get("coupling_max_adjustment").and_then(Value::as_f64) {
                coupling.max_adjustment = x as f32;
            }
            if let Some(x) = o.get("coupling_chroma_mul").and_then(Value::as_f64) {
                coupling.chroma_mul = x as f32;
            }
            t.aq_coupling = coupling;
            Ok(t)
        }
        other => Err(format!("zenjpeg trellis must be a bool or an object; got {other}").into()),
    }
}

/// JPEG AI encode through a process-wide `zenjpegai::Encoder` (it caches
/// loaded checkpoints per `(model, operating point)`). `q` is ignored.
#[cfg(all(feature = "sweep", feature = "jpegai"))]
fn encode_jpegai(
    source: &Rgb8Image,
    _q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    static ENC: std::sync::OnceLock<zenjpegai::Encoder> = std::sync::OnceLock::new();
    let mut params = zenjpegai::EncodeParams::default();
    if let Some(v) = knobs.get("model_id") {
        let m = v
            .as_u64()
            .filter(|m| *m <= 3)
            .ok_or_else(|| format!("zenjpegai model_id must be an integer in 0..=3; got {v}"))?;
        params.model_id = m as u8;
    }
    if let Some(v) = knobs.get("beta_displacement_log") {
        let (lo, hi) = zenjpegai::encoder::BDL_RANGE;
        let range = i64::from(lo)..=i64::from(hi);
        let pair = match v.as_array().map(Vec::as_slice) {
            Some([a, b]) => (a.as_i64(), b.as_i64()),
            _ => (None, None),
        };
        match pair {
            (Some(a), Some(b)) if range.contains(&a) && range.contains(&b) => {
                params.beta_displacement_log = [a as i32, b as i32];
            }
            _ => {
                return Err(format!(
                    "zenjpegai beta_displacement_log must be [luma, chroma] integers in \
                     {lo}..={hi}; got {v}"
                )
                .into());
            }
        }
    }
    let dir = crate::decode::jpegai_models_dir()?;
    let enc = ENC.get_or_init(|| zenjpegai::Encoder::new(dir));
    let img = zenjpegai::RgbImage {
        width: source.width as usize,
        height: source.height as usize,
        bit_depth: 8,
        data: source.pixels.iter().map(|&b| u16::from(b)).collect(),
    };
    let start = Instant::now();
    let bytes = enc
        .encode(img, params)
        .map_err(|e| format!("zenjpegai encode failed: {e}"))?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(EncodedCell { bytes, encode_ms })
}

#[cfg(not(all(feature = "sweep", feature = "jpegai")))]
fn encode_jpegai(
    _source: &Rgb8Image,
    _q: f64,
    _knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    Err("zenjpegai encode needs `--features sweep,jpegai` (and ZENJPEGAI_MODELS)".into())
}

#[cfg(all(feature = "sweep", feature = "jpeg"))]
fn encode_jpeg(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    use zencodec::encode::{EncodeJob as _, Encoder as _, EncoderConfig as _};
    use zenjpeg::JpegEncoderConfig;
    use zenjpeg::encode::encoder_types::QuantTableSource;
    use zenjpeg::encoder::{
        ChromaSubsampling, ColorMode, DownsamplingMethod, EncoderConfig as ZenEncoderConfig,
        HuffmanStrategy, InternalParams, OptimizationPreset, PixelLayout as ZenPixelLayout,
        ProgressiveScanMode, TinyFileMode, XybSubsampling,
    };
    use zenpixels::{PixelDescriptor, PixelSlice};

    // Quality flows through the cross-codec generic scale so the sweep
    // grid produces comparable-looking output across zen codecs.
    let mut cfg = JpegEncoderConfig::new().with_generic_quality(q as f32);

    // ── Public builders (applied first; internal params can override). ──

    // Subsampling — accept the four ratio strings zenjpeg supports.
    if let Some(s) = knobs.get("subsampling").and_then(Value::as_str) {
        let sub = match s {
            "444" | "4:4:4" => ChromaSubsampling::None,
            "422" | "4:2:2" => ChromaSubsampling::HalfHorizontal,
            "420" | "4:2:0" => ChromaSubsampling::Quarter,
            "440" | "4:4:0" => ChromaSubsampling::HalfVertical,
            other => {
                return Err(format!(
                    "zenjpeg subsampling must be one of 444|422|420|440; got {other:?}"
                )
                .into());
            }
        };
        cfg = cfg.with_subsampling(sub);
    }

    if let Some(b) = knobs.get("progressive").and_then(Value::as_bool) {
        cfg = cfg.with_progressive(b);
    }
    if let Some(b) = knobs.get("sharp_yuv").and_then(Value::as_bool) {
        cfg = cfg.with_sharp_yuv(b);
    }
    if let Some(e) = knobs.get("effort").and_then(Value::as_u64) {
        // zenjpeg's `with_effort_range(0, 2)` clamps internally, but we
        // mirror the pattern used by the other codecs and apply the
        // clamp here for clarity in the sweep grid.
        cfg = cfg.with_generic_effort(e.min(2) as i32);
    }

    // ── Expert knobs (InternalParams). Build only when at least one is
    // present, so the default codepath is exercised as-is when absent.

    let mut params = InternalParams::default();
    let mut any_internal = false;

    if let Some(b) = knobs.get("optimize_huffman").and_then(Value::as_bool) {
        params.optimize_huffman = Some(b);
        any_internal = true;
    }
    if let Some(b) = knobs.get("aq_enabled").and_then(Value::as_bool) {
        params.aq_enabled = Some(b);
        any_internal = true;
    }
    if let Some(b) = knobs.get("deringing").and_then(Value::as_bool) {
        params.deringing = Some(b);
        any_internal = true;
    }
    #[cfg(feature = "sweep")]
    if let Some(b) = knobs.get("auto_optimize").and_then(Value::as_bool) {
        // Trellis feature is a hard transitive enable in
        // zenmetrics-cli's sweep feature, so this field exists.
        params.auto_optimize = Some(b);
        any_internal = true;
    }
    if let Some(s) = knobs.get("chroma_distance_scale").and_then(Value::as_f64) {
        params.chroma_distance_scale = Some(s as f32);
        any_internal = true;
    }
    if let Some(s) = knobs.get("pre_blur").and_then(Value::as_f64) {
        params.pre_blur = Some(s as f32);
        any_internal = true;
    }
    if let Some(s) = knobs.get("quant_source").and_then(Value::as_str) {
        let qs = match s {
            "jpegli" => QuantTableSource::Jpegli,
            "mozjpeg_default" | "mozjpeg" => QuantTableSource::MozjpegDefault,
            other => {
                return Err(format!(
                    "zenjpeg quant_source must be \"jpegli\" or \"mozjpeg_default\"; got {other:?}"
                )
                .into());
            }
        };
        params.quant_source = Some(qs);
        any_internal = true;
    }
    if let Some(s) = knobs.get("progressive_mode").and_then(Value::as_str) {
        let mode = match s {
            "baseline" => ProgressiveScanMode::Baseline,
            "progressive" => ProgressiveScanMode::Progressive,
            "progressive_mozjpeg" | "two_scan" | "mozjpeg" => {
                ProgressiveScanMode::ProgressiveMozjpeg
            }
            "progressive_search" | "search" => ProgressiveScanMode::ProgressiveSearch,
            "smallest" => ProgressiveScanMode::Smallest,
            "smallest_search" => ProgressiveScanMode::SmallestSearch,
            other => {
                return Err(format!(
                    "zenjpeg progressive_mode must be one of \
                     baseline|progressive|progressive_mozjpeg|progressive_search|\
                     smallest|smallest_search; got {other:?}"
                )
                .into());
            }
        };
        params.progressive = Some(mode);
        any_internal = true;
    }
    if let Some(s) = knobs.get("huffman").and_then(Value::as_str) {
        let h = match s {
            "optimize" => HuffmanStrategy::Optimize,
            "fixed" => HuffmanStrategy::Fixed,
            "fixed_annex_k" | "annex_k" => HuffmanStrategy::FixedAnnexK,
            other => {
                return Err(format!(
                    "zenjpeg huffman must be one of optimize|fixed|fixed_annex_k; \
                     got {other:?}"
                )
                .into());
            }
        };
        params.huffman = Some(h);
        any_internal = true;
    }
    if let Some(s) = knobs.get("tiny_file_mode").and_then(Value::as_str) {
        let m = match s {
            "auto" => TinyFileMode::Auto,
            "off" => TinyFileMode::Off,
            "force" => TinyFileMode::Force,
            other => {
                return Err(format!(
                    "zenjpeg tiny_file_mode must be one of auto|off|force; got {other:?}"
                )
                .into());
            }
        };
        params.tiny_file_mode = Some(m);
        any_internal = true;
    }
    if let Some(s) = knobs.get("downsampling_method").and_then(Value::as_str) {
        let m = match s {
            "box" => DownsamplingMethod::Box,
            "gamma_aware" => DownsamplingMethod::GammaAware,
            "gamma_aware_iterative" | "iterative" => DownsamplingMethod::GammaAwareIterative,
            other => {
                return Err(format!(
                    "zenjpeg downsampling_method must be one of \
                     box|gamma_aware|gamma_aware_iterative; got {other:?}"
                )
                .into());
            }
        };
        params.downsampling_method = Some(m);
        any_internal = true;
    }
    if let Some(n) = knobs.get("restart_mcu_rows").and_then(Value::as_u64) {
        params.restart_mcu_rows = Some(n.min(u16::MAX as u64) as u16);
        any_internal = true;
    }
    if let Some(v) = knobs.get("chroma_quality") {
        match v {
            Value::Null => {
                // explicit null → clear override (revert to luma quality)
                params.chroma_quality = Some(None);
                any_internal = true;
            }
            Value::Number(n) => {
                if let Some(q) = n.as_u64() {
                    params.chroma_quality = Some(Some(q.min(100) as u8));
                    any_internal = true;
                }
            }
            _ => {}
        }
    }
    if let Some(s) = knobs.get("optimization").and_then(Value::as_str) {
        let preset = match s {
            "jpegli_baseline" => OptimizationPreset::JpegliBaseline,
            "jpegli_progressive" => OptimizationPreset::JpegliProgressive,
            #[cfg(feature = "sweep")]
            "mozjpeg_baseline" => OptimizationPreset::MozjpegBaseline,
            #[cfg(feature = "sweep")]
            "mozjpeg_progressive" => OptimizationPreset::MozjpegProgressive,
            #[cfg(feature = "sweep")]
            "mozjpeg_max_compression" => OptimizationPreset::MozjpegMaxCompression,
            #[cfg(feature = "sweep")]
            "hybrid_baseline" => OptimizationPreset::HybridBaseline,
            #[cfg(feature = "sweep")]
            "hybrid_progressive" => OptimizationPreset::HybridProgressive,
            #[cfg(feature = "sweep")]
            "hybrid_max_compression" => OptimizationPreset::HybridMaxCompression,
            other => {
                return Err(format!(
                    "zenjpeg optimization must be one of \
                     jpegli_baseline|jpegli_progressive|mozjpeg_baseline|\
                     mozjpeg_progressive|mozjpeg_max_compression|\
                     hybrid_baseline|hybrid_progressive|hybrid_max_compression; \
                     got {other:?}"
                )
                .into());
            }
        };
        params.optimization = Some(preset);
        any_internal = true;
    }
    // `"trellis"` replaces the removed `"hybrid"` knob: zenjpeg merged
    // hybrid into `TrellisConfig` (AQ-coupled lambda lives in
    // `aq_coupling`; `scale == 0` is the classic standalone trellis).
    if let Some(v) = knobs.get("trellis") {
        params.trellis = Some(parse_trellis_knob(v)?);
        any_internal = true;
    }
    if knobs.contains_key("hybrid") {
        return Err("zenjpeg knob \"hybrid\" was removed along with zenjpeg's \
             HybridConfig; use \"trellis\" (true, or an object with lambda1/\
             lambda2/dc/delta_dc_weight/speed/coupling_scale/coupling_exponent/\
             coupling_threshold/coupling_max_adjustment/coupling_chroma_mul — \
             coupling_scale != 0 is the old hybrid coupling). Plan-driven \
             sweeps (--plan) cover the curated trellis/coupling steps."
            .into());
    }

    // ── Per-plane quantization (research stimuli) ───────────────────────
    // Two mutually exclusive table policies, each refusing the other
    // table-selection knobs so a cell can never carry two contradictory
    // policies in its label while encoding only one of them.
    let table_knobs = ["chroma_distance_scale", "quant_source", "chroma_quality"];
    if let Some(v) = knobs.get("chroma_distance_scales") {
        if knobs.contains_key("plane_tables") || table_knobs.iter().any(|k| knobs.contains_key(*k))
        {
            return Err(
                "zenjpeg chroma_distance_scales conflicts with plane_tables / \
                 chroma_distance_scale / quant_source / chroma_quality: declare one table \
                 policy per cell"
                    .into(),
            );
        }
        let [cb, cr] = parse_f64_pair(v, "chroma_distance_scales")?;
        // zenjpeg clamps to [0.1, 5.0] silently; refuse instead so the cell
        // label is the value actually encoded.
        for x in [cb, cr] {
            if !(0.1..=5.0).contains(&x) {
                return Err(format!(
                    "zenjpeg chroma_distance_scales entries must be in 0.1..=5.0 \
                     (zenjpeg would clamp silently); got [{cb}, {cr}]"
                )
                .into());
            }
        }
        // [Cb, Cr] in YCbCr, [X, B] in XYB (zenjpeg plan.rs resolve_quality).
        params.quant_table_config = Some(zenjpeg::encoder::QuantTableConfig::Jpegli {
            chroma_distance_scales: [cb as f32, cr as f32],
        });
        any_internal = true;
    }
    if let Some(v) = knobs.get("plane_tables") {
        if table_knobs.iter().any(|k| knobs.contains_key(*k)) {
            return Err(
                "zenjpeg plane_tables conflicts with chroma_distance_scale / \
                 quant_source / chroma_quality: declare one table policy per cell"
                    .into(),
            );
        }
        if knobs.get("xyb").and_then(Value::as_bool) == Some(true) {
            return Err("zenjpeg plane_tables is YCbCr-only (Annex K shapes); use \
                 chroma_distance_scales for per-channel XYB control"
                .into());
        }
        let spec = PlaneTables::from_knob(v)?;
        params.quant_table_config = Some(zenjpeg::encoder::QuantTableConfig::Custom(spec.build()));
        params.allow_16bit_quant_tables = Some(true);
        any_internal = true;
    }
    if let Some(b) = knobs
        .get("allow_16bit_quant_tables")
        .and_then(Value::as_bool)
    {
        if knobs.contains_key("plane_tables") && !b {
            return Err(
                "zenjpeg plane_tables needs 16-bit quant tables (steps above 255); \
                 allow_16bit_quant_tables=false contradicts it"
                    .into(),
            );
        }
        params.allow_16bit_quant_tables = Some(b);
        any_internal = true;
    }

    // ── XYB color mode ──────────────────────────────────────────────────
    // XYB is a distinct color path. We do NOT flip a flag on a fresh config:
    // we reuse `cfg` (which already carries the wrapper's generic-quality
    // mapping — the SAME `Quality::ApproxJpegli(calibrated_jpeg_quality(q))`
    // / `Quality::Zq(q)` the YCbCr cells get — plus progressive / sharp_yuv /
    // effort) and switch only the color mode to XYB via the public builder.
    // That keeps an XYB cell on the exact same quality scale as the YCbCr
    // cells in this sweep. `allow_16bit_quant_tables(false)` matches
    // `EncoderConfig::xyb`'s default (XYB forces SOF1 separately for the DC
    // categories; 16-bit DQT buys nothing). The luma `subsampling` knob does
    // not apply — XYB subsampling is the B-channel `xyb_subsampling` — and
    // `effort` is already folded into `cfg` by the wrapper builder above.
    if knobs.get("xyb").and_then(Value::as_bool) == Some(true) {
        let b_sub = match knobs.get("xyb_subsampling").and_then(Value::as_str) {
            None | Some("bquarter") | Some("b_quarter") | Some("quarter") => {
                XybSubsampling::BQuarter
            }
            Some("full") => XybSubsampling::Full,
            Some(other) => {
                return Err(format!(
                    "zenjpeg xyb_subsampling must be bquarter|full; got {other:?}"
                )
                .into());
            }
        };
        let mut inner: ZenEncoderConfig = cfg.inner().clone();
        inner = inner
            .color_mode(ColorMode::Xyb { subsampling: b_sub })
            .allow_16bit_quant_tables(false);
        if any_internal {
            inner = inner.with_internal_params(params);
        }
        let start = Instant::now();
        let bytes = inner
            .encode_bytes(
                &source.pixels,
                source.width,
                source.height,
                ZenPixelLayout::Rgb8Srgb,
            )
            .map_err(|e| format!("zenjpeg xyb encode failed: {e}"))?;
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;
        return Ok(EncodedCell { bytes, encode_ms });
    }

    if any_internal {
        // `JpegEncoderConfig::encode` applies an effort-derived
        // `OptimizationPreset` at encode time, which clobbers fields like
        // `optimization`, `progressive`, `huffman`, `aq_enabled`,
        // `deringing`, and `quant_table_config`. To preserve every
        // expert knob the caller set, drop down to the inner
        // `EncoderConfig` and call `encode_bytes` directly. The 4 public
        // wrapper knobs (subsampling / progressive / sharp_yuv / effort)
        // were already mirrored into `cfg.inner()` by the wrapper's
        // builder methods, so we clone that as the starting point.
        let mut inner: ZenEncoderConfig = cfg.inner().clone();
        inner = inner.with_internal_params(params);

        let start = Instant::now();
        let bytes = inner
            .encode_bytes(
                &source.pixels,
                source.width,
                source.height,
                ZenPixelLayout::Rgb8Srgb,
            )
            .map_err(|e| format!("zenjpeg expert encode failed: {e}"))?;
        let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

        return Ok(EncodedCell { bytes, encode_ms });
    }

    let stride = (source.width as usize) * 3;
    let slice = PixelSlice::new(
        &source.pixels,
        source.width,
        source.height,
        stride,
        PixelDescriptor::RGB8_SRGB,
    )
    .map_err(|e| format!("zenjpeg: pixel slice construction failed: {e}"))?;

    let start = Instant::now();
    let encoder = cfg
        .job()
        .encoder()
        .map_err(|e| format!("zenjpeg encoder construction failed: {e}"))?;
    let output = encoder
        .encode(slice)
        .map_err(|e| format!("zenjpeg encode failed: {e}"))?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(EncodedCell {
        bytes: output.into_vec(),
        encode_ms,
    })
}

#[cfg(not(all(feature = "sweep", feature = "jpeg")))]
fn encode_jpeg(
    _source: &Rgb8Image,
    _q: f64,
    _knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    Err("zenjpeg encode is disabled (rebuild with `--features sweep,jpeg`)".into())
}

// ── zenwebp ─────────────────────────────────────────────────────────────

#[cfg(all(feature = "sweep", feature = "webp"))]
fn encode_webp(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    use zenwebp::{EncodeRequest, EncoderConfig, LossyConfig, PixelLayout};

    let lossless = knobs
        .get("lossless")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let cfg = if lossless {
        EncoderConfig::new_lossless().with_quality(q as f32)
    } else {
        let mut lossy = LossyConfig::new().with_quality(q as f32);
        if let Some(m) = knobs.get("method").and_then(Value::as_u64) {
            lossy = lossy.with_method(m.min(6) as u8);
        }
        if let Some(s) = knobs.get("segments").and_then(Value::as_u64) {
            lossy = lossy.with_segments(s.clamp(1, 4) as u8);
        }
        if let Some(s) = knobs.get("sns_strength").and_then(Value::as_u64) {
            lossy = lossy.with_sns_strength(s.min(100) as u8);
        }
        if let Some(s) = knobs.get("filter_strength").and_then(Value::as_u64) {
            lossy = lossy.with_filter_strength(s.min(100) as u8);
        }
        // Expert knobs — only built when at least one is present, so the
        // default codepath is exercised as-is when all knobs are absent.
        #[cfg(feature = "sweep")]
        {
            let mut params = zenwebp::InternalParams::default();
            let mut any = false;
            if let Some(v) = knobs.get("partition_limit").and_then(Value::as_u64) {
                params.partition_limit = Some(v.min(100) as u8);
                any = true;
            }
            if let Some(v) = knobs.get("multi_pass_stats").and_then(Value::as_bool) {
                params.multi_pass_stats = Some(v);
                any = true;
            }
            if let Some(v) = knobs.get("smooth_segment_map").and_then(Value::as_bool) {
                params.smooth_segment_map = Some(v);
                any = true;
            }
            if let Some(v) = knobs.get("sharp_yuv").and_then(Value::as_str) {
                params.sharp_yuv = Some(match v {
                    "off" => zenwebp::SharpYuvSetting::Off,
                    "on" => zenwebp::SharpYuvSetting::On,
                    other => {
                        return Err(format!(
                            "zenwebp sharp_yuv must be \"off\" or \"on\"; got {other:?}"
                        )
                        .into());
                    }
                });
                any = true;
            }
            if any {
                lossy = lossy.with_internal_params(params);
            }
        }
        EncoderConfig::Lossy(lossy)
    };

    let start = Instant::now();
    let bytes = EncodeRequest::new(
        &cfg,
        &source.pixels,
        PixelLayout::Rgb8,
        source.width,
        source.height,
    )
    .encode()
    .map_err(|e| format!("zenwebp encode failed: {e}"))?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(EncodedCell { bytes, encode_ms })
}

#[cfg(not(all(feature = "sweep", feature = "webp")))]
fn encode_webp(
    _source: &Rgb8Image,
    _q: f64,
    _knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    Err("zenwebp encode is disabled (rebuild with `--features sweep`)".into())
}

// ── zenavif ─────────────────────────────────────────────────────────────

#[cfg(all(feature = "sweep", feature = "avif"))]
fn encode_avif(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    use imgref::ImgRef;

    // aom-rs is not a zenavif `EncoderConfig` backend at all — it is the
    // zenav1-aom port driven directly from here — so it dispatches before
    // any config is built.
    if knobs.get("backend").and_then(Value::as_str) == Some("aom-rs") {
        #[cfg(feature = "avif-aom")]
        {
            return encode_avif_aom_rs(source, q, knobs);
        }
        #[cfg(not(feature = "avif-aom"))]
        {
            return Err(
                "zenavif backend \"aom-rs\" requested but this build lacks the \
                        `avif-aom` feature (rebuild with `--features avif-aom`); refusing \
                        to fall back to zenravif and mislabel the cell"
                    .into(),
            );
        }
    }

    let cfg = avif_config_from_knobs(q, knobs)?;

    // Build an ImgRef<Rgb<u8>> over the source buffer without copying.
    let pixels: &[rgb::Rgb<u8>] = bytemuck_cast_rgb(&source.pixels);
    let img = ImgRef::new(pixels, source.width as usize, source.height as usize);

    let start = Instant::now();
    let encoded = zenavif::encode_rgb8(
        img,
        &cfg,
        almost_enough::StopToken::new(enough::Unstoppable),
    )
    .map_err(|e| format!("zenavif encode failed: {e}"))?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(EncodedCell {
        bytes: encoded.avif_file,
        encode_ms,
    })
}

// ── the AVIF chroma knob ────────────────────────────────────────────────

/// The chroma axis, wired 2026-09-04 to close the confound the backend table
/// found: **every** `brsdr`/zenrav1e cell shipped 4:4:4 and **every**
/// `brnat`/svt cell shipped 4:2:0, on 1,114 bitstreams with zero exceptions,
/// because [`avif_config_from_knobs`] pinned `Yuv420` for `backend=svt-rs` and
/// left zenravif on zenavif's `Yuv444` default with no knob to say otherwise
/// (`benchmarks/avif_backend_selection_2026-09-03.md` §4.1, Decision 1). The
/// cross-backend table was therefore a (backend × chroma) table.
///
/// Absent = the backend's own default, so **every cell declared before this
/// knob existed keeps its exact fingerprint**: zenavif hashes
/// `chroma_subsampling` into `zenavif::sweep::fingerprint`
/// (`zenavif/src/sweep.rs:2069`), and absent resolves to the same variant the
/// backend already pinned. Gated by `omitting_chroma_is_exactly_the_backend_default`.
#[cfg(all(feature = "sweep", feature = "avif"))]
fn avif_chroma_from_knobs(
    knobs: &Map<String, Value>,
) -> Result<Option<zenavif::EncodeChromaSubsampling>, Box<dyn Error>> {
    use zenavif::EncodeChromaSubsampling;

    let Some(v) = knobs.get("chroma") else {
        return Ok(None);
    };
    // Accept the string and the JSON-number spellings; both are unambiguous
    // and both resolve to the same `EncoderConfig`, hence the same cell
    // identity (`sweep::dedup`). Anything else is a hard error rather than a
    // silent default, per `reject_unknown_knobs`'s contract.
    let spelling = match v {
        Value::String(s) => s.clone(),
        Value::Number(n) => n.to_string(),
        other => {
            return Err(format!(
                "zenavif knob chroma={other} must be \"420\" or \"444\" (string or number)"
            )
            .into());
        }
    };
    match spelling.as_str() {
        "420" => Ok(Some(EncodeChromaSubsampling::Yuv420)),
        "444" => Ok(Some(EncodeChromaSubsampling::Yuv444)),
        other => Err(format!(
            "zenavif knob chroma={other:?} is not wired (supported: \"420\", \"444\"). \
             AV1 also has 4:2:2 and 4:0:0, but `zenavif::EncodeChromaSubsampling` names \
             only Yuv444 and Yuv420 (zenavif/src/encoder.rs:175, #[non_exhaustive]), so \
             there is no config to resolve them to"
        )
        .into()),
    }
}

/// Resolve a zenavif knob tuple into the exact [`zenavif::EncoderConfig`]
/// [`encode_avif`] encodes with.
///
/// Extracted so declare-time dedup (`crate::sweep::dedup`) resolves a knob
/// tuple through the SAME code the encoder runs, instead of a mirror that can
/// drift — the resolved-state discipline in `zenjpeg/docs/VARIANT_GENERATION.md`
/// §3. `backend=aom-rs` is not representable here (it is not a zenavif
/// backend); [`encode_avif`] dispatches it before calling this.
#[cfg(all(feature = "sweep", feature = "avif"))]
pub(crate) fn avif_config_from_knobs(
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<zenavif::EncoderConfig, Box<dyn Error>> {
    use zenavif::EncoderConfig;

    let mut cfg = EncoderConfig::new().quality(q as f32);
    if let Some(s) = knobs.get("speed").and_then(Value::as_u64) {
        cfg = cfg.speed(s.min(10) as u8);
    }
    // Resolved BEFORE the backend match so a backend that pins its own
    // subsampling refuses a conflicting request by name instead of silently
    // overwriting it. Silently overwriting is what produced the confound: the
    // cell would still carry `chroma=444` in its knob tuple and ship 4:2:0.
    let chroma = avif_chroma_from_knobs(knobs)?;
    match knobs.get("backend").and_then(Value::as_str) {
        None | Some("zenravif") => {
            // zenravif encodes both (`zenavif/src/encoder.rs:1283` maps each
            // variant onto `ravif::ChromaSubsampling`), and 4:4:4 is zenavif's
            // default -- which is why every zenravif cell declared before this
            // knob shipped 4:4:4.
            if let Some(c) = chroma {
                cfg = cfg.chroma_subsampling(c);
            }
        }
        Some("svt-rs") => {
            // Checked before the feature gate: "svt-rs is 4:2:0-only" is a
            // property of the backend, not of this build, so the grid is wrong
            // whether or not `avif-svt` is compiled in.
            if chroma == Some(zenavif::EncodeChromaSubsampling::Yuv444) {
                return Err(
                    "zenavif backend \"svt-rs\" encodes 4:2:0 only, so chroma=444 has no \
                     encode: zenavif refuses the pair on its own encode path \
                     (zenavif/src/encoder_svt_rs.rs:391 `reject_unsupported_config`, and \
                     `validation.rs:459`). Refusing rather than pinning 4:2:0 under a cell \
                     labelled 4:4:4 -- that mislabelling is the confound this knob exists \
                     to close (benchmarks/avif_backend_selection_2026-09-03.md §4.1). \
                     Declare chroma=420 for svt-rs, or backend=zenravif for 4:4:4"
                        .into(),
                );
            }
            #[cfg(feature = "avif-svt")]
            {
                // The svt-rs backend is a 4:2:0 still encoder (zenavif refuses
                // any other subsampling for it), so `chroma` is either absent
                // or 420 here -- both resolve to the pin below, which keeps
                // this backend's fingerprints byte-stable.
                cfg = cfg
                    .backend(zenavif::Av1Backend::Zenav1Svt)
                    .chroma_subsampling(zenavif::EncodeChromaSubsampling::Yuv420);
            }
            #[cfg(not(feature = "avif-svt"))]
            {
                return Err(
                    "zenavif backend \"svt-rs\" requested but this build lacks the \
                            `avif-svt` feature (rebuild with `--features avif-svt`); refusing \
                            to fall back to zenravif and mislabel the cell"
                        .into(),
                );
            }
        }
        Some("aom-rs") => {
            // Unreachable via `encode_avif` (it dispatches aom-rs first) and
            // via `dedup` (same). A loud error rather than a silent zenravif
            // config, which would mislabel the cell.
            return Err(
                "zenavif backend \"aom-rs\" has no EncoderConfig representation \
                        (it is the zenav1-aom port, driven directly); this is a caller bug"
                    .into(),
            );
        }
        Some(other) => {
            return Err(format!(
                "zenavif knob backend={other:?} is not wired (supported: \"zenravif\", \"svt-rs\", \"aom-rs\")"
            )
            .into());
        }
    }
    if let Some(b) = knobs.get("lossless").and_then(Value::as_bool) {
        cfg = cfg.with_lossless(b);
    }
    // Expert knobs.
    #[cfg(feature = "sweep")]
    {
        let mut params = zenavif::expert::InternalParams::default();
        let mut any = false;
        if let Some(arr) = knobs.get("partition_range").and_then(Value::as_array)
            && arr.len() == 2
        {
            let min = arr[0].as_u64().unwrap_or(0) as u8;
            let max = arr[1].as_u64().unwrap_or(0) as u8;
            params.partition_range = Some((min, max));
            any = true;
        }
        if let Some(v) = knobs
            .get("complex_prediction_modes")
            .and_then(Value::as_bool)
        {
            params.complex_prediction_modes = Some(v);
            any = true;
        }
        if let Some(v) = knobs.get("lrf").and_then(Value::as_bool) {
            params.lrf = Some(v);
            any = true;
        }
        if let Some(v) = knobs.get("fast_deblock").and_then(Value::as_bool) {
            params.fast_deblock = Some(v);
            any = true;
        }
        if any {
            cfg = cfg.with_internal_params(params);
        }
    }

    // Per-plane chroma delta-q `[u, v]` (qindex units, each -64..=63,
    // positive = coarser). svt-rs only: zenavif refuses it elsewhere, and we
    // refuse first so the message names the knob. Not silently clamped:
    // the label must be the value encoded.
    if let Some(v) = knobs.get("chroma_q") {
        if knobs.get("backend").and_then(Value::as_str) != Some("svt-rs") {
            return Err("zenavif chroma_q is implemented by backend=svt-rs only".into());
        }
        let pair = match v.as_array().map(Vec::as_slice) {
            Some([u, w]) => (u.as_i64(), w.as_i64()),
            _ => (None, None),
        };
        let (u, w) = match pair {
            (Some(u), Some(w)) if (-64..=63).contains(&u) && (-64..=63).contains(&w) => {
                (u as i8, w as i8)
            }
            _ => {
                return Err(format!(
                    "zenavif chroma_q must be [u, v] integers in -64..=63; got {v}"
                )
                .into());
            }
        };
        #[cfg(feature = "avif-svt")]
        {
            let mut p = zenavif::expert::SvtParams::default();
            p.chroma_q = Some((u, w));
            cfg = cfg.with_svt_params(p);
        }
        #[cfg(not(feature = "avif-svt"))]
        {
            let _ = (u, w);
            return Err("zenavif chroma_q needs the `avif-svt` feature".into());
        }
    }

    Ok(cfg)
}

#[cfg(not(all(feature = "sweep", feature = "avif")))]
fn encode_avif(
    _source: &Rgb8Image,
    _q: f64,
    _knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    Err("zenavif encode is disabled (rebuild with `--features sweep`)".into())
}

// ── zenavif backend "aom-rs": the zenav1-aom port, byte-verified per cell ──

/// SDR AVIF through the pure-Rust zenav1-aom ALLINTRA encoder (`avif-aom`).
///
/// Colour path: RGB8 -> BT.601 full-range YCbCr 4:2:0 via `zenyuv` (THE owner;
/// the same convention zenavif's svt-rs backend codes). Quality: `q` in 0..=100
/// maps to libaom `cq_level = round((100 - q) * 63 / 100)` clamped to 1..=63
/// (cq 0 = the lossless two-pass probe, out of the port's driver scope; recorded
/// as this arm's mapping, NOT zenravif's). Speed: knob `speed` = `--cpu-used`
/// 0..=9 (default 6, the avifenc default); every value inside the landed
/// byte-identity gates.
///
/// Every cell runs the port AND the pinned C oracle: the oracle stream is the
/// port's header-field bootstrap, and the port's frame OBU payload must equal
/// the oracle's byte-for-byte — a mismatch is a loud per-cell failure, never a
/// silently different AVIF. The emitted bytes are the PORT's payload spliced
/// into the oracle's OBU frame (sequence header + frame), temporal delimiters
/// dropped, muxed by zenavif-serialize.
/// THE aom-rs quality mediator: zenavif-convention `q` in 0..=100 mapped to
/// libaom's `--cq-level` 1..=63.
///
/// This is the single owner of the mapping — `encode_avif_aom_rs` calls it, and
/// so does the declare-time resolved-state dedup (`sweep::dedup`), so a knob
/// tuple's identity can never drift from what the encoder actually runs.
///
/// # It is not injective, and the collision is at the top of the dial
///
/// `q = 100` computes `cq_level = 0`, which the `.clamp(1, 63)` lifts to 1 —
/// the same level `q = 98` computes directly. So **q 98 and q 100 are one
/// encode** on this backend. MEASURED, not merely derived: the live AVIF
/// subsample sweep's ledger holds 7 aom-rs identical-`output_sha` groups (and
/// 21 svt-rs ones), every single one of them exactly `{98, 100}` at a fixed
/// speed — see zenmetrics
/// `benchmarks/avif_sweep_permutation_retrofit_2026-09-01.md` §3.
///
/// The clamp itself is deliberate and stays: `cq_level = 0` is libaom's
/// lossless quantizer, which is not what a caller asking for "quality 100" of
/// a lossy ladder means (the same reasoning as zenavif's
/// `quality_to_qp_gated`). Every other grid point in 0..=97 is distinct.
#[cfg(all(feature = "sweep", feature = "avif-aom"))]
pub(crate) fn aom_rs_cq_level(q: f64) -> i32 {
    (((100.0 - q) * 63.0 / 100.0).round() as i32).clamp(1, 63)
}

/// Promote an 8-bit sample to `bd` bits by BIT REPLICATION.
///
/// `(v << k) | (v >> (8 - k))` maps 255 to `(1 << bd) - 1` exactly, where a
/// bare `v << k` tops out at 1020 of 1023 (bd 10) or 4080 of 4095 (bd 12) and
/// leaves every promoted image fractionally dark with no reachable white
/// point. At `bd == 8`, `k == 0` and `v >> 8` is 0 for a u8-valued u16, so the
/// expression is the identity and the 8-bit path is byte-unchanged.
///
/// `bd` must be 8, 10 or 12 — the caller validates it before this point.
#[cfg(all(feature = "sweep", feature = "avif-aom"))]
pub(crate) fn promote_u8_to_depth(v: u8, bd: u64) -> u16 {
    let k = (bd - 8) as u32;
    let v = u16::from(v);
    (v << k) | (v >> (8 - k))
}

#[cfg(all(feature = "sweep", feature = "avif-aom"))]
fn encode_avif_aom_rs(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    use aom_bench::EncodeCell;
    use aom_bench::rd_close::splice_frame_obu;
    use aom_dsp::entropy::{
        header::{read_sequence_header_obu, write_sequence_header_obu},
        leb128::{uleb_decode, uleb_encode},
        obu::read_obu_header,
        rb::ReadBitBuffer,
        wb::WriteBitBuffer,
    };
    use std::time::Instant;
    use zenavif_serialize::constants::{
        ColorPrimaries, MatrixCoefficients, TransferCharacteristics,
    };

    if let Some(unknown) = knobs.keys().find(|k| !AOM_KNOBS.contains(&k.as_str())) {
        return Err(format!(
            "zenavif aom-rs backend: knob '{unknown}' is not wired (supported: backend, speed, \
             bd, chroma); refusing to silently ignore it"
        )
        .into());
    }
    // Chroma: this arm's colour path is RGB8 -> BT.601 full-range YCbCr 4:2:0
    // via `zenyuv` (below), and zenavif's own aom backend gates the same
    // (`zenavif/src/encoder_aom.rs:273`, `validation.rs:388`: "encodes 4:2:0
    // only; this seam has no forward RGB->YUV 4:4:4 kernel"). So `chroma` is
    // accepted here only as an explicit spelling of what the arm already does
    // -- never as a request this backend would silently ignore.
    match knobs.get("chroma") {
        None => {}
        Some(Value::String(s)) if s == "420" => {}
        Some(Value::Number(n)) if n.to_string() == "420" => {}
        Some(other) => {
            return Err(format!(
                "zenavif aom-rs backend: chroma={other} has no encode -- this arm codes \
                 YCbCr 4:2:0 only (zenavif/src/encoder_aom.rs:273; the seam has no forward \
                 RGB->YUV 4:4:4 kernel). Declare chroma=420 or omit it; use \
                 backend=zenravif for 4:4:4"
            )
            .into());
        }
    }
    let integer = |name: &str, default| match knobs.get(name) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .ok_or_else(|| format!("aom-rs {name}={v} must be a nonnegative integer")),
    };
    let speed = integer("speed", 6)?;
    if speed > 9 {
        return Err(format!(
            "aom-rs speed={speed} out of the byte-verified --cpu-used range 0..=9"
        )
        .into());
    }
    let bd = integer("bd", 8)?;
    if !matches!(bd, 8 | 10 | 12) {
        return Err(format!("aom-rs bd={bd} is not an AV1 bit depth (8, 10 or 12)").into());
    }
    // The port's high-bit-depth encode is REAL — genuine highbd quantizers
    // (`aom-encode/src/lib.rs:416` `let hbd = qp.bd > 8`, into the eight
    // `aom_highbd_*` entry points), u16 planes end to end, and no refusal or
    // narrowing anywhere.
    //
    // WHAT THIS REFUSAL IS NOT (re-keyed 2026-09-02 under the IMAZEN-ONLY rule,
    // `~/work/zen/CLAUDE.md`): it is NOT a finding that zenav1-aom's HBD encode
    // is wrong at `--cpu-used` 1..=6. The PORT'S OWN record says the opposite.
    // Its coverage queue files bd10/bd12 x 1..=6 under tier **T4 — "measured,
    // pinned, unlocalized (byte divergences, NO REFUSAL)"**
    // (`zenav1-aom/CLAUDE.md`, T4 table, row `HBD_OPEN` / `b10_64`): the port
    // ENCODES there, does not refuse, and classes the difference as an
    // unlocalized divergence FROM C — not as invalid output. The pinned set
    // itself is `zenav1-aom/crates/aom-bench/tests/s4cov_qm_axis.rs:380`
    // (`HBD_OPEN`), mirrored by `config_permutations.rs`'s `b10_64` context and
    // enforced by `speed_envelope_stock_map_is_pinned`. A C-parity status is
    // METADATA about this arm; it is not a correctness verdict on the port, and
    // under the imazen-only rule it may not be a tuning-data admission gate.
    //
    // WHAT ACTUALLY FORCES THE REFUSAL is one level up, in this arm's harness.
    // zenmetrics drives the port through `aom-bench::EncodeCell`, which is the
    // port's DIFFERENTIAL-VALIDATION harness, not a product encoder API: every
    // `port_encode*` takes a C-encoded `bootstrap` BY SIGNATURE
    // (`zenav1-aom/crates/aom-bench/src/lib.rs:1150`, `:1176`), the screen-tool
    // decision below is read out of that C stream, and the emitted AVIF splices
    // the port's payload into the oracle's OBU frame. So a cell whose payload is
    // not byte-identical to C has no stream to emit here AT ANY DEPTH. The gate
    // below is the cheap, named form of a failure the splice hits anyway — it
    // costs one C encode plus one port encode to reach it otherwise, and it
    // arrives as an anonymous "PORT DIVERGED", indistinguishable from a new
    // regression.
    //
    // ADMITTING the 1..=6 HBD band on the port's OWN correctness (encode, then
    // decode-verify with the port's own `aom-decode`) needs a standalone port
    // encode — the port deriving its own sequence/frame header instead of
    // bootstrapping from the oracle. OWNER: zenav1-aom, in its own repo. Tracked
    // in `benchmarks/bitdepth_capability_matrix_2026-09-02.md`; not this lane's
    // to build, and not fixable by deleting this gate.
    const HBD_BYTE_VERIFIED_SPEEDS: [u64; 4] = [0, 7, 8, 9];
    if bd > 8 && !HBD_BYTE_VERIFIED_SPEEDS.contains(&speed) {
        return Err(format!(
            "aom-rs bd={bd} at speed={speed}: this arm cannot emit a payload that is not \
             byte-identical to the C bootstrap it splices into — `aom-bench::EncodeCell` is \
             zenav1-aom's differential harness and every `port_encode*` takes a C-encoded \
             bootstrap by signature (aom-bench/src/lib.rs:1176) — and zenav1-aom pins bd10/bd12 \
             x --cpu-used 1..=6 as divergent (HBD_OPEN, aom-bench/tests/s4cov_qm_axis.rs:380; \
             luma-borne, unlocalized). The port's own record files that band under tier T4 \
             (byte divergence, NO refusal), so its HBD encode is NOT claimed wrong here — this \
             is a harness limit, not a correctness verdict. Declare an HBD cell at --cpu-used \
             {HBD_BYTE_VERIFIED_SPEEDS:?}, or leave bd unset for 8-bit"
        )
        .into());
    }
    let cq_level = aom_rs_cq_level(q);
    let (w, h) = (source.width as usize, source.height as usize);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));

    let start = Instant::now();
    let mut y8 = vec![0u8; w * h];
    let mut u8p = vec![0u8; cw * ch];
    let mut v8p = vec![0u8; cw * ch];
    zenyuv::YuvContext::new(zenyuv::Range::Full, zenyuv::Matrix::Bt601).encode_420_u8(
        &source.pixels,
        &mut y8,
        &mut u8p,
        &mut v8p,
        w,
        h,
    );
    // Promote the 8-bit source to the coded depth by BIT REPLICATION, not a
    // bare shift: `(v << k) | (v >> (8 - k))` maps 255 to (1 << bd) - 1
    // exactly, where `v << k` alone would top out at 1020 of 1023 and make
    // every 10-bit encode fractionally dark with no white point. At bd = 8,
    // k = 0 and `v >> 8` is 0 for a u8-valued u16, so the same expression is
    // the identity — the 8-bit path is byte-unchanged.
    //
    // NOTE what this cell measures: the SOURCE is 8-bit (the sweep lane's
    // `Rgb8Image` funnel), so a bd10 cell is "encode 8-bit content at 10-bit
    // internal depth" — the standard AVIF production trick, where the gain is
    // the codec's own transform/prediction/loop-filter precision. It is NOT
    // evidence that a high-bit-depth INPUT path works; nothing here reads a
    // >8-bit source.
    let promote = |v: u8| promote_u8_to_depth(v, bd);
    let cell = EncodeCell {
        label: format!("aom-rs {w}x{h} cq{cq_level} s{speed} bd{bd}"),
        w,
        h,
        mono: false,
        ss_x: 1,
        ss_y: 1,
        usage: 2, // AOM_USAGE_ALL_INTRA — the avifenc still-image mode
        cq_level,
        speed: speed as i32,
        bd: bd as u8,
        y: y8.iter().copied().map(promote).collect(),
        u: u8p.iter().copied().map(promote).collect(),
        v: v8p.iter().copied().map(promote).collect(),
    };
    // Diagnostic: ZEN_AOMRS_DUMP_PLANES=<dir> writes the exact u8 planes the
    // port + oracle are fed (<w>x<h>_cq<cq>_s<speed>.{y,u,v,json}) so a
    // zenav1-aom localizer can replay a diverging cell bit-for-bit.
    if let Ok(dir) = std::env::var("ZEN_AOMRS_DUMP_PLANES") {
        let stem = format!("{dir}/{w}x{h}_cq{cq_level}_s{speed}");
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(format!("{stem}.y"), &y8)?;
        std::fs::write(format!("{stem}.u"), &u8p)?;
        std::fs::write(format!("{stem}.v"), &v8p)?;
        std::fs::write(
            format!("{stem}.json"),
            format!(
                "{{\"w\":{w},\"h\":{h},\"cw\":{cw},\"ch\":{ch},\"cq_level\":{cq_level},\"speed\":{speed},\"matrix\":\"bt601-full\"}}"
            ),
        )?;
    }
    aom_sys_ref::ref_init();
    // The oracle's plain `aomenc --allintra` defaults stream (cdef OFF,
    // loop-restoration ON, qm OFF): the header-field bootstrap + the parity target.
    // Diagnostic toggle (parity localisation only, never a product knob):
    // ZEN_AOMRS_BOOTSTRAP=nolr bootstraps from the `--enable-restoration=0`
    // oracle config instead of the allintra defaults.
    let bootstrap = match std::env::var("ZEN_AOMRS_BOOTSTRAP").as_deref() {
        Ok("nolr") => cell.c_encode(),
        _ => cell.c_encode_defaults(),
    };
    if bootstrap.is_empty() {
        return Err(format!("aom-rs: C oracle encode failed for {}", cell.label).into());
    }
    // Mirror the oracle's OWN defaults: real aomenc's ALLINTRA config has palette +
    // IntraBC ON and screen-detects the frame (`allow_screen_content_tools` in
    // its header); the port's `ToggleKnobs::default()` has both OFF. Driving the
    // port with tools the oracle never enabled (or vice versa) is a harness
    // mismatch, not a port divergence — KB-41 localizer (zenav1-aom): every cell
    // the first fleet chunk refused was a screen-detected frame.
    let screen = aom_bench::stream_allows_screen_content_tools(&bootstrap);
    // Throughput guard (KB-41 perf note): with the screen tools mirrored ON the
    // port's IntraBC DV search dominates. Screen-detected frames above the cap
    // are REFUSED with a distinct message so their ledger rows can be pardoned
    // and re-declared once the port's search is fast; nothing is silently
    // dropped or mis-encoded. ZEN_AOMRS_MAX_SCREEN_MP sets the cap.
    // MEASURED 2026-08-30 on a screen-detected 512x512 (0.262 MP, cid22_6292444,
    // zenav1-aom 38a92657): encode+verify 0.12 s / 0.38 s / 3.2 s at cpu 8/6/4;
    // the cap was 0.30 MP while 1080p at cpu 4 took >40 min. RE-MEASURED after
    // KB-41 roots #18-#21 (the cpu-4/5 screen residuals, all byte-exact): the
    // 9-cell cpu-4 screen census — three 1920x1080 cells among them — runs in
    // 81.5 s INCLUDING the oracle encode and both decodes, i.e. ~20 s per 1080p
    // cell at cpu 4 (the DV search is off at cpu >= 8 per root #10, and the
    // hash search bounds it below). Default cap now 16 MP (the largest wave
    // rendition is 3062x4096 = 12.5 MP, ~2-3 min at cpu 4): every screen
    // rendition runs; the env override remains for a throughput emergency.
    if screen {
        let cap_mp: f64 = std::env::var("ZEN_AOMRS_MAX_SCREEN_MP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16.0);
        let mp = (w * h) as f64 / 1e6;
        if mp > cap_mp {
            return Err(format!(
                "aom-rs: DEFERRED screen-detected {w}x{h} ({mp:.2} MP > cap {cap_mp} MP): the port's \
                 IntraBC search is too slow for the wave at this size (KB-41 perf) — re-declare \
                 when it is; not a divergence"
            )
            .into());
        }
    }
    let knobs = aom_bench::ToggleKnobs {
        enable_palette: screen,
        enable_intrabc: screen,
        ..aom_bench::ToggleKnobs::default()
    };
    let port_payload = cell.port_encode_with(&bootstrap, &knobs);
    let oracle_payload = EncodeCell::frame_obu_payload(&bootstrap);
    if port_payload != oracle_payload {
        return Err(format!(
            "aom-rs: PORT DIVERGED from the C oracle on {} (screen_tools={}; port {} B vs oracle {} B \
             frame OBU payload) — refusing to emit unverified bytes",
            cell.label,
            screen,
            port_payload.len(),
            oracle_payload.len()
        )
        .into());
    }
    let tu = splice_frame_obu(&bootstrap, &port_payload);
    // AVIF item data = the OBU sequence without temporal delimiters (type 2).
    let primaries = ColorPrimaries::Bt709;
    let transfer = TransferCharacteristics::Srgb;
    let matrix = MatrixCoefficients::Bt601;
    let mut have_sequence = false;
    let mut obus = Vec::with_capacity(tu.len() + 3);
    let mut pos = 0usize;
    while pos < tu.len() {
        let hdr =
            read_obu_header(&tu[pos..]).ok_or("aom-rs: malformed OBU header in port stream")?;
        let after = pos + hdr.header_len;
        if !hdr.obu_has_size_field {
            return Err("aom-rs: OBU without size field in port stream".into());
        }
        let (size, size_bytes) =
            uleb_decode(&tu[after..]).ok_or("aom-rs: malformed OBU size in port stream")?;
        let payload = after + size_bytes;
        let end = payload
            .checked_add(usize::try_from(size)?)
            .filter(|&end| end <= tu.len())
            .ok_or("aom-rs: truncated OBU in port stream")?;
        match hdr.obu_type {
            1 => {
                // The oracle defaults to studio range. Only change the sequence
                // color description, after verifying the entire frame payload.
                // Reject any syntax the header writer cannot reproduce exactly.
                let original = &tu[payload..end];
                let mut reader = ReadBitBuffer::new(original);
                let mut seq = read_sequence_header_obu(&mut reader);
                let mut check = WriteBitBuffer::new();
                write_sequence_header_obu(&mut check, &seq);
                if have_sequence
                    || reader.error
                    || reader.syntax_error.is_some()
                    || check.bytes() != original
                {
                    return Err("aom-rs: invalid or unsupported sequence header".into());
                }
                have_sequence = true;
                seq.color_config.color_primaries = primaries as i32;
                seq.color_config.transfer_characteristics = transfer as i32;
                seq.color_config.matrix_coefficients = matrix as i32;
                seq.color_config.color_range = true;
                let mut writer = WriteBitBuffer::new();
                write_sequence_header_obu(&mut writer, &seq);
                let length = uleb_encode(writer.bytes().len() as u64, 8)
                    .ok_or("aom-rs: sequence header too large")?;
                obus.extend_from_slice(&tu[pos..after]);
                obus.extend_from_slice(&length);
                obus.extend_from_slice(writer.bytes());
            }
            2 => {}
            _ => obus.extend_from_slice(&tu[pos..end]),
        }
        pos = end;
    }
    if !have_sequence {
        return Err("aom-rs: missing sequence header".into());
    }
    let mut aviffy = zenavif_serialize::Aviffy::new();
    aviffy
        .set_color_primaries(primaries)
        .set_transfer_characteristics(transfer)
        .set_matrix_coefficients(matrix)
        .set_full_color_range(true)
        .set_strict_payload_agreement(true);
    // The container's `pixi`/`av1C` depth must match the coded depth, or the
    // file lies about itself to every decoder that reads the container before
    // the sequence header.
    let bytes = aviffy.try_to_vec(&obus, None, source.width, source.height, bd as u8)?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(EncodedCell { bytes, encode_ms })
}

// ── zenjxl ──────────────────────────────────────────────────────────────

/// Expert lossy knobs that, if any are present, route encode through
/// `jxl_encoder::LossyConfig` directly instead of the zenjxl wrapper.
#[cfg(all(feature = "sweep", feature = "jxl"))]
const JXL_EXPERT_KNOBS: &[&str] = &[
    "butteraugli_iters",
    "zensim_iters",
    "ssim2_iters",
    "pixel_domain_loss",
    "patches",
    "gaborish",
    "error_diffusion",
    "denoise",
    "lf_frame",
    "force_strategy",
    "max_strategy_size",
    "progressive",
    "lz77",
];

#[cfg(all(feature = "sweep", feature = "jxl"))]
fn encode_jxl(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    let lossless = knobs
        .get("lossless")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    // Expert lossy path: any of the new knobs trigger a direct LossyConfig
    // build that bypasses the wrapper's effort macro-knob. Lossless stays
    // on the wrapper; the new knobs don't apply to modular mode.
    if !lossless && knobs.keys().any(|k| JXL_EXPERT_KNOBS.contains(&k.as_str())) {
        return encode_jxl_expert(source, q, knobs);
    }

    encode_jxl_wrapper(source, q, knobs, lossless)
}

#[cfg(all(feature = "sweep", feature = "jxl"))]
fn encode_jxl_wrapper(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
    lossless: bool,
) -> Result<EncodedCell, Box<dyn Error>> {
    use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
    use zenjxl::JxlEncoderConfig;
    use zenpixels::{PixelDescriptor, PixelSlice};

    let mut cfg = if lossless {
        JxlEncoderConfig::new().with_lossless(true)
    } else {
        let mut c = JxlEncoderConfig::new().with_generic_quality(q as f32);
        if let Some(d) = knobs.get("distance").and_then(Value::as_f64) {
            c = c.with_distance(d as f32);
        }
        if let Some(b) = knobs.get("noise").and_then(Value::as_bool) {
            c = c.with_noise(b);
        }
        c
    };
    if let Some(e) = knobs.get("effort").and_then(Value::as_u64) {
        cfg = cfg.with_generic_effort(e.clamp(1, 10) as i32);
    }

    let stride = (source.width as usize) * 3;
    let slice = PixelSlice::new(
        &source.pixels,
        source.width,
        source.height,
        stride,
        PixelDescriptor::RGB8_SRGB,
    )
    .map_err(|e| format!("zenjxl: pixel slice construction failed: {e}"))?;

    let start = Instant::now();
    let encoder = cfg
        .job()
        .encoder()
        .map_err(|e| format!("zenjxl encoder construction failed: {e}"))?;
    let output = encoder
        .encode(slice)
        .map_err(|e| format!("zenjxl encode failed: {e}"))?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(EncodedCell {
        bytes: output.into_vec(),
        encode_ms,
    })
}

/// Direct `LossyConfig` path for expert knobs the wrapper doesn't expose.
/// Decouples the macro-knob `effort` from independent decisions like
/// `butteraugli_iters`, `pixel_domain_loss`, `patches`, etc.
#[cfg(all(feature = "sweep", feature = "jxl"))]
fn encode_jxl_expert(
    source: &Rgb8Image,
    q: f64,
    knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    use jxl_encoder::{LossyConfig, PixelLayout, ProgressiveMode};

    // Resolve distance: explicit `distance` knob wins, else fall back to
    // the generic q→distance mapping zenjxl uses.
    let distance = if let Some(d) = knobs.get("distance").and_then(Value::as_f64) {
        d as f32
    } else {
        jxl_encoder::quality_to_distance(jxl_encoder::calibrated_jxl_quality(q as f32))
    };

    let mut cfg = LossyConfig::new(distance);

    if let Some(e) = knobs.get("effort").and_then(Value::as_u64) {
        cfg = cfg.with_effort(e.clamp(1, 10) as u8);
    }
    if let Some(b) = knobs.get("noise").and_then(Value::as_bool) {
        cfg = cfg.with_noise(b);
    }
    if let Some(b) = knobs.get("denoise").and_then(Value::as_bool) {
        cfg = cfg.with_denoise(b);
    }
    if let Some(b) = knobs.get("gaborish").and_then(Value::as_bool) {
        cfg = cfg.with_gaborish(b);
    }
    if let Some(b) = knobs.get("patches").and_then(Value::as_bool) {
        cfg = cfg.with_patches(b);
    }
    if let Some(b) = knobs.get("pixel_domain_loss").and_then(Value::as_bool) {
        cfg = cfg.with_pixel_domain_loss(b);
    }
    if let Some(b) = knobs.get("error_diffusion").and_then(Value::as_bool) {
        cfg = cfg.with_error_diffusion(b);
    }
    if let Some(b) = knobs.get("lf_frame").and_then(Value::as_bool) {
        cfg = cfg.with_lf_frame(b);
    }
    if let Some(b) = knobs.get("lz77").and_then(Value::as_bool) {
        cfg = cfg.with_lz77(b);
    }
    if let Some(n) = knobs.get("butteraugli_iters").and_then(Value::as_u64) {
        cfg = cfg.with_butteraugli_iters(n.min(16) as u32);
    }
    if let Some(n) = knobs.get("zensim_iters").and_then(Value::as_u64) {
        cfg = cfg.with_zensim_iters(n.min(16) as u32);
    }
    if let Some(n) = knobs.get("ssim2_iters").and_then(Value::as_u64) {
        cfg = cfg.with_ssim2_iters(n.min(16) as u32);
    }
    // `force_strategy` accepts null (unset) or u8 in 0..=18 (DCT strategy id).
    if let Some(v) = knobs.get("force_strategy") {
        match v {
            Value::Null => cfg = cfg.with_force_strategy(None),
            Value::Number(n) => {
                if let Some(s) = n.as_u64() {
                    cfg = cfg.with_force_strategy(Some(s.min(18) as u8));
                }
            }
            _ => {}
        }
    }
    if let Some(v) = knobs.get("max_strategy_size") {
        match v {
            Value::Null => cfg = cfg.with_max_strategy_size(None),
            Value::Number(n) => {
                if let Some(s) = n.as_u64() {
                    cfg = cfg.with_max_strategy_size(Some(s.min(255) as u8));
                }
            }
            _ => {}
        }
    }
    if let Some(s) = knobs.get("progressive").and_then(Value::as_str) {
        let mode = match s {
            "off" | "single" => ProgressiveMode::Single,
            "two-pass" | "two_pass" | "twopass" | "qac-fac" => ProgressiveMode::QuantizedAcFullAc,
            "three-pass" | "three_pass" | "threepass" | "dc-vlf-lf-ac" => {
                ProgressiveMode::DcVlfLfAc
            }
            other => {
                return Err(format!(
                    "zenjxl: unknown progressive mode '{other}' (want single|two-pass|three-pass)"
                )
                .into());
            }
        };
        cfg = cfg.with_progressive(mode);
    }

    let stride = (source.width as usize) * 3;
    if source.pixels.len() < stride * source.height as usize {
        return Err("zenjxl expert: pixel buffer shorter than width*height*3".into());
    }

    let start = Instant::now();
    let bytes = cfg
        .encode(
            &source.pixels,
            source.width,
            source.height,
            PixelLayout::Rgb8,
        )
        .map_err(|e| format!("zenjxl expert encode failed: {e}"))?;
    let encode_ms = start.elapsed().as_secs_f64() * 1000.0;

    Ok(EncodedCell { bytes, encode_ms })
}

#[cfg(not(all(feature = "sweep", feature = "jxl")))]
fn encode_jxl(
    _source: &Rgb8Image,
    _q: f64,
    _knobs: &Map<String, Value>,
) -> Result<EncodedCell, Box<dyn Error>> {
    Err("zenjxl encode is disabled (rebuild with `--features sweep`)".into())
}

// ── helpers ─────────────────────────────────────────────────────────────

#[cfg(all(feature = "sweep", feature = "avif"))]
pub(crate) fn bytemuck_cast_rgb(bytes: &[u8]) -> &[rgb::Rgb<u8>] {
    // `rgb::Rgb<u8>` is `repr(C)` over three `u8` fields with no padding,
    // so a flat RGB byte buffer with length divisible by 3 maps 1:1 onto
    // a slice of `Rgb<u8>`. We use the rgb crate's own
    // `FromSlice::as_rgb` which is a safe shim that performs the cast
    // via its own `bytemuck`-style guard internally — keeps our crate
    // `#![forbid(unsafe_code)]` clean.
    use rgb::FromSlice;
    bytes.as_rgb()
}

#[cfg(all(test, feature = "sweep", feature = "jpeg"))]
mod jpeg_knob_tests {
    use super::*;

    /// Every DQT table in a JPEG: (table id, values in zigzag order).
    fn dqt_tables(jpg: &[u8]) -> Vec<(u8, Vec<u16>)> {
        let mut out = Vec::new();
        let mut i = 2;
        while i + 4 <= jpg.len() && jpg[i] == 0xFF {
            let marker = jpg[i + 1];
            let len = u16::from_be_bytes([jpg[i + 2], jpg[i + 3]]) as usize;
            if marker == 0xDB {
                let (mut p, end) = (i + 4, i + 2 + len);
                while p < end {
                    let (pq, tq) = (jpg[p] >> 4, jpg[p] & 15);
                    p += 1;
                    let mut v = Vec::with_capacity(64);
                    for _ in 0..64 {
                        if pq == 1 {
                            v.push(u16::from_be_bytes([jpg[p], jpg[p + 1]]));
                            p += 2;
                        } else {
                            v.push(u16::from(jpg[p]));
                            p += 1;
                        }
                    }
                    out.push((tq, v));
                }
            }
            if marker == 0xDA {
                break;
            }
            i += 2 + len;
        }
        out
    }

    fn knobs_of(v: serde_json::Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    #[test]
    fn plane_tables_write_the_requested_dqt() {
        // Y = Annex K luma x1, Cb all-ones, Cr = Annex K chroma x4.
        let knobs = knobs_of(serde_json::json!({
            "subsampling": "444",
            "plane_tables": {"m": [1.0, 0.0, 4.0]}
        }));
        let cell = encode_jpeg(&tiny_image(), 75.0, &knobs).unwrap();
        let t = dqt_tables(&cell.bytes);
        let dcs: Vec<u16> = t.iter().map(|(_, v)| v[0]).collect();
        assert!(dcs.contains(&16), "Annex K luma DC 16 missing: {dcs:?}");
        assert!(
            dcs.contains(&68),
            "Annex K chroma DC 17 x 4 missing: {dcs:?}"
        );
        assert!(
            t.iter().any(|(_, v)| v.iter().all(|&q| q == 1)),
            "an all-ones (m = 0) table must be written: {dcs:?}"
        );
    }

    #[test]
    fn plane_tables_lf_mask_coarsens_only_zigzag_0_to_5() {
        let knobs = knobs_of(serde_json::json!({
            "subsampling": "444",
            "plane_tables": {"m": [0.0, 8.0, 8.0], "chroma_mask": "lf"}
        }));
        let cell = encode_jpeg(&tiny_image(), 75.0, &knobs).unwrap();
        let chroma = dqt_tables(&cell.bytes)
            .into_iter()
            .find(|(_, v)| v[0] == 17 * 8)
            .expect("a chroma table with DC 136");
        assert!(chroma.1[..6].iter().all(|&q| q > 1), "{:?}", chroma.1);
        assert!(chroma.1[6..].iter().all(|&q| q == 1), "{:?}", chroma.1);
    }

    #[test]
    fn chroma_distance_scales_move_bytes_and_refuse_clamping() {
        let enc = |v: serde_json::Value| {
            encode_jpeg(
                &tiny_image(),
                75.0,
                &knobs_of(serde_json::json!({
                    "subsampling": "444", "chroma_distance_scales": v
                })),
            )
        };
        let a = enc(serde_json::json!([1.0, 2.0])).unwrap();
        let b = enc(serde_json::json!([2.0, 1.0])).unwrap();
        assert_ne!(a.bytes, b.bytes, "[1,2] and [2,1] must be distinct encodes");
        assert!(
            enc(serde_json::json!([9.0, 1.0])).is_err(),
            "9.0 would clamp silently"
        );
    }

    #[test]
    fn table_policies_conflict_loudly() {
        for v in [
            serde_json::json!({"plane_tables": {"m": [1, 1, 1]}, "chroma_distance_scale": 2.0}),
            serde_json::json!({"plane_tables": {"m": [1, 1, 1]}, "chroma_distance_scales": [1.0, 1.0]}),
            serde_json::json!({"plane_tables": {"m": [1, 1, 1]}, "xyb": true}),
            serde_json::json!({"plane_tables": {"m": [1, 1, 1]}, "allow_16bit_quant_tables": false}),
            serde_json::json!({"plane_tables": {"m": [1, -1, 1]}}),
            serde_json::json!({"plane_tables": {"m": [1, 1, 1], "mask": "lf"}}),
        ] {
            assert!(
                encode_jpeg(&tiny_image(), 75.0, &knobs_of(v.clone())).is_err(),
                "{v}"
            );
        }
    }

    fn tiny_image() -> Rgb8Image {
        // Deterministic noise: a solid color has no AC coefficients, so
        // every trellis config would emit identical bytes and the
        // distinctness assertion below would be vacuous.
        let mut state = 0x9e37_79b9_u32;
        let pixels = (0..64 * 64 * 3)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                (state >> 24) as u8
            })
            .collect();
        Rgb8Image {
            pixels,
            width: 64,
            height: 64,
        }
    }

    #[test]
    fn hybrid_knob_errors_with_migration_hint() {
        let mut knobs = Map::new();
        knobs.insert("hybrid".into(), Value::Bool(true));
        let msg = match encode_jpeg(&tiny_image(), 75.0, &knobs) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("hybrid knob must be rejected"),
        };
        assert!(msg.contains("removed"), "got {msg}");
        assert!(msg.contains("trellis"), "got {msg}");
    }

    #[test]
    fn trellis_knob_object_parses_and_encodes() {
        let mut knobs = Map::new();
        knobs.insert(
            "trellis".into(),
            serde_json::json!({
                "lambda1": 13.5,
                "dc": false,
                "coupling_scale": -4.0,
                "coupling_max_adjustment": 1.0,
                "speed": "thorough"
            }),
        );
        let cell = encode_jpeg(&tiny_image(), 75.0, &knobs).unwrap();
        assert!(!cell.bytes.is_empty());
        // Distinct from the default-trellis spelling (lambda differs).
        let mut default_knobs = Map::new();
        default_knobs.insert("trellis".into(), Value::Bool(true));
        let default_cell = encode_jpeg(&tiny_image(), 75.0, &default_knobs).unwrap();
        assert_ne!(cell.bytes, default_cell.bytes);
    }

    #[test]
    fn trellis_speed_rejects_unknown_string() {
        let mut knobs = Map::new();
        knobs.insert("trellis".into(), serde_json::json!({"speed": "warp"}));
        assert!(encode_jpeg(&tiny_image(), 75.0, &knobs).is_err());
    }
}

#[cfg(all(test, feature = "sweep", feature = "avif-aom"))]
mod aom_rs_depth_tests {
    use super::*;

    fn knobs(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect()
    }

    /// A small smooth gradient — enough structure for a real encode, small
    /// enough that the C oracle encode is cheap.
    fn source(w: u32, h: u32) -> Rgb8Image {
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let t = ((x + y) * 255 / (w + h - 2)) as u8;
                pixels.extend_from_slice(&[t, t.wrapping_add(20), t.wrapping_add(40)]);
            }
        }
        Rgb8Image {
            pixels,
            width: w,
            height: h,
        }
    }

    #[test]
    fn fresh_sdr_color_matches_in_av1_and_avif() {
        // Same quality and speed as the original range regression. Read the
        // primary item separately so a container override cannot mask it.
        let src = source(256, 256);
        let dir = tempfile::tempdir().unwrap();
        for bd in [8u8, 10, 12] {
            let k = knobs(&[
                ("backend", Value::from("aom-rs")),
                ("speed", Value::from(8)),
                ("bd", Value::from(bd)),
            ]);
            let cell = encode(CodecKind::Zenavif, &src, 100.0, &k).unwrap();
            let parser = zenavif_parse::AvifParser::from_bytes(&cell.bytes).unwrap();
            let av1 = parser.primary_metadata().unwrap();
            assert_eq!(
                (
                    av1.color_primaries,
                    av1.transfer_characteristics,
                    av1.matrix_coefficients,
                    av1.full_range,
                    av1.bit_depth
                ),
                (1, 13, 6, true, bd)
            );
            assert!(matches!(
                parser.nclx_color_info(),
                Some(zenavif_parse::ColorInformation::Nclx {
                    color_primaries: 1,
                    transfer_characteristics: 13,
                    matrix_coefficients: 6,
                    full_range: true,
                    ..
                })
            ));
            let path = dir.path().join(format!("sdr-{bd}.avif"));
            std::fs::write(&path, cell.bytes).unwrap();
            let status = std::process::Command::new("python3")
                .arg(concat!(
                    env!("CARGO_MANIFEST_DIR"),
                    "/../../scripts/jobsys/check_avif_color_signaling.py"
                ))
                .arg(path)
                .status()
                .unwrap();
            assert!(status.success(), "external color check failed for bd{bd}");
        }
    }

    #[test]
    fn aom_malformed_knobs_never_fall_back_to_defaults() {
        for (key, value) in [("bd", Value::from("10")), ("speed", Value::from(-1))] {
            let k = knobs(&[("backend", Value::from("aom-rs")), (key, value)]);
            let err = encode(CodecKind::Zenavif, &source(32, 32), 60.0, &k).unwrap_err();
            assert!(err.to_string().contains(key));
        }
        let k = knobs(&[("bd", Value::from(10))]);
        assert!(reject_unknown_knobs(CodecKind::Zenavif, &k).is_err());
    }

    /// Bit replication must hit the endpoints exactly, and must be the
    /// identity at 8 bits (so wiring the knob cannot move an 8-bit cell).
    #[test]
    fn promotion_maps_endpoints_exactly_and_is_identity_at_8_bit() {
        for v in [0u8, 1, 127, 128, 254, 255] {
            assert_eq!(
                promote_u8_to_depth(v, 8),
                u16::from(v),
                "bd8 must be identity"
            );
        }
        assert_eq!(promote_u8_to_depth(0, 10), 0);
        assert_eq!(
            promote_u8_to_depth(255, 10),
            1023,
            "white must reach the 10-bit maximum"
        );
        assert_eq!(promote_u8_to_depth(0, 12), 0);
        assert_eq!(
            promote_u8_to_depth(255, 12),
            4095,
            "white must reach the 12-bit maximum"
        );
        // Monotone, and never above the depth's range.
        for bd in [10u64, 12] {
            let max = (1u16 << bd) - 1;
            let mut prev = 0u16;
            for v in 0..=255u8 {
                let p = promote_u8_to_depth(v, bd);
                assert!(p >= prev && p <= max, "bd{bd} v{v} -> {p}");
                prev = p;
            }
        }
    }

    /// The divergent-band refusal, and — since 2026-09-02 — the BASIS it must
    /// cite. Under the IMAZEN-ONLY rule (`~/work/zen/CLAUDE.md`) a tuning-data
    /// admission decision may not be keyed on agreement with a C reference, so
    /// this refusal has to say what it actually rests on: this arm's own
    /// harness cannot emit a non-byte-identical payload at ANY depth (every
    /// `aom-bench` `port_encode*` takes a C-encoded bootstrap by signature),
    /// plus the PORT's own pin. It must NOT read as a claim that zenav1-aom's
    /// high-bit-depth encode is wrong at these speeds — the port's own record
    /// says the opposite (tier T4: byte divergence, NO refusal).
    #[test]
    fn hbd_outside_the_byte_verified_speed_band_is_refused_by_name() {
        for bd in [10u64, 12] {
            for speed in [1u64, 2, 3, 4, 5, 6] {
                let k = knobs(&[
                    ("backend", Value::from("aom-rs")),
                    ("speed", Value::from(speed)),
                    ("bd", Value::from(bd)),
                ]);
                let err = encode_avif_aom_rs(&source(32, 32), 60.0, &k)
                    .expect_err("bd>8 in the divergent band must be refused");
                let msg = err.to_string();
                // The stable sentinel for this gate (both this test and the
                // in-band test key on it).
                assert!(
                    msg.contains("HBD_OPEN"),
                    "bd{bd} s{speed}: refusal must name the port's open entry, got: {msg}"
                );
                // It must cite the PORT's own record as the pin's owner, by file.
                assert!(
                    msg.contains("s4cov_qm_axis.rs"),
                    "bd{bd} s{speed}: refusal must cite the port-side pin's file, got: {msg}"
                );
                // It must name the harness constraint that actually forces the
                // refusal — the C-bootstrap signature — not C parity as a
                // correctness criterion.
                assert!(
                    msg.contains("bootstrap"),
                    "bd{bd} s{speed}: refusal must name the harness bootstrap constraint, \
                     got: {msg}"
                );
                // And it must explicitly disclaim the correctness reading.
                assert!(
                    msg.contains("NOT claimed wrong"),
                    "bd{bd} s{speed}: refusal must disclaim any claim that the port's HBD \
                     encode is wrong, got: {msg}"
                );
            }
        }
    }

    /// ...and only there: the verified speeds must NOT be refused by that gate.
    #[test]
    fn hbd_inside_the_byte_verified_speed_band_is_not_refused_by_the_band_gate() {
        for speed in [0u64, 7, 8, 9] {
            let k = knobs(&[
                ("backend", Value::from("aom-rs")),
                ("speed", Value::from(speed)),
                ("bd", Value::from(10u64)),
            ]);
            if let Err(e) = encode_avif_aom_rs(&source(32, 32), 60.0, &k) {
                let msg = e.to_string();
                assert!(
                    !msg.contains("HBD_OPEN"),
                    "speed {speed} is in the verified band and must not hit the band gate: {msg}"
                );
            }
        }
    }

    #[test]
    fn a_non_av1_bit_depth_is_refused() {
        for bd in [0u64, 7, 9, 11, 16] {
            let k = knobs(&[
                ("backend", Value::from("aom-rs")),
                ("speed", Value::from(9u64)),
                ("bd", Value::from(bd)),
            ]);
            let err = encode_avif_aom_rs(&source(32, 32), 60.0, &k)
                .expect_err("a non-AV1 bit depth must be refused");
            assert!(err.to_string().contains("not an AV1 bit depth"), "{err}");
        }
    }

    /// The 8-bit path must be byte-unchanged by the knob's existence: omitting
    /// `bd` and passing `bd: 8` must produce the identical blob. Together with
    /// `promotion_maps_endpoints_exactly_and_is_identity_at_8_bit` this is the
    /// no-regression proof for every already-declared aom-rs cell.
    #[test]
    fn omitting_bd_is_exactly_bd8() {
        let src = source(64, 64);
        let base = encode_avif_aom_rs(
            &src,
            60.0,
            &knobs(&[
                ("backend", Value::from("aom-rs")),
                ("speed", Value::from(9u64)),
            ]),
        )
        .expect("default encode");
        let explicit = encode_avif_aom_rs(
            &src,
            60.0,
            &knobs(&[
                ("backend", Value::from("aom-rs")),
                ("speed", Value::from(9u64)),
                ("bd", Value::from(8u64)),
            ]),
        )
        .expect("bd8 encode");
        assert!(
            base.bytes == explicit.bytes,
            "omitting bd ({} B) must equal bd=8 ({} B)",
            base.bytes.len(),
            explicit.bytes.len()
        );
    }

    /// THE READ-BACK GATE. A depth REQUEST is not evidence of a deep stream —
    /// the only admissible evidence is a read from the emitted bitstream. Reads
    /// `av1C` back through `zenavif_parse` (the same R1 route
    /// `examples/avif_depth_verify.rs` gate G3 uses; not re-implemented here).
    ///
    /// Anti-vacuity: the bd8/bd10/bd12 blobs must also be pairwise DIFFERENT, so
    /// a wiring bug that emitted the same 8-bit stream three times while
    /// relabelling the container cannot pass.
    ///
    /// 12-bit is included because it is REAL on this backend, not aspirational:
    /// zenav1-aom carries `encoder_gate_bd12_mono` and
    /// `encoder_gate_bd10_bd12_420` in its DEFAULT (un-ignored) test tier, and
    /// every cell here is compared byte-for-byte against the C libaom v3.14.1
    /// oracle before any bytes are emitted. (zenavif's own `EncodeBitDepth` has
    /// no `Twelve` and SVT-AV1 refuses 12 at init — those are different
    /// backends; see the capability matrix in
    /// `benchmarks/bitdepth_capability_matrix_2026-09-02.md`.)
    #[test]
    fn emitted_bitstream_carries_the_requested_depth() {
        let src = source(64, 64);
        let mut blobs = Vec::new();
        for bd in [8u64, 10, 12] {
            let k = knobs(&[
                ("backend", Value::from("aom-rs")),
                ("speed", Value::from(9u64)),
                ("bd", Value::from(bd)),
            ]);
            let cell =
                encode_avif_aom_rs(&src, 60.0, &k).unwrap_or_else(|e| panic!("bd{bd} encode: {e}"));
            let parser = zenavif_parse::AvifParser::from_bytes(&cell.bytes)
                .unwrap_or_else(|e| panic!("bd{bd}: container parse: {e}"));
            let cfg = parser
                .av1_config()
                .unwrap_or_else(|| panic!("bd{bd}: emitted AVIF declares no av1C"));
            assert_eq!(
                u64::from(cfg.bit_depth),
                bd,
                "requested bd{bd} but the emitted av1C reads {}",
                cfg.bit_depth
            );
            blobs.push(cell.bytes);
        }
        assert!(
            blobs[0] != blobs[1] && blobs[1] != blobs[2] && blobs[0] != blobs[2],
            "two of the bd8/bd10/bd12 encodes produced identical bytes — the depth \
             knob is relabelling the container without changing the encode"
        );
    }
}

/// **THE CHROMA READ-BACK GATE.** A chroma *request* is not evidence of a
/// subsampled stream — the only admissible evidence is a read from the emitted
/// bitstream, the same discipline `examples/avif_depth_verify.rs` (gate G3)
/// applies to bit depth. These tests exist because the backend table
/// (`benchmarks/avif_backend_selection_2026-09-03.md` §4.1) was a
/// (backend × chroma) confound that nothing in the tool could have caught:
/// the chroma each cell actually shipped was implied by `backend`, never
/// declared, never asserted, and never read back.
#[cfg(all(test, feature = "sweep", feature = "avif"))]
mod avif_chroma_tests {
    use super::*;

    fn knobs(pairs: &[(&str, Value)]) -> Map<String, Value> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), v.clone()))
            .collect()
    }

    /// Sharp saturated colour edges on a 2-pixel pitch — content where 4:2:0's
    /// quarter-resolution chroma is forced to differ from 4:4:4's. A smooth
    /// gradient would let the two encodes coincide and make the anti-vacuity
    /// assertion below vacuous.
    fn chroma_edges(w: u32, h: u32) -> Rgb8Image {
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let px = match (x / 2 + y / 2) % 3 {
                    0 => [255u8, 0, 0],
                    1 => [0, 255, 0],
                    _ => [0, 0, 255],
                };
                pixels.extend_from_slice(&px);
            }
        }
        Rgb8Image {
            pixels,
            width: w,
            height: h,
        }
    }

    /// R1 (`av1C` box) + R2 (AV1 sequence header) — the two routes the depth
    /// gate names — read back as an `(x, y)` subsampling pair plus the
    /// `seq_profile`.
    fn read_back(bytes: &[u8]) -> ((u8, u8), (bool, bool), u8) {
        let parser = zenavif_parse::AvifParser::from_bytes(bytes).expect("emitted AVIF must parse");
        let cfg = parser
            .av1_config()
            .expect("emitted AVIF declares no av1C box");
        assert!(!cfg.monochrome, "colour source must not encode monochrome");
        let meta = parser
            .primary_metadata()
            .expect("emitted AVIF has no readable sequence header");
        (
            (cfg.chroma_subsampling_x, cfg.chroma_subsampling_y),
            (
                meta.chroma_subsampling.horizontal,
                meta.chroma_subsampling.vertical,
            ),
            meta.seq_profile,
        )
    }

    /// The knob has to be in the vocabulary at all — `reject_unknown_knobs`
    /// hard-errors on anything not listed, so an unlisted `chroma` could never
    /// reach a declared cell.
    #[test]
    fn chroma_is_a_recognized_avif_knob() {
        for v in [Value::from("420"), Value::from("444"), Value::from(420)] {
            reject_unknown_knobs(CodecKind::Zenavif, &knobs(&[("chroma", v.clone())]))
                .unwrap_or_else(|e| panic!("chroma={v} must be recognized vocabulary: {e}"));
        }
    }

    /// THE GATE. A declared 420-vs-444 pair must produce bitstreams whose
    /// `av1C` **and** sequence header read the requested subsampling, and the
    /// two must not be the same bytes.
    #[test]
    fn emitted_bitstream_carries_the_requested_chroma() {
        let src = chroma_edges(64, 64);
        let mut blobs = Vec::new();
        for (spelling, want_xy, want_profile) in [("444", (0u8, 0u8), 1u8), ("420", (1, 1), 0)] {
            let k = knobs(&[
                ("backend", Value::from("zenravif")),
                ("speed", Value::from(8u64)),
                ("chroma", Value::from(spelling)),
            ]);
            let cell = encode_avif(&src, 60.0, &k)
                .unwrap_or_else(|e| panic!("chroma={spelling} encode: {e}"));
            let (av1c_xy, seq_hv, profile) = read_back(&cell.bytes);
            assert_eq!(
                av1c_xy, want_xy,
                "chroma={spelling}: av1C reads subsampling {av1c_xy:?}, wanted {want_xy:?}"
            );
            assert_eq!(
                seq_hv,
                (want_xy.0 == 1, want_xy.1 == 1),
                "chroma={spelling}: sequence header reads {seq_hv:?}, wanted {want_xy:?}"
            );
            assert_eq!(
                profile, want_profile,
                "chroma={spelling}: seq_profile {profile}, wanted {want_profile} \
                 (4:4:4 is High/1, 4:2:0 is Main/0)"
            );
            blobs.push(cell.bytes);
        }
        assert!(
            blobs[0] != blobs[1],
            "the 444 and 420 encodes produced identical bytes — the chroma knob is \
             relabelling the container without changing the encode"
        );
    }

    /// Back-compat, byte-exact: omitting `chroma` must be the backend's own
    /// pinned default. This is the no-regression proof for every AVIF cell
    /// declared before the knob existed — including all 4,979 `brsdr` cells the
    /// 4:2:0 arm is compared against.
    #[test]
    fn omitting_chroma_is_exactly_the_backend_default() {
        let src = chroma_edges(64, 64);
        let base = encode_avif(
            &src,
            60.0,
            &knobs(&[
                ("backend", Value::from("zenravif")),
                ("speed", Value::from(8u64)),
            ]),
        )
        .expect("default zenravif encode");
        let explicit = encode_avif(
            &src,
            60.0,
            &knobs(&[
                ("backend", Value::from("zenravif")),
                ("speed", Value::from(8u64)),
                ("chroma", Value::from("444")),
            ]),
        )
        .expect("explicit 444 encode");
        assert!(
            base.bytes == explicit.bytes,
            "omitting chroma ({} B) must equal chroma=444 ({} B) on zenravif",
            base.bytes.len(),
            explicit.bytes.len()
        );
    }

    /// svt-4:4:4 is blocked in the encoder, not here: zenavif's svt-rs backend
    /// refuses any non-420 config on the encode path
    /// (`zenavif/src/encoder_svt_rs.rs:391` `reject_unsupported_config`). The
    /// sweep must refuse it BY NAME, citing that, rather than silently pinning
    /// 420 and mislabelling the cell as 4:4:4 — which is precisely the class of
    /// implicit-chroma bug the backend table tripped on.
    #[test]
    fn svt_rs_444_is_refused_by_name_with_its_evidence() {
        let k = knobs(&[
            ("backend", Value::from("svt-rs")),
            ("chroma", Value::from("444")),
        ]);
        let err = avif_config_from_knobs(60.0, &k)
            .expect_err("svt-rs cannot encode 4:4:4 and must not silently downgrade");
        let msg = err.to_string();
        assert!(
            msg.contains("encoder_svt_rs.rs"),
            "refusal must cite the encoder-side gate by file, got: {msg}"
        );
        assert!(
            msg.contains("4:2:0"),
            "refusal must name what the backend does encode, got: {msg}"
        );
        // ...and 420 must still resolve, unchanged. Feature-gated because a
        // build without `avif-svt` refuses every svt-rs cell on build grounds;
        // the 444 refusal above is deliberately NOT gated, since "svt-rs is
        // 4:2:0-only" is a property of the backend rather than of this build.
        #[cfg(feature = "avif-svt")]
        {
            let cfg = avif_config_from_knobs(
                60.0,
                &knobs(&[
                    ("backend", Value::from("svt-rs")),
                    ("chroma", Value::from("420")),
                ]),
            )
            .expect("svt-rs chroma=420 is the backend's own pin and must resolve");
            let bare = avif_config_from_knobs(60.0, &knobs(&[("backend", Value::from("svt-rs"))]))
                .expect("bare svt-rs must resolve");
            assert_eq!(
                zenavif::sweep::fingerprint(&cfg),
                zenavif::sweep::fingerprint(&bare),
                "chroma=420 is svt-rs's own pin, so it must not mint a new cell identity"
            );
        }
    }

    /// An unwired subsampling must be refused by name, not silently defaulted.
    #[test]
    fn an_unwired_chroma_value_is_refused_by_name() {
        for bad in ["422", "400", "4:2:0", "", "yes"] {
            let k = knobs(&[
                ("backend", Value::from("zenravif")),
                ("chroma", Value::from(bad)),
            ]);
            let err = avif_config_from_knobs(60.0, &k)
                .err()
                .unwrap_or_else(|| panic!("chroma={bad:?} must be refused"));
            let msg = err.to_string();
            assert!(
                msg.contains("is not wired"),
                "chroma={bad:?}: refusal must name the knob value, got: {msg}"
            );
            assert!(
                msg.contains("encoder.rs:175"),
                "chroma={bad:?}: refusal must cite where the two wired variants live, \
                 got: {msg}"
            );
        }
    }
}
