//! Opt-in `zenpsy-api` adapter for `cvvdp`, exposing deterministic full-frame
//! ColorVideoVDP scoring, reusable prepared references, and single-pass
//! checkpointed incremental [`PatchSession`] RDO with bit-exact rollback.

/// The shared metric contract and its compatible Zenpixels types.
pub use zenpsy_api;

use crate::display::DisplayPreset;
use crate::incremental::{
    Checkpoint, CvvdpScore, DklInput, FrameWorkspace, IncrementalRef, IncrementalState,
    LinearPlanes, Rect, StridedPlanes,
};
use crate::kernels::color::encoded_to_cd_m2;
use crate::params::{DisplayModel, Eotf, Primaries as CvvdpPrimaries, srgb_eotf_scalar};
use crate::{Cvvdp as NativeCvvdp, CvvdpParams, Error, PYCVVDP_REFERENCE_VERSION};
use alloc::vec;
use alloc::vec::Vec;
use zenpsy_api::helpers::{self, Assessment, MapData};
use zenpsy_api::zenpixels::{
    AlphaMode, ColorSpace, HlgMode, Orientation, PixelRect, PlaneFormat, PlaneRole, Primaries,
    SampleLayout, SampleType, SignalRange, Transfer,
};
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameLayoutSpec, FrameSpec,
    FrameView, InputFormatPreference, MapGrid, MapNormalization, MapRequest, MapView, MemoryAmount,
    MemoryFootprint, Metric, MetricError, MetricId, MetricResult, OperationKind, OutputDelivery,
    PatchDecision, PatchSession, PreparePatchSession, PrepareReference, ReferenceMemory,
    ResourcePlan, ResourceQuery, ResultMetricExt, Score, ScoreScale, ScoreSpec, SpatialPooling,
    StageDecision, StagedPatchSession, StorageKind, WarmReference, fail,
};

const FAMILY: &str = "cvvdp";
/// Primary ColorVideoVDP JOD score key (`10.0` = identical, higher is better).
pub const SCORE_KEY: &str = "cvvdp";
/// Raw pooled ColorVideoVDP distortion key (`0.0` = identical, lower is better).
pub const DISTORTION_KEY: &str = "cvvdp.distortion";

static SCORE_SPECS: [ScoreSpec; 2] = [
    ScoreSpec::new_with_unit(SCORE_KEY, Direction::Higher, "JOD")
        .with_perfect(10.0)
        .with_scale(ScoreScale::Psychophysical),
    ScoreSpec::new(DISTORTION_KEY, Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::LinearEnergy)
        .with_spatial_pooling(SpatialPooling::Lp(2)),
];

/// Native per-pixel ColorVideoVDP distortion map key.
pub const MAP_KEY: &str = "diffmap";

static SPATIAL_MAPS: [ScoreSpec; 1] = [ScoreSpec::new_with_unit(MAP_KEY, Direction::Lower, "D_px")
    .with_perfect(0.0)
    .with_scale(ScoreScale::LinearEnergy)
    .with_map_normalization(MapNormalization::Density)
    .with_spatial_pooling(SpatialPooling::Lp(2))];

fn classify(e: &Error) -> ErrorKind {
    match e {
        Error::InvalidImageSize { .. } => ErrorKind::TooSmall,
        Error::DimensionMismatch { .. } | Error::PlaneShapeMismatch { .. } => {
            ErrorKind::DimensionMismatch
        }
        Error::InvalidFps | Error::TooShortForFilter { .. } => ErrorKind::InvalidConfig,
        Error::MixedSampleTypes | Error::UnsupportedPixelFormat => ErrorKind::UnsupportedInput,
        Error::NoFrames | Error::NoWarmReference => ErrorKind::Internal,
    }
}

fn native<T>(r: Result<T, Error>) -> MetricResult<T> {
    r.metric_err_with(FAMILY, classify)
}

// Exact IEC 61966-2-1 sRGB u8 -> linear f32 lookup table (no_std, zero libm dep).
const SRGB_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let x = (i as f64) / 255.0;
        lut[i] = if x <= 0.04045 {
            (x / 12.92) as f32
        } else {
            // Const-eval pow((x + 0.055)/1.055, 2.4) via exp(2.4 * ln(t)) with Newton/Taylor.
            let t = (x + 0.055) / 1.055;
            // Range-reduce t in [0.088, 1.0] to u in [-0.5, 0.5] around 1.0 via halving/doubling:
            let mut m = t;
            let mut k = 0i32;
            while m < core::f64::consts::FRAC_1_SQRT_2 {
                m *= 2.0;
                k -= 1;
            }
            let z = (m - 1.0) / (m + 1.0);
            let z2 = z * z;
            let mut term = z;
            let mut ln_m = 0.0;
            let mut n = 1usize;
            while n <= 23 {
                ln_m += term / (n as f64);
                term *= z2;
                n += 2;
            }
            ln_m *= 2.0;
            let ln_t = ln_m + (k as f64) * core::f64::consts::LN_2;
            let y = 2.4 * ln_t;
            // exp(y) via Taylor series (|y| <= 5.9, scale by 1/16 then square 4x for full f64 accuracy)
            let ys = y / 16.0;
            let mut e = 1.0;
            let mut p = 1.0;
            let mut j = 1usize;
            while j <= 20 {
                p *= ys / (j as f64);
                e += p;
                j += 1;
            }
            e *= e;
            e *= e;
            e *= e;
            e *= e;
            e as f32
        };
        i += 1;
    }
    lut
};

/// Zero-allocation stack evaluation for score-only lending (`with_current`,
/// `with_probe_patch`, `with_apply_patch`, `try_patch`).
#[derive(Clone, Copy, Debug)]
struct ScalarEval {
    score: CvvdpScore,
}

impl Evaluation for ScalarEval {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        [
            Score::new(&SCORE_SPECS[0], self.score.jod),
            Score::new(&SCORE_SPECS[1], self.score.distortion),
        ]
        .into_iter()
    }
}

/// Zero-allocation stack evaluation for spatial lending (`PreparedCvvdpSpatial::with_evaluation`).
struct SpatialBorrowedEval<'a> {
    scores: Option<(f64, f64)>,
    map: &'a [f32],
    size: (u32, u32),
}

impl Evaluation for SpatialBorrowedEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        self.scores.into_iter().flat_map(|(jod, distortion)| {
            [
                Score::new(&SCORE_SPECS[0], jod),
                Score::new(&SCORE_SPECS[1], distortion),
            ]
        })
    }

    fn maps(&self) -> impl Iterator<Item = MapView<'_>> {
        (!self.map.is_empty())
            .then(|| {
                MapView::from_f32(&SPATIAL_MAPS[0], self.map, self.size.0, self.size.1)
                    .expect("native map geometry")
            })
            .into_iter()
    }
}

#[inline]
fn all_finite(slice: &[f32]) -> bool {
    const EXP_MASK: u32 = 0x7f80_0000;
    let (chunks, rem) = slice.as_chunks::<64>();
    for chunk in chunks {
        let mut non_finite = 0u32;
        for &v in chunk {
            non_finite |= u32::from((v.to_bits() & EXP_MASK) == EXP_MASK);
        }
        if non_finite != 0 {
            return false;
        }
    }
    rem.iter().all(|v| v.is_finite())
}

enum PlaneSource<'a> {
    Borrowed(StridedPlanes<'a>),
    Scratch { width: usize, height: usize },
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum DecodeMode {
    SrgbU8,
    SrgbU16,
    SrgbF32,
    LinearPacked,
    LinearPlanar,
    HdrLinearPacked(f32),
    HdrLinearPlanar(f32),
    PqU8,
    PqU16,
    PqF32,
    HlgU8,
    HlgU16,
    HlgF32,
}

#[derive(Clone, Copy, Debug)]
struct AdmittedSpec {
    mode: DecodeMode,
    dkl: DklInput,
    zero_copy_planar: bool,
}

#[inline]
fn map_primaries(primaries: Primaries) -> Option<CvvdpPrimaries> {
    match primaries {
        Primaries::Bt709 => Some(CvvdpPrimaries::Bt709),
        Primaries::DisplayP3 => Some(CvvdpPrimaries::DisplayP3),
        Primaries::Bt2020 => Some(CvvdpPrimaries::Bt2020),
        _ => None,
    }
}

#[inline]
fn dkl_relative(display: DisplayModel, primaries: CvvdpPrimaries) -> DklInput {
    DklInput {
        matrix: primaries.linear_rgb_to_dkl(),
        scale: display.y_peak - display.y_black,
        bias: display.y_black + display.y_refl,
    }
}

#[inline]
fn dkl_absolute(primaries: CvvdpPrimaries) -> DklInput {
    DklInput {
        matrix: primaries.linear_rgb_to_dkl(),
        scale: 1.0,
        bias: 0.0,
    }
}

fn classify_planar_color(
    color: Option<&ColorSpace>,
    has_hdr: bool,
    display: DisplayModel,
) -> MetricResult<AdmittedSpec> {
    let Some(ColorSpace::Rgb {
        primaries,
        transfer: Transfer::Linear,
        range: SignalRange::Full,
        alpha: AlphaMode::None,
        diffuse_white,
        ..
    }) = color
    else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    };
    let Some(cp) = map_primaries(*primaries) else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    };
    match (display.eotf, *diffuse_white) {
        (Eotf::Srgb, None) if !has_hdr => Ok(AdmittedSpec {
            mode: DecodeMode::LinearPlanar,
            dkl: dkl_relative(display, cp),
            zero_copy_planar: true,
        }),
        // `Eotf::Linear` presets (`standard_hdr_linear*`) take physical cd/m²
        // clamped to `[max(0.005, y_black), y_peak] + y_refl` (matching
        // `Cvvdp::score_f32` / pycvvdp). Require an explicit `DiffuseWhite`
        // anchor so unanchored SDR linear `[0, 1]` is never silently relabeled
        // as `1500` or `10000` cd/m².
        (Eotf::Linear, Some(dw)) => Ok(AdmittedSpec {
            mode: DecodeMode::HdrLinearPlanar(dw.nits()),
            dkl: dkl_absolute(cp),
            zero_copy_planar: false,
        }),
        _ => fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    }
}

fn classify_layout(
    layout: &FrameLayoutSpec,
    orientation: Orientation,
    has_hdr: bool,
    display: DisplayModel,
) -> MetricResult<AdmittedSpec> {
    if orientation != Orientation::Identity {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    match layout {
        FrameLayoutSpec::Packed(fmt) => {
            let ColorSpace::Rgb {
                primaries,
                transfer,
                range,
                alpha,
                diffuse_white,
                ..
            } = *fmt.color()
            else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            };
            if range != SignalRange::Full || alpha != AlphaMode::None {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            }
            let Some(cp) = map_primaries(primaries) else {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            };
            match (display.eotf, transfer, fmt.layout(), primaries) {
                (Eotf::Srgb, Transfer::Srgb, SampleLayout::RGB8, _)
                    if !has_hdr && diffuse_white.is_none() =>
                {
                    Ok(AdmittedSpec {
                        mode: DecodeMode::SrgbU8,
                        dkl: dkl_relative(display, cp),
                        zero_copy_planar: false,
                    })
                }
                (Eotf::Srgb, Transfer::Srgb, SampleLayout::RGB16, _)
                    if !has_hdr && diffuse_white.is_none() =>
                {
                    Ok(AdmittedSpec {
                        mode: DecodeMode::SrgbU16,
                        dkl: dkl_relative(display, cp),
                        zero_copy_planar: false,
                    })
                }
                (Eotf::Srgb, Transfer::Srgb, SampleLayout::RGBF32, _)
                    if !has_hdr && diffuse_white.is_none() =>
                {
                    Ok(AdmittedSpec {
                        mode: DecodeMode::SrgbF32,
                        dkl: dkl_relative(display, cp),
                        zero_copy_planar: false,
                    })
                }
                (Eotf::Srgb, Transfer::Linear, SampleLayout::RGBF32, _)
                    if !has_hdr && diffuse_white.is_none() =>
                {
                    Ok(AdmittedSpec {
                        mode: DecodeMode::LinearPacked,
                        dkl: dkl_relative(display, cp),
                        zero_copy_planar: false,
                    })
                }
                // ST 2084 PQ encodes absolute cd/m²; cLLI/mDCV and diffuse_white
                // metadata do not alter the PQ code-value-to-luminance curve.
                (Eotf::Pq, Transfer::Pq, SampleLayout::RGB8, _) => Ok(AdmittedSpec {
                    mode: DecodeMode::PqU8,
                    dkl: dkl_absolute(cp),
                    zero_copy_planar: false,
                }),
                (Eotf::Pq, Transfer::Pq, SampleLayout::RGB16, _) => Ok(AdmittedSpec {
                    mode: DecodeMode::PqU16,
                    dkl: dkl_absolute(cp),
                    zero_copy_planar: false,
                }),
                (Eotf::Pq, Transfer::Pq, SampleLayout::RGBF32, _) => Ok(AdmittedSpec {
                    mode: DecodeMode::PqF32,
                    dkl: dkl_absolute(cp),
                    zero_copy_planar: false,
                }),
                // `kernels::color::apply_hlg_ootf` uses BT.2020 luminance weights
                // `(0.2627, 0.6780, 0.0593)`, so admit BT.2020 scene-referred HLG only.
                (
                    Eotf::Hlg,
                    Transfer::Hlg(HlgMode::Scene),
                    SampleLayout::RGB8,
                    Primaries::Bt2020,
                ) if diffuse_white.is_none() => Ok(AdmittedSpec {
                    mode: DecodeMode::HlgU8,
                    dkl: dkl_absolute(cp),
                    zero_copy_planar: false,
                }),
                (
                    Eotf::Hlg,
                    Transfer::Hlg(HlgMode::Scene),
                    SampleLayout::RGB16,
                    Primaries::Bt2020,
                ) if diffuse_white.is_none() => Ok(AdmittedSpec {
                    mode: DecodeMode::HlgU16,
                    dkl: dkl_absolute(cp),
                    zero_copy_planar: false,
                }),
                (
                    Eotf::Hlg,
                    Transfer::Hlg(HlgMode::Scene),
                    SampleLayout::RGBF32,
                    Primaries::Bt2020,
                ) if diffuse_white.is_none() => Ok(AdmittedSpec {
                    mode: DecodeMode::HlgF32,
                    dkl: dkl_absolute(cp),
                    zero_copy_planar: false,
                }),
                // `Eotf::Linear` presets take physical cd/m²; require explicit
                // `DiffuseWhite` anchor (e.g. `DiffuseWhite::BT2408` = 203 nits,
                // or `DiffuseWhite::new(1.0)` for pre-scaled cd/m²).
                (Eotf::Linear, Transfer::Linear, SampleLayout::RGBF32, _) => {
                    let Some(dw) = diffuse_white else {
                        return fail(
                            MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY),
                        );
                    };
                    Ok(AdmittedSpec {
                        mode: DecodeMode::HdrLinearPacked(dw.nits()),
                        dkl: dkl_absolute(cp),
                        zero_copy_planar: false,
                    })
                }
                _ => fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
            }
        }
        FrameLayoutSpec::Planar(p) => {
            if p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.signal_range().is_some_and(|r| r != SignalRange::Full)
                || p.alpha_mode().is_some_and(|a| a != AlphaMode::None)
                || p.planes()[0] != PlaneFormat::new(PlaneRole::R, SampleType::F32)
                || p.planes()[1] != PlaneFormat::new(PlaneRole::G, SampleType::F32)
                || p.planes()[2] != PlaneFormat::new(PlaneRole::B, SampleType::F32)
            {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            }
            classify_planar_color(p.color(), has_hdr, display)
        }
        _ => fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    }
}

fn validate_cvvdp_spec(
    spec: &FrameSpec,
    min_size: (u32, u32),
    display: DisplayModel,
) -> MetricResult<AdmittedSpec> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if spec.orientation() != Orientation::Identity {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    let admitted = classify_layout(spec.layout(), spec.orientation(), spec.has_hdr(), display)?;
    if w < min_size.0 || h < min_size.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    Ok(admitted)
}

#[inline]
fn validate_frame_geometry(frame: &FrameView<'_>, opts: EvalOpts<'_>) -> MetricResult<(u32, u32)> {
    opts.checkpoint()?;
    let (w, h) = frame.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if opts
        .max_pixels()
        .is_some_and(|cap| u64::from(w) * u64::from(h) > cap)
    {
        return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
    }
    if matches!(opts.map_request(), MapRequest::Named("")) {
        return fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY));
    }
    let identity = match frame {
        FrameView::Packed(p) => p.orientation().is_identity(),
        FrameView::Planar(p) => p.orientation().is_identity(),
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    };
    if !identity {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    Ok((w, h))
}

fn classify_frame(
    frame: &FrameView<'_>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    display: DisplayModel,
) -> MetricResult<AdmittedSpec> {
    let (w, h) = validate_frame_geometry(frame, opts)?;
    let has_hdr = !frame.hdr().is_empty();
    let admitted = match frame {
        FrameView::Packed(p) => classify_layout(
            &FrameLayoutSpec::Packed(p.format().clone()),
            p.orientation(),
            has_hdr,
            display,
        )?,
        FrameView::Planar(p) => {
            if p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.effective_range().is_some_and(|r| r != SignalRange::Full)
                || p.effective_alpha().is_some_and(|a| a != AlphaMode::None)
                || !p.planes().iter().enumerate().all(|(i, v)| {
                    v.width() == w
                        && v.height() == h
                        && v.format()
                            == PlaneFormat::new(
                                [PlaneRole::R, PlaneRole::G, PlaneRole::B][i],
                                SampleType::F32,
                            )
                })
            {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            }
            classify_planar_color(p.color(), has_hdr, display)?
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    };
    if w < min_size.0 || h < min_size.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    Ok(admitted)
}

#[inline]
fn read_u16_ne(b: &[u8], off: usize) -> u16 {
    u16::from_ne_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_f32_ne(b: &[u8], off: usize) -> f32 {
    f32::from_ne_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn linear_max_abs(dkl: DklInput) -> f32 {
    f32::MAX / (dkl.scale.abs().max(1.0) * 8.0)
}

#[inline]
fn all_linear_dkl_safe(slice: &[f32], max_abs: f32) -> bool {
    all_finite(slice) && slice.iter().all(|v| v.abs() <= max_abs)
}

fn extract_into_scratch<'a>(
    frame: &FrameView<'a>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    display: DisplayModel,
    scratch: &mut [Vec<f32>; 3],
) -> MetricResult<(PlaneSource<'a>, DklInput)> {
    let admitted = classify_frame(frame, opts, min_size, display)?;
    let (w, h) = frame.size();
    let (w, h) = (w as usize, h as usize);
    let max_lin = linear_max_abs(admitted.dkl);
    if admitted.mode == DecodeMode::LinearPlanar
        && let FrameView::Planar(p) = frame
    {
        let ps = p.planes();
        if let (Ok(g0), Ok(g1), Ok(g2)) = (
            ps[0].try_sample_grid::<f32>(),
            ps[1].try_sample_grid::<f32>(),
            ps[2].try_sample_grid::<f32>(),
        ) {
            for g in [&g0, &g1, &g2] {
                for y in 0..h as u32 {
                    if y & 63 == 0 {
                        opts.checkpoint()?;
                    }
                    if !all_linear_dkl_safe(g.row(y), max_lin) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                }
            }
            return Ok((
                PlaneSource::Borrowed(StridedPlanes::Grids([g0, g1, g2])),
                admitted.dkl,
            ));
        }
    }

    let n = w.checked_mul(h).ok_or_else(|| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    for buf in scratch.iter_mut() {
        buf.clear();
        buf.try_reserve(n).map_err(|e| {
            zenpsy_api::whereat::at(
                MetricError::from_detail(ErrorKind::Resource, e).with_metric(FAMILY),
            )
        })?;
    }
    match (admitted.mode, frame) {
        (DecodeMode::SrgbU8, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<3>().0.iter().take(w) {
                    scratch[0].push(SRGB_LUT[usize::from(px[0])]);
                    scratch[1].push(SRGB_LUT[usize::from(px[1])]);
                    scratch[2].push(SRGB_LUT[usize::from(px[2])]);
                }
            }
        }
        (DecodeMode::SrgbU16, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<6>().0.iter().take(w) {
                    scratch[0].push(srgb_eotf_scalar(f32::from(read_u16_ne(px, 0)) / 65_535.0));
                    scratch[1].push(srgb_eotf_scalar(f32::from(read_u16_ne(px, 2)) / 65_535.0));
                    scratch[2].push(srgb_eotf_scalar(f32::from(read_u16_ne(px, 4)) / 65_535.0));
                }
            }
        }
        (DecodeMode::SrgbF32, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(srgb_eotf_scalar(r.clamp(0.0, 1.0)));
                    scratch[1].push(srgb_eotf_scalar(g.clamp(0.0, 1.0)));
                    scratch[2].push(srgb_eotf_scalar(b.clamp(0.0, 1.0)));
                }
            }
        }
        (DecodeMode::LinearPacked, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    if !(r.is_finite() && g.is_finite() && b.is_finite())
                        || r.abs() > max_lin
                        || g.abs() > max_lin
                        || b.abs() > max_lin
                    {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(r);
                    scratch[1].push(g);
                    scratch[2].push(b);
                }
            }
        }
        (DecodeMode::PqU8, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<3>().0.iter().take(w) {
                    let (lr, lg, lb) = encoded_to_cd_m2(
                        f32::from(px[0]) / 255.0,
                        f32::from(px[1]) / 255.0,
                        f32::from(px[2]) / 255.0,
                        display,
                    );
                    scratch[0].push(lr);
                    scratch[1].push(lg);
                    scratch[2].push(lb);
                }
            }
        }
        (DecodeMode::PqU16, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<6>().0.iter().take(w) {
                    let (lr, lg, lb) = encoded_to_cd_m2(
                        f32::from(read_u16_ne(px, 0)) / 65_535.0,
                        f32::from(read_u16_ne(px, 2)) / 65_535.0,
                        f32::from(read_u16_ne(px, 4)) / 65_535.0,
                        display,
                    );
                    scratch[0].push(lr);
                    scratch[1].push(lg);
                    scratch[2].push(lb);
                }
            }
        }
        (DecodeMode::PqF32, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    let (lr, lg, lb) = encoded_to_cd_m2(
                        r.clamp(0.0, 1.0),
                        g.clamp(0.0, 1.0),
                        b.clamp(0.0, 1.0),
                        display,
                    );
                    if !(lr.is_finite() && lg.is_finite() && lb.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(lr);
                    scratch[1].push(lg);
                    scratch[2].push(lb);
                }
            }
        }
        (DecodeMode::HlgU8, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<3>().0.iter().take(w) {
                    let (lr, lg, lb) = encoded_to_cd_m2(
                        f32::from(px[0]) / 255.0,
                        f32::from(px[1]) / 255.0,
                        f32::from(px[2]) / 255.0,
                        display,
                    );
                    scratch[0].push(lr);
                    scratch[1].push(lg);
                    scratch[2].push(lb);
                }
            }
        }
        (DecodeMode::HlgU16, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<6>().0.iter().take(w) {
                    let (lr, lg, lb) = encoded_to_cd_m2(
                        f32::from(read_u16_ne(px, 0)) / 65_535.0,
                        f32::from(read_u16_ne(px, 2)) / 65_535.0,
                        f32::from(read_u16_ne(px, 4)) / 65_535.0,
                        display,
                    );
                    scratch[0].push(lr);
                    scratch[1].push(lg);
                    scratch[2].push(lb);
                }
            }
        }
        (DecodeMode::HlgF32, FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    let (lr, lg, lb) = encoded_to_cd_m2(
                        r.clamp(0.0, 1.0),
                        g.clamp(0.0, 1.0),
                        b.clamp(0.0, 1.0),
                        display,
                    );
                    if !(lr.is_finite() && lg.is_finite() && lb.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(lr);
                    scratch[1].push(lg);
                    scratch[2].push(lb);
                }
            }
        }
        (DecodeMode::HdrLinearPacked(scale_nits), FrameView::Packed(p)) => {
            for y in 0..h as u32 {
                if y & 63 == 0 {
                    opts.checkpoint()?;
                }
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    let (nr, ng, nb) = (r * scale_nits, g * scale_nits, b * scale_nits);
                    if !(r.is_finite()
                        && g.is_finite()
                        && b.is_finite()
                        && nr.is_finite()
                        && ng.is_finite()
                        && nb.is_finite())
                    {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(display.eotf.forward(
                        nr,
                        display.y_peak,
                        display.y_black,
                        display.y_refl,
                    ));
                    scratch[1].push(display.eotf.forward(
                        ng,
                        display.y_peak,
                        display.y_black,
                        display.y_refl,
                    ));
                    scratch[2].push(display.eotf.forward(
                        nb,
                        display.y_peak,
                        display.y_black,
                        display.y_refl,
                    ));
                }
            }
        }
        (DecodeMode::HdrLinearPlanar(scale_nits), FrameView::Planar(p)) => {
            let ps = p.planes();
            for c in 0..3 {
                if let Ok(grid) = ps[c].try_sample_grid::<f32>() {
                    for y in 0..h as u32 {
                        if y & 63 == 0 {
                            opts.checkpoint()?;
                        }
                        for &v in grid.row(y) {
                            let nits = v * scale_nits;
                            if !(v.is_finite() && nits.is_finite()) {
                                return fail(
                                    MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY),
                                );
                            }
                            scratch[c].push(display.eotf.forward(
                                nits,
                                display.y_peak,
                                display.y_black,
                                display.y_refl,
                            ));
                        }
                    }
                } else {
                    for y in 0..h as u32 {
                        if y & 63 == 0 {
                            opts.checkpoint()?;
                        }
                        let row = ps[c].row(y);
                        for chunk in row.as_chunks::<4>().0.iter().take(w) {
                            let v = read_f32_ne(chunk, 0);
                            let nits = v * scale_nits;
                            if !(v.is_finite() && nits.is_finite()) {
                                return fail(
                                    MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY),
                                );
                            }
                            scratch[c].push(display.eotf.forward(
                                nits,
                                display.y_peak,
                                display.y_black,
                                display.y_refl,
                            ));
                        }
                    }
                }
            }
        }
        (DecodeMode::LinearPlanar, FrameView::Planar(p)) => {
            let ps = p.planes();
            for c in 0..3 {
                if let Ok(grid) = ps[c].try_sample_grid::<f32>() {
                    for y in 0..h as u32 {
                        if y & 63 == 0 {
                            opts.checkpoint()?;
                        }
                        let row = grid.row(y);
                        if !all_linear_dkl_safe(row, max_lin) {
                            return fail(
                                MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY),
                            );
                        }
                        scratch[c].extend_from_slice(row);
                    }
                } else {
                    for y in 0..h as u32 {
                        if y & 63 == 0 {
                            opts.checkpoint()?;
                        }
                        let row = ps[c].row(y);
                        for chunk in row.as_chunks::<4>().0.iter().take(w) {
                            let v = read_f32_ne(chunk, 0);
                            if !v.is_finite() || v.abs() > max_lin {
                                return fail(
                                    MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY),
                                );
                            }
                            scratch[c].push(v);
                        }
                    }
                }
            }
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    }
    Ok((
        PlaneSource::Scratch {
            width: w,
            height: h,
        },
        admitted.dkl,
    ))
}

fn with_planes<T>(
    frame: &FrameView<'_>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    display: DisplayModel,
    scratch: &mut [Vec<f32>; 3],
    f: impl FnOnce(StridedPlanes<'_>, DklInput) -> MetricResult<T>,
) -> MetricResult<T> {
    match extract_into_scratch(frame, opts, min_size, display, scratch)? {
        (PlaneSource::Borrowed(planes), dkl) => f(planes, dkl),
        (PlaneSource::Scratch { width, height }, dkl) => {
            let planes = native(LinearPlanes::new(
                [&scratch[0], &scratch[1], &scratch[2]],
                width,
                height,
                width,
            ))?;
            f(StridedPlanes::Uniform(planes), dkl)
        }
    }
}

fn build_assessment(score: CvvdpScore) -> MetricResult<Assessment> {
    Assessment::new(&SCORE_SPECS, vec![score.jod, score.distortion], Vec::new())
}

fn reject_maps(opts: EvalOpts<'_>) -> MetricResult<()> {
    if opts.skip_scores() && !opts.diagnostics() {
        return fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY));
    }
    helpers::validate_map_request(opts, core::iter::empty()).map_err(tag_family)
}

fn to_rect(r: PixelRect) -> Rect {
    Rect::new(
        r.x as usize,
        r.y as usize,
        (r.x + r.width) as usize,
        (r.y + r.height) as usize,
    )
}

/// Configured ColorVideoVDP `zenpsy-api` metric for a specific display preset.
#[derive(Clone, Copy, Debug)]
pub struct Cvvdp {
    preset: DisplayPreset,
}

impl Default for Cvvdp {
    fn default() -> Self {
        Self::new(DisplayPreset::Standard4k)
    }
}

impl Cvvdp {
    /// Configure ColorVideoVDP for `preset`.
    pub const fn new(preset: DisplayPreset) -> Self {
        Self { preset }
    }

    /// Active viewing display preset.
    pub const fn preset(&self) -> DisplayPreset {
        self.preset
    }
}

/// ColorVideoVDP prepared scoring with optional native spatial distortion maps.
///
/// Uses the canonical CPU pipeline and caches the reference pyramid. Its JOD
/// score and spatial output come from the same pipeline. Use [`Cvvdp`] for
/// incremental patch sessions.
#[derive(Clone, Copy, Debug)]
pub struct CvvdpSpatial {
    preset: DisplayPreset,
}

impl Default for CvvdpSpatial {
    fn default() -> Self {
        Self::new(DisplayPreset::Standard4k)
    }
}

impl CvvdpSpatial {
    /// Select the viewing display and geometry for spatial scoring.
    pub const fn new(preset: DisplayPreset) -> Self {
        Self { preset }
    }
}

/// Owned canonical CPU reference cache for [`CvvdpSpatial`] (`Send + Sync`).
///
/// [`WarmReference::evaluate_shared`] scores candidates concurrently across
/// threads against the immutable cached reference without internal locking
/// (allocating per-call candidate scratch).
pub struct PreparedCvvdpSpatial {
    scorer: NativeCvvdp,
    size: (u32, u32),
    scratch: [Vec<f32>; 3],
}

const MIN_DIM: (u32, u32) = (8, 8);
const MAX_DIM: u32 = 65_536;
const PATCH_HALO_PX: u32 = 64;

#[inline]
fn tag_family(e: zenpsy_api::whereat::At<MetricError>) -> zenpsy_api::whereat::At<MetricError> {
    helpers::context(e, FAMILY)
}

#[inline]
fn check_dims(w: u32, h: u32, query: &ResourceQuery<'_>, min: (u32, u32)) -> MetricResult<u64> {
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if w < min.0 || h < min.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    if w > MAX_DIM || h > MAX_DIM {
        return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
    }
    let px = u64::from(w).checked_mul(u64::from(h)).ok_or_else(|| {
        zenpsy_api::whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    if query.max_pixels().is_some_and(|cap| px > cap) {
        return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
    }
    Ok(px)
}

#[inline]
fn check_map_request(req: MapRequest<'_>, allowed: &[&str]) -> MetricResult<bool> {
    match req {
        MapRequest::None => Ok(false),
        MapRequest::Named("") => {
            fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY))
        }
        MapRequest::NamedSet(ks) if ks.is_empty() || ks.iter().any(|k| k.is_empty()) => {
            fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY))
        }
        MapRequest::Native if !allowed.is_empty() => Ok(true),
        MapRequest::Named(k) if allowed.contains(&k) => Ok(true),
        MapRequest::NamedSet(ks) if ks.iter().all(|k| allowed.contains(k)) => Ok(true),
        _ => fail(MetricError::new(ErrorKind::NoMap).with_metric(FAMILY)),
    }
}

/// Exact heap bytes allocated by `extract_into_scratch` for `admitted` (`(w, h)`).
#[inline]
fn unpack_bytes(spec: &FrameSpec, admitted: AdmittedSpec, w: usize, h: usize) -> u64 {
    if admitted.zero_copy_planar && spec.storage() != StorageKind::Banded {
        return 0;
    }
    let n =
        crate::incremental::plan::vec_grow_once(w.saturating_mul(h), core::mem::size_of::<f32>())
            as u64;
    3u64.saturating_mul(n)
        .saturating_mul(core::mem::size_of::<f32>() as u64)
}

#[inline]
const fn owned_assessment_score_bytes(n_scores: usize) -> u64 {
    (n_scores * size_of::<(ScoreSpec, f64)>()) as u64
}

#[inline]
const fn spatial_output_bytes(px: u64, want_map: bool) -> u64 {
    let map = if want_map {
        px.saturating_mul(core::mem::size_of::<f32>() as u64)
            .saturating_add(core::mem::size_of::<MapData>() as u64)
    } else {
        0
    };
    map.saturating_add(owned_assessment_score_bytes(SCORE_SPECS.len()))
}

#[inline]
const fn wall_ms(px: u64, ns_per_px: u32) -> u64 {
    let ms = (px as u128)
        .saturating_mul(ns_per_px as u128)
        .div_ceil(1_000_000);
    if ms == 0 {
        1
    } else if ms > u64::MAX as u128 {
        u64::MAX
    } else {
        ms as u64
    }
}

#[inline]
fn spatial_pool_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        if rayon::current_thread_index().is_some() {
            return rayon::current_num_threads();
        }
        let configured = std::env::var("RAYON_NUM_THREADS")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .or_else(|| {
                std::env::var("RAYON_RS_NUM_CPUS")
                    .ok()
                    .and_then(|value| value.parse().ok())
            });
        configured
            .filter(|&threads| threads != 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism().map_or(1, core::num::NonZeroUsize::get)
            })
            .min(rayon::max_num_threads())
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

#[inline]
const fn spatial_context_init(threads: usize, use_parallel: bool) -> MemoryFootprint {
    if use_parallel {
        let threads = threads as u64;
        MemoryFootprint::host_only(MemoryAmount::bounded(
            5_000 + 7_150 * threads,
            8_192 + 8_192 * threads,
        ))
    } else {
        MemoryFootprint::ZERO
    }
}

fn plan_spatial(
    display: DisplayModel,
    ppd: f32,
    op: OperationKind,
    query: &ResourceQuery<'_>,
    bound: Option<(u32, u32, usize)>,
) -> MetricResult<ResourcePlan> {
    let (ref_admitted, cand_admitted) = match op {
        OperationKind::Evaluate => (
            Some(validate_cvvdp_spec(query.reference(), MIN_DIM, display)?),
            Some(validate_cvvdp_spec(
                query.effective_candidate(),
                MIN_DIM,
                display,
            )?),
        ),
        OperationKind::PrepareReference => (
            Some(validate_cvvdp_spec(query.reference(), MIN_DIM, display)?),
            None,
        ),
        OperationKind::WarmEvaluate => (
            None,
            Some(validate_cvvdp_spec(
                query.effective_candidate(),
                MIN_DIM,
                display,
            )?),
        ),
        _ => return fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY)),
    };

    let want_map = check_map_request(query.map_request(), &[MAP_KEY])?;
    // CvvdpSpatial uses Rayon's global pool and cannot cap it to an arbitrary
    // n > 1 without spawning more than n workers; running serially for any
    // explicit ceiling obeys `threads <= n` without initializing Rayon.
    let force_serial = query.max_threads().is_some();
    let use_parallel = cfg!(feature = "parallel") && !force_serial;
    let pool_threads = if use_parallel {
        spatial_pool_threads()
    } else {
        1
    };
    let est_t = pool_threads.min(32);
    // The fixed partition caps simultaneous band work at 32 even in
    // an explicitly configured caller pool.
    let bnd_t = if use_parallel { 32 } else { 1 };
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let ctx = spatial_context_init(pool_threads, use_parallel);
    let owned = matches!(query.delivery(), OutputDelivery::Owned);
    let temp_scores = if owned || op == OperationKind::Evaluate {
        (SCORE_SPECS.len() * size_of::<f64>()) as u64
    } else {
        0
    };

    match op {
        OperationKind::PrepareReference => {
            let r = query.reference();
            let px = check_dims(r.width(), r.height(), query, MIN_DIM)?;
            let (w, h) = (r.width() as usize, r.height() as usize);
            let n_levels = crate::incremental::plan::band_count(ppd, w, h);
            let ret = crate::scratch::plan::spatial_retained_bytes(w, h, n_levels);
            let (pe, pb) = crate::scratch::plan::spatial_prepare_peak_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(r, ref_admitted.unwrap(), w, h),
                est_t,
                bnd_t,
            );
            let prep_amt = MemoryAmount::bounded(pe.max(ret), pb.max(ret));
            Ok(ResourcePlan::modeled(op)
                .with_context_init(ctx)
                .with_prepare_peak(MemoryFootprint::host_only(prep_amt))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::Exact(ret)))
                .with_max_scaling_threads(bnd_t as u16)
                .with_wall_ms(wall_ms(px, 8)))
        }
        OperationKind::WarmEvaluate => {
            let c = query.effective_candidate();
            let px = check_dims(c.width(), c.height(), query, MIN_DIM)?;
            let (w, h) = (c.width() as usize, c.height() as usize);
            let n_levels = if let Some((bw, bh, nl)) = bound {
                if (bw, bh) != c.size() {
                    return fail(
                        MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY),
                    );
                }
                nl
            } else {
                crate::incremental::plan::band_count(ppd, w, h)
            };
            let (se, sb) = crate::scratch::plan::spatial_warm_eval_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(c, cand_admitted.unwrap(), w, h),
                want_map,
                temp_scores,
                est_t,
                bnd_t,
            );
            // `evaluate_shared(&self)` (and `evaluate(&mut self)` after
            // `release_scratch`) allocate fresh candidate-side buffers rather
            // than reusing the retained candidate slots. Include them in the
            // upper bound unconditionally and in the estimate whenever
            // `concurrency > 1` (concurrent lanes must use `evaluate_shared`).
            let shared_cand = crate::scratch::plan::spatial_shared_candidate_bytes(w, h, n_levels);
            let se = if query.concurrency().get() > 1 {
                se.saturating_add(shared_cand)
            } else {
                se
            };
            let sb = sb.saturating_add(shared_cand);
            let out_bytes = if owned {
                spatial_output_bytes(px, want_map)
            } else {
                0
            };
            Ok(ResourcePlan::modeled(op)
                .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(se, sb)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_concurrency(lanes)
                .with_max_scaling_threads(bnd_t as u16)
                .with_wall_ms(wall_ms(px, 20)))
        }
        OperationKind::Evaluate => {
            let (r, c) = (query.reference(), query.effective_candidate());
            let px = check_dims(r.width(), r.height(), query, MIN_DIM)?;
            if r.size() != c.size() {
                return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
            }
            let (w, h) = (r.width() as usize, r.height() as usize);
            let n_levels = crate::incremental::plan::band_count(ppd, w, h);
            let ret = crate::scratch::plan::spatial_retained_bytes(w, h, n_levels);
            let (pe, pb) = crate::scratch::plan::spatial_prepare_peak_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(r, ref_admitted.unwrap(), w, h),
                est_t,
                bnd_t,
            );
            let (se, sb) = crate::scratch::plan::spatial_warm_eval_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(c, cand_admitted.unwrap(), w, h),
                want_map,
                temp_scores,
                est_t,
                bnd_t,
            );
            let output = spatial_output_bytes(px, want_map);
            let (out_bytes, scratch_result) = if owned { (output, 0) } else { (0, output) };
            let cold_est = pe.max(ret.saturating_add(se).saturating_add(scratch_result));
            let cold_bnd = pb.max(ret.saturating_add(sb).saturating_add(scratch_result));
            Ok(ResourcePlan::modeled(op)
                .with_context_init(ctx)
                .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::bounded(
                    cold_est, cold_bnd,
                )))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_concurrency(lanes)
                .with_max_scaling_threads(bnd_t as u16)
                .with_wall_ms(wall_ms(px, 28)))
        }
        _ => unreachable!(),
    }
}

fn plan_incremental(
    display: DisplayModel,
    ppd: f32,
    op: OperationKind,
    query: &ResourceQuery<'_>,
    bound: Option<(u32, u32, usize)>,
) -> MetricResult<ResourcePlan> {
    let (ref_admitted, cand_admitted) = match op {
        OperationKind::Evaluate => (
            Some(validate_cvvdp_spec(query.reference(), MIN_DIM, display)?),
            Some(validate_cvvdp_spec(
                query.effective_candidate(),
                MIN_DIM,
                display,
            )?),
        ),
        OperationKind::PrepareReference => (
            Some(validate_cvvdp_spec(query.reference(), MIN_DIM, display)?),
            None,
        ),
        OperationKind::WarmEvaluate | OperationKind::PreparePatchSession => (
            None,
            Some(validate_cvvdp_spec(
                query.effective_candidate(),
                MIN_DIM,
                display,
            )?),
        ),
        OperationKind::PatchProbe { .. } => (
            None,
            Some(validate_cvvdp_spec(
                query.effective_candidate(),
                (1, 1),
                display,
            )?),
        ),
        _ => return fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY)),
    };

    let _ = check_map_request(query.map_request(), &[])?;
    // Native cold incremental scores fault in code and allocator pages.
    // The Linux calibration observed up to 504 KiB beyond the exact heap
    // plan on 64x64–2560x1440 inputs. Charge it once at startup.
    let runtime = if cfg!(target_family = "wasm") {
        MemoryFootprint::ZERO
    } else {
        MemoryFootprint::host_only(MemoryAmount::bounded(0, 1024 * 1024))
    };
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let owned = matches!(query.delivery(), OutputDelivery::Owned);
    let out_bytes = if owned {
        owned_assessment_score_bytes(SCORE_SPECS.len())
    } else {
        0
    };
    let score_scratch = if owned || op == OperationKind::Evaluate {
        (SCORE_SPECS.len() * size_of::<f64>()) as u64
    } else {
        0
    };

    match op {
        OperationKind::PrepareReference => {
            let r = query.reference();
            let px = check_dims(r.width(), r.height(), query, MIN_DIM)?;
            let (w, h) = (r.width() as usize, r.height() as usize);
            let n_levels = crate::incremental::plan::band_count(ppd, w, h);
            let ret = crate::incremental::plan::ref_retained_bytes(w, h, n_levels);
            let prep = crate::incremental::plan::ref_prepare_peak_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(r, ref_admitted.unwrap(), w, h),
            )
            .max(ret);
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::Exact(prep)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::Exact(ret)))
                .with_wall_ms(wall_ms(px, 14)))
        }
        OperationKind::WarmEvaluate => {
            let c = query.effective_candidate();
            let px = check_dims(c.width(), c.height(), query, MIN_DIM)?;
            let (w, h) = (c.width() as usize, c.height() as usize);
            let n_levels = if let Some((bw, bh, nl)) = bound {
                if (bw, bh) != c.size() {
                    return fail(
                        MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY),
                    );
                }
                nl
            } else {
                crate::incremental::plan::band_count(ppd, w, h)
            };
            let eval = crate::incremental::plan::warm_eval_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(c, cand_admitted.unwrap(), w, h),
                score_scratch,
            );
            Ok(ResourcePlan::modeled(op)
                .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::Exact(eval)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_concurrency(lanes)
                .with_wall_ms(wall_ms(px, 17)))
        }
        OperationKind::Evaluate => {
            let (r, c) = (query.reference(), query.effective_candidate());
            let px = check_dims(r.width(), r.height(), query, MIN_DIM)?;
            if r.size() != c.size() {
                return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
            }
            let (w, h) = (r.width() as usize, r.height() as usize);
            let n_levels = crate::incremental::plan::band_count(ppd, w, h);
            let ret = crate::incremental::plan::ref_retained_bytes(w, h, n_levels);
            let prep = crate::incremental::plan::ref_prepare_peak_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(r, ref_admitted.unwrap(), w, h),
            );
            let eval = crate::incremental::plan::warm_eval_bytes(
                w,
                h,
                n_levels,
                unpack_bytes(c, cand_admitted.unwrap(), w, h),
                score_scratch,
            );
            let scratch_result = if owned {
                0
            } else {
                owned_assessment_score_bytes(SCORE_SPECS.len())
            };
            let cold = prep.max(ret.saturating_add(eval).saturating_add(scratch_result));
            Ok(ResourcePlan::modeled(op)
                .with_context_init(runtime)
                .with_eval_scratch(MemoryFootprint::host_only(MemoryAmount::Exact(cold)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_concurrency(lanes)
                .with_wall_ms(wall_ms(px, 31)))
        }
        OperationKind::PreparePatchSession => {
            let base = query.effective_candidate();
            let px = check_dims(base.width(), base.height(), query, MIN_DIM)?;
            let (w, h) = (base.width() as usize, base.height() as usize);
            let n_levels = if let Some((bw, bh, nl)) = bound {
                if (bw, bh) != base.size() {
                    return fail(
                        MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY),
                    );
                }
                nl
            } else {
                crate::incremental::plan::band_count(ppd, w, h)
            };
            let ret = crate::incremental::plan::patch_session_retained_bytes(w, h, n_levels);
            let prep = ret.saturating_add(unpack_bytes(base, cand_admitted.unwrap(), w, h));
            Ok(ResourcePlan::modeled(op)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::Exact(prep)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::Exact(ret)))
                .with_wall_ms(wall_ms(px, 14)))
        }
        OperationKind::PatchProbe { region } => {
            let patch = query.effective_candidate();
            let px = check_dims(region.width, region.height, query, (1, 1))?;
            let (fw, fh, n_levels) = if let Some((bw, bh, nl)) = bound {
                (bw, bh, nl)
            } else {
                let (w, h) = patch.size();
                (
                    w,
                    h,
                    crate::incremental::plan::band_count(ppd, w as usize, h as usize),
                )
            };
            if region.x.checked_add(region.width).is_none_or(|e| e > fw)
                || region.y.checked_add(region.height).is_none_or(|e| e > fh)
                || patch.size() != (region.width, region.height)
            {
                return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
            }
            let probe = crate::incremental::plan::patch_probe_bytes(
                fw as usize,
                fh as usize,
                n_levels,
                to_rect(region),
                unpack_bytes(
                    patch,
                    cand_admitted.unwrap(),
                    region.width as usize,
                    region.height as usize,
                ),
                score_scratch,
            );
            let staged_extra = crate::incremental::plan::staged_checkpoint_bytes(
                fw as usize,
                fh as usize,
                n_levels,
                to_rect(region),
            );
            let scratch = if staged_extra == 0 {
                MemoryAmount::Exact(probe)
            } else {
                MemoryAmount::bounded(probe, probe.saturating_add(staged_extra))
            };
            let halo_px = u64::from(PATCH_HALO_PX).saturating_mul(u64::from(PATCH_HALO_PX));
            Ok(ResourcePlan::modeled(op)
                .with_eval_scratch(MemoryFootprint::host_only(scratch))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_wall_ms(wall_ms(px.saturating_add(halo_px), 17)))
        }
        _ => unreachable!(),
    }
}

fn spatial_options(opts: EvalOpts<'_>) -> MetricResult<()> {
    opts.checkpoint()?;
    if opts.skip_scores() && !opts.diagnostics() {
        return fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY));
    }
    helpers::validate_map_request(opts, [MAP_KEY]).map_err(tag_family)?;
    Ok(())
}

#[inline]
fn spatial_force_serial(opts: EvalOpts<'_>) -> bool {
    opts.max_threads().is_some()
}

impl Metric for CvvdpSpatial {
    type Output = Assessment;

    fn id(&self) -> MetricId {
        MetricId::new(FAMILY, zenpsy_api::implementation!(1))
            .with_variant("spatial")
            .with_reference(alloc::format!("pycvvdp {PYCVVDP_REFERENCE_VERSION}"))
            .with_config("display", self.preset.name())
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        &SPATIAL_MAPS
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn preferred_input_format(&self) -> InputFormatPreference {
        InputFormatPreference::LinearRgbF32Planar
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_spatial(
            self.preset.model(),
            self.preset.geometry().pixels_per_degree(),
            OperationKind::Evaluate,
            query,
            None,
        )
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        self.warm_reference(reference, opts)?
            .evaluate(candidate, opts)
    }
}

impl PrepareReference for CvvdpSpatial {
    type Prepared = PreparedCvvdpSpatial;

    fn reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        if width < MIN_DIM.0 || height < MIN_DIM.1 || width > MAX_DIM || height > MAX_DIM {
            return None;
        }
        let (w, h) = (width as usize, height as usize);
        let n_levels =
            crate::incremental::plan::band_count(self.preset.geometry().pixels_per_degree(), w, h);
        let ret = crate::scratch::plan::spatial_retained_bytes(w, h, n_levels);
        let t = if cfg!(feature = "parallel") { 8 } else { 1 };
        let (scratch, _) =
            crate::scratch::plan::spatial_warm_eval_bytes(w, h, n_levels, 0, false, 0, t, t);
        Some(ReferenceMemory::new(ret, Some(scratch)))
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_spatial(
            self.preset.model(),
            self.preset.geometry().pixels_per_degree(),
            OperationKind::PrepareReference,
            query,
            None,
        )
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        spatial_options(opts)?;
        let (w, h) = reference.size();
        let display = self.preset.model();
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let scorer = crate::par::with_serial(spatial_force_serial(opts), || {
            with_planes(
                reference,
                opts,
                (8, 8),
                display,
                &mut scratch,
                |planes, dkl| {
                    let params = CvvdpParams {
                        display,
                        ..CvvdpParams::default()
                    };
                    let mut scorer = native(NativeCvvdp::with_geometry(
                        w,
                        h,
                        params,
                        self.preset.geometry(),
                    ))?;
                    scorer.warm_linear_reference_strided_with_dkl(planes, dkl);
                    opts.checkpoint()?;
                    Ok(scorer)
                },
            )
        })?;
        Ok(PreparedCvvdpSpatial {
            scorer,
            size: (w, h),
            scratch: [Vec::new(), Vec::new(), Vec::new()],
        })
    }
}

impl WarmReference for PreparedCvvdpSpatial {
    type Output = Assessment;

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        &SPATIAL_MAPS
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.scratch = [Vec::new(), Vec::new(), Vec::new()];
        self.scorer.release_candidate_scratch();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_spatial(
            self.scorer.display(),
            0.0,
            OperationKind::WarmEvaluate,
            query,
            Some((self.size.0, self.size.1, self.scorer.band_count())),
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        spatial_options(opts)?;
        let want_map = opts.map_request().wants_key(MAP_KEY);
        let skip_scores = opts.skip_scores() && want_map;
        let display = self.scorer.display();
        let scorer = &mut self.scorer;
        let (jod, distortion) =
            crate::par::with_serial(spatial_force_serial(opts), || {
                with_planes(
                    candidate,
                    opts,
                    (8, 8),
                    display,
                    &mut self.scratch,
                    |planes, dkl| {
                        native(scorer.score_warm_linear_reference_strided_with_dkl_pair(
                            planes, dkl, want_map,
                        ))
                    },
                )
            })?;
        opts.checkpoint()?;
        let mut maps = Vec::with_capacity(usize::from(want_map));
        if want_map {
            let (w, h) = candidate.size();
            maps.push(MapData::new(
                SPATIAL_MAPS[0].clone(),
                self.scorer.last_diffmap().to_vec(),
                (w as usize, h as usize),
                w as usize,
                MapGrid::new(w, h)?,
            )?);
        }
        if skip_scores {
            Assessment::from_maps(maps)
        } else {
            Assessment::new(
                &SCORE_SPECS,
                vec![f64::from(jod), f64::from(distortion)],
                maps,
            )
        }
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        spatial_options(opts)?;
        let want_map = opts.map_request().wants_key(MAP_KEY);
        let skip_scores = opts.skip_scores() && want_map;
        let display = self.scorer.display();
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let (jod, distortion, diffmap) =
            crate::par::with_serial(spatial_force_serial(opts), || {
                with_planes(
                    candidate,
                    opts,
                    (8, 8),
                    display,
                    &mut scratch,
                    |planes, dkl| {
                        self.scorer.score_warm_shared_strided_with_dkl_pair(
                            planes,
                            dkl,
                            want_map,
                            || opts.checkpoint(),
                        )
                    },
                )
            })?;
        opts.checkpoint()?;
        let mut maps = Vec::with_capacity(usize::from(want_map));
        if let Some(map_vec) = diffmap {
            let (w, h) = candidate.size();
            maps.push(MapData::new(
                SPATIAL_MAPS[0].clone(),
                map_vec,
                (w as usize, h as usize),
                w as usize,
                MapGrid::new(w, h)?,
            )?);
        }
        if skip_scores {
            Assessment::from_maps(maps)
        } else {
            Assessment::new(
                &SCORE_SPECS,
                vec![f64::from(jod), f64::from(distortion)],
                maps,
            )
        }
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        spatial_options(opts)?;
        let want_map = opts.map_request().wants_key(MAP_KEY);
        let skip_scores = opts.skip_scores() && want_map;
        let display = self.scorer.display();
        let scorer = &mut self.scorer;
        let (jod, distortion) =
            crate::par::with_serial(spatial_force_serial(opts), || {
                with_planes(
                    candidate,
                    opts,
                    (8, 8),
                    display,
                    &mut self.scratch,
                    |planes, dkl| {
                        native(scorer.score_warm_linear_reference_strided_with_dkl_pair(
                            planes, dkl, want_map,
                        ))
                    },
                )
            })?;
        opts.checkpoint()?;
        let map = if want_map {
            self.scorer.last_diffmap()
        } else {
            &[]
        };
        let eval = SpatialBorrowedEval {
            scores: (!skip_scores).then_some((f64::from(jod), f64::from(distortion))),
            map,
            size: candidate.size(),
        };
        consumer(&EvaluationRef::new(&eval))
    }
}

/// Owned, input-independent ColorVideoVDP reference pyramid (`Send + Sync`).
pub struct PreparedCvvdp {
    reference: IncrementalRef,
    workspace: FrameWorkspace,
    scratch: [Vec<f32>; 3],
}

/// Stateful full-frame incremental ColorVideoVDP patch session borrowing a
/// [`PreparedCvvdp`]. Overrides [`PatchSession::try_patch`] and implements
/// [`StagedPatchSession`] using in-place checkpointing so committed patches
/// incur zero recomputation and rejected patches restore bit-exact state.
pub struct CvvdpPatchSession<'a> {
    reference: &'a IncrementalRef,
    state: IncrementalState,
    checkpoint: Checkpoint,
    staged_best: Checkpoint,
    patch_buf: [Vec<f32>; 3],
}

impl Metric for Cvvdp {
    type Output = Assessment;

    fn id(&self) -> MetricId {
        MetricId::new(FAMILY, zenpsy_api::implementation!(1))
            .with_reference(alloc::format!("pycvvdp {PYCVVDP_REFERENCE_VERSION}"))
            .with_config("display", self.preset.name())
    }

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn preferred_input_format(&self) -> InputFormatPreference {
        InputFormatPreference::LinearRgbF32Planar
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_incremental(
            self.preset.model(),
            self.preset.geometry().pixels_per_degree(),
            OperationKind::Evaluate,
            query,
            None,
        )
    }

    fn evaluate(
        &mut self,
        reference: &FrameView<'_>,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        reject_maps(opts)?;
        let mut prepared = self.warm_reference(reference, opts)?;
        prepared.evaluate(candidate, opts)
    }
}

impl PrepareReference for Cvvdp {
    type Prepared = PreparedCvvdp;

    fn reference_memory(&self, width: u32, height: u32) -> Option<ReferenceMemory> {
        if width < MIN_DIM.0 || height < MIN_DIM.1 || width > MAX_DIM || height > MAX_DIM {
            return None;
        }
        let (w, h) = (width as usize, height as usize);
        let n_levels =
            crate::incremental::plan::band_count(self.preset.geometry().pixels_per_degree(), w, h);
        let ret = crate::incremental::plan::ref_retained_bytes(w, h, n_levels);
        let scratch = crate::incremental::plan::warm_eval_bytes(w, h, n_levels, 0, 0);
        Some(ReferenceMemory::new(ret, Some(scratch)))
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_incremental(
            self.preset.model(),
            self.preset.geometry().pixels_per_degree(),
            OperationKind::PrepareReference,
            query,
            None,
        )
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let preset = self.preset;
        let display = preset.model();
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let iref = with_planes(
            reference,
            opts,
            (8, 8),
            display,
            &mut scratch,
            |planes, dkl| {
                opts.checkpoint()?;
                native(IncrementalRef::from_preset_strided_with_dkl(
                    preset, planes, dkl,
                ))
            },
        )?;
        opts.checkpoint()?;
        Ok(PreparedCvvdp {
            reference: iref,
            workspace: FrameWorkspace::new(),
            scratch: [Vec::new(), Vec::new(), Vec::new()],
        })
    }
}

impl WarmReference for PreparedCvvdp {
    type Output = Assessment;

    fn score_specs(&self) -> &[ScoreSpec] {
        &SCORE_SPECS
    }

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.workspace = FrameWorkspace::new();
        for v in &mut self.scratch {
            *v = Vec::new();
        }
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_incremental(
            self.reference.display(),
            0.0,
            OperationKind::WarmEvaluate,
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
                self.reference.band_count(),
            )),
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = &self.reference;
        let display = iref.display();
        let ws = &mut self.workspace;
        let score = with_planes(
            candidate,
            opts,
            (8, 8),
            display,
            &mut self.scratch,
            |planes, dkl| {
                opts.checkpoint()?;
                native(ws.compare_strided_with_dkl(iref, planes, dkl))
            },
        )?;
        opts.checkpoint()?;
        build_assessment(score)
    }

    fn evaluate_shared(
        &self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = &self.reference;
        let display = iref.display();
        let mut ws = FrameWorkspace::new();
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let score = with_planes(
            candidate,
            opts,
            (8, 8),
            display,
            &mut scratch,
            |planes, dkl| {
                opts.checkpoint()?;
                native(ws.compare_strided_with_dkl(iref, planes, dkl))
            },
        )?;
        opts.checkpoint()?;
        build_assessment(score)
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = &self.reference;
        let display = iref.display();
        let ws = &mut self.workspace;
        let score = with_planes(
            candidate,
            opts,
            (8, 8),
            display,
            &mut self.scratch,
            |planes, dkl| {
                opts.checkpoint()?;
                native(ws.compare_strided_with_dkl(iref, planes, dkl))
            },
        )?;
        opts.checkpoint()?;
        let eval = ScalarEval { score };
        consumer(&EvaluationRef::new(&eval))
    }
}

impl PreparePatchSession for PreparedCvvdp {
    type Session<'a> = CvvdpPatchSession<'a>;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let (w, h) = (self.reference.width(), self.reference.height());
        let n_levels = self.reference.band_count();
        let ret = crate::incremental::plan::patch_session_retained_bytes(w, h, n_levels);
        // Representative 64x64 probe scratch on a fresh checkpoint.
        let sample_rect = Rect::new(0, 0, w.min(64), h.min(64));
        let scratch =
            crate::incremental::plan::patch_probe_bytes(w, h, n_levels, sample_rect, 0, 0);
        Some(ReferenceMemory::new(ret, Some(scratch)))
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_incremental(
            self.reference.display(),
            0.0,
            OperationKind::PreparePatchSession,
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
                self.reference.band_count(),
            )),
        )
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(PATCH_HALO_PX)
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let display = self.reference.display();
        let mut patch_buf = [Vec::new(), Vec::new(), Vec::new()];
        let state = with_planes(
            baseline,
            opts,
            (8, 8),
            display,
            &mut patch_buf,
            |planes, dkl| {
                opts.checkpoint()?;
                native(IncrementalState::new_strided_with_dkl(
                    &self.reference,
                    planes,
                    dkl,
                ))
            },
        )?;
        for v in &mut patch_buf {
            *v = Vec::new();
        }
        opts.checkpoint()?;
        Ok(CvvdpPatchSession {
            reference: &self.reference,
            state,
            checkpoint: Checkpoint::default(),
            staged_best: Checkpoint::default(),
            patch_buf,
        })
    }
}

fn checked_patch_rect(r: PixelRect, (w, h): (usize, usize)) -> MetricResult<Rect> {
    let x0 = r.x as usize;
    let y0 = r.y as usize;
    let rw = r.width as usize;
    let rh = r.height as usize;
    let Some(x1) = x0.checked_add(rw) else {
        return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
    };
    let Some(y1) = y0.checked_add(rh) else {
        return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
    };
    if rw == 0 || rh == 0 || x1 > w || y1 > h {
        return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
    }
    Ok(Rect::new(x0, y0, x1, y1))
}

struct RollbackGuard<'a> {
    state: &'a mut IncrementalState,
    checkpoint: &'a Checkpoint,
    armed: bool,
}

impl<'a> RollbackGuard<'a> {
    fn new(state: &'a mut IncrementalState, checkpoint: &'a Checkpoint) -> Self {
        Self {
            state,
            checkpoint,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for RollbackGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state.rollback(self.checkpoint);
        }
    }
}

impl PatchSession for CvvdpPatchSession<'_> {
    type Output = Assessment;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.checkpoint.release();
        self.staged_best.release();
        for v in &mut self.patch_buf {
            *v = Vec::new();
        }
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        plan_incremental(
            self.reference.display(),
            0.0,
            OperationKind::PatchProbe { region },
            query,
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
                self.reference.band_count(),
            )),
        )
    }

    fn with_current(
        &self,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        let eval = ScalarEval {
            score: self.state.score(),
        };
        consumer(&EvaluationRef::new(&eval))
    }

    fn reset_candidate(
        &mut self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let display = iref.display();
        let state = with_planes(
            baseline,
            opts,
            (8, 8),
            display,
            &mut self.patch_buf,
            |planes, dkl| {
                opts.checkpoint()?;
                native(IncrementalState::new_strided_with_dkl(iref, planes, dkl))
            },
        )?;
        opts.checkpoint()?;
        self.state = state;
        self.staged_best.clear();
        build_assessment(self.state.score())
    }

    fn probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let rect = checked_patch_rect(region, (iref.width(), iref.height()))?;
        let display = iref.display();
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(
            patch,
            opts,
            (1, 1),
            display,
            &mut self.patch_buf,
            |planes, dkl| {
                let s = native(
                    state.update_patch_checkpointed_strided_with_dkl(iref, rect, planes, cp, dkl),
                )?;
                state.rollback(cp);
                Ok(s)
            },
        )?;
        build_assessment(score)
    }

    fn with_probe_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let rect = checked_patch_rect(region, (iref.width(), iref.height()))?;
        let display = iref.display();
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(
            patch,
            opts,
            (1, 1),
            display,
            &mut self.patch_buf,
            |planes, dkl| {
                let s = native(
                    state.update_patch_checkpointed_strided_with_dkl(iref, rect, planes, cp, dkl),
                )?;
                state.rollback(cp);
                Ok(s)
            },
        )?;
        let eval = ScalarEval { score };
        consumer(&EvaluationRef::new(&eval))
    }

    fn apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let rect = checked_patch_rect(region, (iref.width(), iref.height()))?;
        let display = iref.display();
        let state = &mut self.state;
        let score = with_planes(
            patch,
            opts,
            (1, 1),
            display,
            &mut self.patch_buf,
            |planes, dkl| native(state.update_patch_strided_with_dkl(iref, rect, planes, dkl)),
        )?;
        self.staged_best.clear();
        build_assessment(score)
    }

    fn with_apply_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let rect = checked_patch_rect(region, (iref.width(), iref.height()))?;
        let display = iref.display();
        let state = &mut self.state;
        let score = with_planes(
            patch,
            opts,
            (1, 1),
            display,
            &mut self.patch_buf,
            |planes, dkl| native(state.update_patch_strided_with_dkl(iref, rect, planes, dkl)),
        )?;
        self.staged_best.clear();
        let eval = ScalarEval { score };
        consumer(&EvaluationRef::new(&eval))
    }

    /// Single-pass in-place checkpointed transaction: zero recomputation on
    /// `Commit`, bit-exact rollback on `Rollback` or consumer error.
    fn try_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<PatchDecision>,
    ) -> MetricResult<PatchDecision> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let rect = checked_patch_rect(region, (iref.width(), iref.height()))?;
        let display = iref.display();
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(
            patch,
            opts,
            (1, 1),
            display,
            &mut self.patch_buf,
            |planes, dkl| {
                native(
                    state.update_patch_checkpointed_strided_with_dkl(iref, rect, planes, cp, dkl),
                )
            },
        )?;
        let eval = ScalarEval { score };
        let mut guard = RollbackGuard::new(&mut self.state, &self.checkpoint);
        match decide(&EvaluationRef::new(&eval)) {
            Ok(PatchDecision::Commit) => {
                guard.disarm();
                self.staged_best.clear();
                Ok(PatchDecision::Commit)
            }
            Ok(PatchDecision::Rollback) => Ok(PatchDecision::Rollback),
            Err(e) => Err(e),
        }
    }

    fn as_staged(&self) -> Option<&dyn StagedPatchSession<Output = Self::Output>> {
        Some(self)
    }

    fn as_staged_mut(&mut self) -> Option<&mut dyn StagedPatchSession<Output = Self::Output>> {
        Some(self)
    }
}

impl StagedPatchSession for CvvdpPatchSession<'_> {
    fn has_staged(&self) -> bool {
        self.staged_best.is_active()
    }

    fn stage_patch(
        &mut self,
        region: PixelRect,
        patch: &FrameView<'_>,
        opts: EvalOpts<'_>,
        decide: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<StageDecision>,
    ) -> MetricResult<StageDecision> {
        opts.checkpoint()?;
        reject_maps(opts)?;
        let iref = self.reference;
        let rect = checked_patch_rect(region, (iref.width(), iref.height()))?;
        let display = iref.display();
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(
            patch,
            opts,
            (1, 1),
            display,
            &mut self.patch_buf,
            |planes, dkl| {
                native(
                    state.update_patch_checkpointed_strided_with_dkl(iref, rect, planes, cp, dkl),
                )
            },
        )?;
        let eval = ScalarEval { score };
        let guard = RollbackGuard::new(&mut self.state, &self.checkpoint);
        let result = decide(&EvaluationRef::new(&eval));
        if matches!(result, Ok(StageDecision::KeepAsBest))
            && guard
                .state
                .capture_checkpoint_shape(&self.checkpoint, &mut self.staged_best)
                .is_err()
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        drop(guard);
        result
    }

    fn commit_staged(&mut self) -> MetricResult<()> {
        if !self.staged_best.is_active() {
            return fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY));
        }
        self.state.rollback(&self.staged_best);
        self.staged_best.clear();
        Ok(())
    }

    fn discard_staged(&mut self) {
        self.staged_best.clear();
    }
}
