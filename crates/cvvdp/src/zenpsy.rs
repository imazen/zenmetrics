//! Opt-in `zenpsy-api` adapter for `cvvdp`, exposing deterministic full-frame
//! ColorVideoVDP scoring, reusable prepared references, and single-pass
//! checkpointed incremental [`PatchSession`] RDO with bit-exact rollback.

/// The shared metric contract and its compatible Zenpixels types.
pub use zenpsy_api;

use crate::display::DisplayPreset;
use crate::incremental::{
    Checkpoint, CvvdpScore, FrameWorkspace, IncrementalRef, IncrementalState, LinearPlanes, Rect,
    StridedPlanes,
};
use crate::{Cvvdp as NativeCvvdp, CvvdpParams, Error, PYCVVDP_REFERENCE_VERSION};
use alloc::vec;
use alloc::vec::Vec;
use zenpsy_api::helpers::{self, Assessment, MapData, RgbInput};
use zenpsy_api::zenpixels::PixelRect;
use zenpsy_api::{
    Direction, ErrorKind, EvalOpts, Evaluation, EvaluationRef, FrameView, MapGrid, MapRequest,
    MapView, MemoryAmount, MemoryFootprint, MemoryFormula, Metric, MetricCostProfile, MetricError,
    MetricId, MetricResult, OperationKind, PatchDecision, PatchSession, PreparePatchSession,
    PrepareReference, ReferenceMemory, ResourcePlan, ResourceQuery, ResultMetricExt, ScaleLayout,
    Score, ScoreSpec, WarmReference, fail,
};

const FAMILY: &str = "cvvdp";
/// Primary ColorVideoVDP JOD score key (`10.0` = identical, higher is better).
pub const SCORE_KEY: &str = "cvvdp";
/// Raw pooled ColorVideoVDP distortion key (`0.0` = identical, lower is better).
pub const DISTORTION_KEY: &str = "cvvdp.distortion";

static SCORE_SPECS: [ScoreSpec; 2] = [
    ScoreSpec::new_with_unit(SCORE_KEY, Direction::Higher, "JOD").with_perfect(10.0),
    ScoreSpec::new(DISTORTION_KEY, Direction::Lower).with_perfect(0.0),
];

/// Native per-pixel ColorVideoVDP distortion map key.
pub const MAP_KEY: &str = "diffmap";

static SPATIAL_SCORES: [ScoreSpec; 1] =
    [ScoreSpec::new_with_unit(SCORE_KEY, Direction::Higher, "JOD").with_perfect(10.0)];
static SPATIAL_MAPS: [ScoreSpec; 1] =
    [ScoreSpec::new_with_unit(MAP_KEY, Direction::Lower, "D_px").with_perfect(0.0)];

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
    jod: f64,
    map: &'a [f32],
    size: (u32, u32),
}

impl Evaluation for SpatialBorrowedEval<'_> {
    fn scores(&self) -> impl Iterator<Item = Score<'_>> {
        core::iter::once(Score::new(&SPATIAL_SCORES[0], self.jod))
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

fn extract_into_scratch<'a>(
    frame: &FrameView<'a>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    scratch: &mut [Vec<f32>; 3],
) -> MetricResult<PlaneSource<'a>> {
    let admitted =
        helpers::validate_rgb(frame, opts, min_size).map_err(|e| helpers::context(e, FAMILY))?;
    let (w, h) = frame.size();
    let (w, h) = (w as usize, h as usize);
    if let RgbInput::LinearPlanar(p) = &admitted {
        let ps = p.planes();
        if let (Ok(g0), Ok(g1), Ok(g2)) = (
            ps[0].try_sample_grid::<f32>(),
            ps[1].try_sample_grid::<f32>(),
            ps[2].try_sample_grid::<f32>(),
        ) {
            for g in [&g0, &g1, &g2] {
                for y in 0..h as u32 {
                    if !all_finite(g.row(y)) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                }
            }
            return Ok(PlaneSource::Borrowed(StridedPlanes::Grids([g0, g1, g2])));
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
    match admitted {
        RgbInput::Srgb(p) => {
            for y in 0..h as u32 {
                let row = p.row(y);
                for px in row.as_chunks::<3>().0.iter().take(w) {
                    scratch[0].push(SRGB_LUT[usize::from(px[0])]);
                    scratch[1].push(SRGB_LUT[usize::from(px[1])]);
                    scratch[2].push(SRGB_LUT[usize::from(px[2])]);
                }
            }
        }
        RgbInput::LinearPacked(p) => {
            for y in 0..h as u32 {
                let row = p.row(y);
                for px in row.as_chunks::<12>().0.iter().take(w) {
                    let r = f32::from_ne_bytes([px[0], px[1], px[2], px[3]]);
                    let g = f32::from_ne_bytes([px[4], px[5], px[6], px[7]]);
                    let b = f32::from_ne_bytes([px[8], px[9], px[10], px[11]]);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    scratch[0].push(r);
                    scratch[1].push(g);
                    scratch[2].push(b);
                }
            }
        }
        RgbInput::LinearPlanar(p) => {
            let ps = p.planes();
            for c in 0..3 {
                if let Ok(grid) = ps[c].try_sample_grid::<f32>() {
                    for y in 0..h as u32 {
                        let row = grid.row(y);
                        if !all_finite(row) {
                            return fail(
                                MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY),
                            );
                        }
                        scratch[c].extend_from_slice(row);
                    }
                } else {
                    for y in 0..h as u32 {
                        let row = ps[c].row(y);
                        for chunk in row.as_chunks::<4>().0.iter().take(w) {
                            let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                            if !v.is_finite() {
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
    Ok(PlaneSource::Scratch {
        width: w,
        height: h,
    })
}

fn with_planes<T>(
    frame: &FrameView<'_>,
    opts: EvalOpts<'_>,
    min_size: (u32, u32),
    scratch: &mut [Vec<f32>; 3],
    f: impl FnOnce(StridedPlanes<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    match extract_into_scratch(frame, opts, min_size, scratch)? {
        PlaneSource::Borrowed(planes) => f(planes),
        PlaneSource::Scratch { width, height } => {
            let planes = native(LinearPlanes::new(
                [&scratch[0], &scratch[1], &scratch[2]],
                width,
                height,
                width,
            ))?;
            f(StridedPlanes::Uniform(planes))
        }
    }
}

fn build_assessment(score: CvvdpScore) -> MetricResult<Assessment> {
    Assessment::new(&SCORE_SPECS, vec![score.jod, score.distortion], Vec::new())
}

fn reject_maps(opts: EvalOpts<'_>) -> MetricResult<()> {
    match opts.map_request() {
        MapRequest::None => Ok(()),
        MapRequest::Native | MapRequest::Named(_) => {
            fail(MetricError::new(ErrorKind::NoMap).with_metric(FAMILY))
        }
        _ => fail(MetricError::new(ErrorKind::NoMap).with_metric(FAMILY)),
    }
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

/// Owned canonical CPU reference cache for [`CvvdpSpatial`].
pub struct PreparedCvvdpSpatial {
    scorer: NativeCvvdp,
    size: (u32, u32),
    scratch: [Vec<f32>; 3],
}

// Calibrated externally via `zenpsy_testkit::calibration::calibrate_prepared_metric`.
const SPATIAL_PROFILE: MetricCostProfile =
    MetricCostProfile::new(ScaleLayout::new(16, 8, 0, 1), (8, 8))
        .with_max_dim(65_536)
        .with_threading(
            if cfg!(feature = "parallel") { 8 } else { 1 },
            !cfg!(feature = "parallel"),
        )
        .with_context_init(MemoryFootprint::host_only(MemoryAmount::bounded(
            212_992, 385_024,
        )))
        .with_host_formulas(
            MemoryFormula::ZERO
                .with_fixed(2_771)
                .with_linear(63, 38)
                .with_all_scales_q8(27_073)
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_fixed(1_800)
                .with_linear(33, 33)
                .with_all_scales_q8(20_934)
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_fixed(1_765)
                .with_linear(113, 0)
                .with_all_scales_q8(13_385)
                .with_bound(15, 65_536),
        )
        .with_layout_deltas(
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
        )
        .with_map_deltas(
            MemoryFormula::ZERO
                .with_linear(41, 0)
                .with_all_scales_q8(2_973)
                .with_bound(14, 32_768),
            MemoryFormula::ZERO,
            1024,
        )
        .with_wall_ns_per_px(8, 20);

const INCREMENTAL_PROFILE: MetricCostProfile =
    MetricCostProfile::new(ScaleLayout::new(16, 8, 0, 1), (8, 8))
        .with_max_dim(65_536)
        .with_host_formulas(
            MemoryFormula::ZERO
                .with_fixed(701)
                .with_linear(34, 14)
                .with_all_scales_q8(9_190)
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_fixed(472)
                .with_linear(9, 8)
                .with_all_scales_q8(6_129)
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_fixed(723)
                .with_linear(48, 6)
                .with_all_scales_q8(7_671)
                .with_bound(13, 65_536),
        )
        .with_layout_deltas(
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
        )
        .with_patch_formulas(
            64,
            MemoryFormula::ZERO
                .with_fixed(18_623)
                .with_linear(1_477, 0)
                .with_all_scales_q8(3_241)
                .with_bound(16, 65_536),
            MemoryFormula::ZERO
                .with_fixed(18_623)
                .with_linear(1_477, 0)
                .with_all_scales_q8(3_241)
                .with_bound(16, 65_536),
            MemoryFormula::ZERO
                .with_fixed(4_523)
                .with_scale0_q8(16)
                .with_bound(12, 112_010),
        )
        .with_wall_ns_per_px(14, 17);

fn spatial_options(opts: EvalOpts<'_>) -> MetricResult<()> {
    opts.checkpoint()?;
    helpers::validate_map_request(opts, [MAP_KEY])
        .map_err(|error| helpers::context(error, FAMILY))?;
    if cfg!(feature = "parallel") && opts.max_threads().is_some() {
        return fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY));
    }
    Ok(())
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
        &SPATIAL_SCORES
    }

    fn map_specs(&self) -> &[ScoreSpec] {
        &SPATIAL_MAPS
    }

    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        SPATIAL_PROFILE.plan_standard_rgb(OperationKind::Evaluate, query, &[MAP_KEY], None, FAMILY)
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
        SPATIAL_PROFILE.reference_memory(width, height)
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        SPATIAL_PROFILE.plan_standard_rgb(
            OperationKind::PrepareReference,
            query,
            &[MAP_KEY],
            None,
            FAMILY,
        )
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        spatial_options(opts)?;
        let (w, h) = reference.size();
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let scorer = with_planes(reference, opts, (8, 8), &mut scratch, |planes| {
            let params = CvvdpParams {
                display: self.preset.model(),
                ..CvvdpParams::default()
            };
            let mut scorer = native(NativeCvvdp::with_geometry(
                w,
                h,
                params,
                self.preset.geometry(),
            ))?;
            scorer.warm_linear_reference_strided(planes);
            opts.checkpoint()?;
            Ok(scorer)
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

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.scratch = [Vec::new(), Vec::new(), Vec::new()];
        self.scorer.release_candidate_scratch();
    }

    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        SPATIAL_PROFILE.plan_standard_rgb(
            OperationKind::WarmEvaluate,
            query,
            &[MAP_KEY],
            Some(self.size),
            FAMILY,
        )
    }

    fn evaluate(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Assessment> {
        spatial_options(opts)?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let scorer = &mut self.scorer;
        let score = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            native(scorer.score_warm_linear_reference_strided(planes, want_map))
        })?;
        opts.checkpoint()?;
        let mut maps = Vec::new();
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
        Assessment::new(&SPATIAL_SCORES, vec![f64::from(score)], maps)
    }

    fn with_evaluation(
        &mut self,
        candidate: &FrameView<'_>,
        opts: EvalOpts<'_>,
        consumer: &mut dyn FnMut(&EvaluationRef<'_>) -> MetricResult<()>,
    ) -> MetricResult<()> {
        spatial_options(opts)?;
        let want_map = !matches!(opts.map_request(), MapRequest::None);
        let scorer = &mut self.scorer;
        let score = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            native(scorer.score_warm_linear_reference_strided(planes, want_map))
        })?;
        opts.checkpoint()?;
        let map = if want_map {
            self.scorer.last_diffmap()
        } else {
            &[]
        };
        let eval = SpatialBorrowedEval {
            jod: f64::from(score),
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
/// [`PreparedCvvdp`]. Overrides [`PatchSession::try_patch`] using in-place
/// checkpointing so committed patches incur zero recomputation and rejected
/// patches restore bit-exact state.
pub struct CvvdpPatchSession<'a> {
    reference: &'a IncrementalRef,
    state: IncrementalState,
    checkpoint: Checkpoint,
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

    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        INCREMENTAL_PROFILE.plan_standard_rgb(OperationKind::Evaluate, query, &[], None, FAMILY)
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
        INCREMENTAL_PROFILE.reference_memory(width, height)
    }

    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        INCREMENTAL_PROFILE.plan_standard_rgb(
            OperationKind::PrepareReference,
            query,
            &[],
            None,
            FAMILY,
        )
    }

    fn warm_reference(
        &self,
        reference: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Prepared> {
        opts.checkpoint()?;
        let preset = self.preset;
        let mut scratch = [Vec::new(), Vec::new(), Vec::new()];
        let iref = with_planes(reference, opts, (8, 8), &mut scratch, |planes| {
            opts.checkpoint()?;
            native(IncrementalRef::from_preset_strided(preset, planes))
        })?;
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
        INCREMENTAL_PROFILE.plan_standard_rgb(
            OperationKind::WarmEvaluate,
            query,
            &[],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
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
        let ws = &mut self.workspace;
        let score = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(ws.compare_strided(iref, planes))
        })?;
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
        let ws = &mut self.workspace;
        let score = with_planes(candidate, opts, (8, 8), &mut self.scratch, |planes| {
            opts.checkpoint()?;
            native(ws.compare_strided(iref, planes))
        })?;
        opts.checkpoint()?;
        let eval = ScalarEval { score };
        consumer(&EvaluationRef::new(&eval))
    }
}

impl PreparePatchSession for PreparedCvvdp {
    type Session<'a> = CvvdpPatchSession<'a>;

    fn patch_session_memory(&self) -> Option<ReferenceMemory> {
        let (w, h) = (
            self.reference.width() as u32,
            self.reference.height() as u32,
        );
        let spec = zenpsy_api::FrameSpec::packed(
            w,
            h,
            zenpsy_api::zenpixels::formats::RGBF32_LINEAR.clone(),
        );
        let p = INCREMENTAL_PROFILE
            .plan(
                OperationKind::PreparePatchSession,
                &ResourceQuery::new(spec),
                &[],
                Some((w, h)),
            )
            .ok()?;
        Some(ReferenceMemory::new(
            p.retained().host().estimate_bytes()?,
            Some(512 * 1024),
        ))
    }

    fn plan_patch_session(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        INCREMENTAL_PROFILE.plan_standard_rgb(
            OperationKind::PreparePatchSession,
            query,
            &[],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
        )
    }

    fn patch_halo_pixels(&self) -> Option<u32> {
        Some(64)
    }

    fn warm_patch_session<'a>(
        &'a self,
        baseline: &FrameView<'_>,
        opts: EvalOpts<'_>,
    ) -> MetricResult<Self::Session<'a>> {
        opts.checkpoint()?;
        let mut patch_buf = [Vec::new(), Vec::new(), Vec::new()];
        let state = with_planes(baseline, opts, (8, 8), &mut patch_buf, |planes| {
            opts.checkpoint()?;
            native(IncrementalState::new_strided(&self.reference, planes))
        })?;
        for v in &mut patch_buf {
            *v = Vec::new();
        }
        opts.checkpoint()?;
        Ok(CvvdpPatchSession {
            reference: &self.reference,
            state,
            checkpoint: Checkpoint::default(),
            patch_buf,
        })
    }
}

impl PatchSession for CvvdpPatchSession<'_> {
    type Output = Assessment;

    fn is_deterministic(&self) -> bool {
        true
    }

    fn release_scratch(&mut self) {
        self.checkpoint = Checkpoint::default();
        for v in &mut self.patch_buf {
            *v = Vec::new();
        }
    }

    fn plan_patch(
        &self,
        region: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        INCREMENTAL_PROFILE.plan_standard_rgb(
            OperationKind::PatchProbe { region },
            query,
            &[],
            Some((
                self.reference.width() as u32,
                self.reference.height() as u32,
            )),
            FAMILY,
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
        let state = with_planes(baseline, opts, (8, 8), &mut self.patch_buf, |planes| {
            opts.checkpoint()?;
            native(IncrementalState::new_strided(iref, planes))
        })?;
        self.state = state;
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
        let rect = to_rect(region);
        let iref = self.reference;
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            let s = native(state.update_patch_checkpointed_strided(iref, rect, planes, cp))?;
            state.rollback(cp);
            Ok(s)
        })?;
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
        let rect = to_rect(region);
        let iref = self.reference;
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            let s = native(state.update_patch_checkpointed_strided(iref, rect, planes, cp))?;
            state.rollback(cp);
            Ok(s)
        })?;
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
        let rect = to_rect(region);
        let iref = self.reference;
        let state = &mut self.state;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.update_patch_strided(iref, rect, planes))
        })?;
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
        let rect = to_rect(region);
        let iref = self.reference;
        let state = &mut self.state;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.update_patch_strided(iref, rect, planes))
        })?;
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
        let rect = to_rect(region);
        let iref = self.reference;
        let state = &mut self.state;
        let cp = &mut self.checkpoint;
        let score = with_planes(patch, opts, (1, 1), &mut self.patch_buf, |planes| {
            native(state.update_patch_checkpointed_strided(iref, rect, planes, cp))
        })?;
        let eval = ScalarEval { score };
        match decide(&EvaluationRef::new(&eval)) {
            Ok(PatchDecision::Commit) => Ok(PatchDecision::Commit),
            Ok(PatchDecision::Rollback) => {
                self.state.rollback(&self.checkpoint);
                Ok(PatchDecision::Rollback)
            }
            Err(e) => {
                self.state.rollback(&self.checkpoint);
                Err(e)
            }
        }
    }
}
