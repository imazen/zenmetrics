//! Optional zenpsy adapter. Native exact linear-sRGB input; XYB stays codec-specific.
use crate::{
    JxlInput, MapRequest as NativeMaps, MargarineRef, MargarineScratch, Planes, RdoConfig,
    RdoError, RdoEvaluation, Rect,
};
use api::zenpixels::{ColorSpace, Orientation, PixelRect, SampleLayout};
use zenpsy_api::{self as api, helpers, *};

const FAMILY: &str = "margarine";
static SPECS: [ScoreSpec; 5] = [
    ScoreSpec::new("max", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p1", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p2", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p3", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p6", Direction::Lower).with_perfect(0.0),
];
static MAP_SPECS: [ScoreSpec; 1] = [ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0)];
fn native(e: RdoError) -> whereat::At<MetricError> {
    let kind = match e {
        RdoError::Resource(_) => ErrorKind::Resource,
        RdoError::DimensionMismatch => ErrorKind::DimensionMismatch,
        RdoError::InvalidConfig(_) => ErrorKind::InvalidConfig,
        RdoError::InvalidRegion | RdoError::InvalidInput(_) => ErrorKind::InvalidInput,
    };
    whereat::at(MetricError::from_detail(kind, e).with_metric(FAMILY))
}
fn pulse_error(error: crate::PulseError) -> whereat::At<MetricError> {
    match error {
        crate::PulseError::Native(error) => native(error),
        crate::PulseError::Stopped(reason) => whereat::at(
            MetricError::from_detail(
                ErrorKind::Stopped(reason),
                crate::PulseError::Stopped(reason),
            )
            .with_metric(FAMILY),
        ),
    }
}
fn controls(o: EvalOpts<'_>) -> MetricResult<()> {
    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
    helpers::validate_map_request(o, ["diffmap"]).map_err(|e| helpers::context(e, FAMILY))?;
    // Every library fork evaluation runs on this calling thread. Optional Rayon
    // feature combinations must not silently violate a one-worker request.
    if cfg!(feature = "rayon") && o.max_threads().is_some() {
        return fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY));
    }
    Ok(())
}
fn maps(o: EvalOpts<'_>) -> NativeMaps {
    if o.diagnostics() {
        NativeMaps::Diffmap
    } else {
        NativeMaps::None
    }
}
fn assessment(result: RdoEvaluation) -> MetricResult<helpers::Assessment> {
    let n = result.norms;
    let mut values = helpers::reserved(5)?;
    values.extend([n.max, n.p1, n.p2, n.p3, n.p6]);
    let mut maps = helpers::reserved(usize::from(result.diffmap.is_some()))?;
    if let Some(map) = result.diffmap {
        maps.push(helpers::MapData::new(
            MAP_SPECS[0].clone(),
            map,
            (result.width, result.height),
            result.width,
            MapGrid::new(result.width as u32, result.height as u32)?,
        )?);
    }
    helpers::Assessment::new(&SPECS, values, maps).map_err(|e| helpers::context(e, FAMILY))
}
// Preserve independent native planar pitches; only unsupported packed layouts
// use the helper's explicit fallible extraction, then planarize a bounded input.
fn with_input<T>(
    frame: &FrameView<'_>,
    o: EvalOpts<'_>,
    f: impl FnOnce(JxlInput<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    with_input_inner(frame, o, f).map_err(|e| helpers::context(e, FAMILY))
}
fn with_input_inner<T>(
    frame: &FrameView<'_>,
    o: EvalOpts<'_>,
    f: impl FnOnce(JxlInput<'_>) -> MetricResult<T>,
) -> MetricResult<T> {
    controls(o)?;
    let input = helpers::validate_rgb(frame, o, (8, 8)).map_err(|e| helpers::context(e, FAMILY))?;
    if let helpers::RgbInput::LinearPlanar(p) = input
        && let [Some((r, sr)), Some((g, sg)), Some((b, sb))] =
            [0, 1, 2].map(|c| p.planes()[c].as_strided())
        && [sr, sg, sb].into_iter().all(|bytes| bytes % 4 == 0)
        && let [Ok(r), Ok(g), Ok(b)] = [r, g, b].map(bytemuck::try_cast_slice::<u8, f32>)
    {
        let view = Planes::new(
            [r, g, b],
            p.width() as usize,
            p.height() as usize,
            [sr / 4, sg / 4, sb / 4],
        )
        .map_err(native)?;
        return f(JxlInput::jxlrgb(view));
    }
    let data = helpers::extract_rgb(frame, o, (8, 8)).map_err(|e| helpers::context(e, FAMILY))?;
    let n = data
        .w
        .checked_mul(data.h)
        .ok_or_else(|| native(RdoError::InvalidInput("input overflow")))?;
    let mut planes: [Vec<f32>; 3] = [
        helpers::reserved(n)?,
        helpers::reserved(n)?,
        helpers::reserved(n)?,
    ];
    match data.data {
        helpers::RgbData::Srgb(v) => {
            for p in v.as_chunks::<3>().0 {
                for c in 0..3 {
                    planes[c].push(crate::opsin::srgb_to_linear(p[c]));
                }
            }
        }
        helpers::RgbData::Linear(v) => {
            for p in v.as_chunks::<3>().0 {
                for c in 0..3 {
                    planes[c].push(p[c]);
                }
            }
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    }
    let view = Planes::new(
        planes.each_ref().map(Vec::as_slice),
        data.w,
        data.h,
        [data.w; 3],
    )
    .map_err(native)?;
    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
    f(JxlInput::jxlrgb(view))
}
const BOUND_SLACK_BYTES: u64 = 64 * 1024;

fn conservative_amount(estimate: u64) -> MemoryAmount {
    let bound = estimate
        .saturating_add(estimate / 8)
        .saturating_add(BOUND_SLACK_BYTES);
    MemoryAmount::bounded(estimate, bound)
}

fn validate_plan_spec(spec: &FrameSpec) -> MetricResult<(usize, usize, u64)> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if spec.orientation() != Orientation::Identity {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    if w < 8 || h < 8 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    let pixels = spec.pixels().ok_or_else(|| {
        whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
    })?;
    let supported = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            (fmt.layout() == SampleLayout::RGB8 && *fmt.color() == ColorSpace::SRGB)
                || (fmt.layout() == SampleLayout::RGBF32 && *fmt.color() == ColorSpace::LINEAR_SRGB)
        }
        FrameLayoutSpec::Planar(_) => spec.is_linear_srgb_f32_planar(),
        _ => false,
    };
    if !supported {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    let wu = usize::try_from(w)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?;
    let hu = usize::try_from(h)
        .map_err(|_| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?;
    Ok((wu, hu, pixels))
}

fn validate_plan_controls(query: &ResourceQuery<'_>) -> MetricResult<bool> {
    if cfg!(feature = "rayon") && query.max_threads().is_some() {
        return fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY));
    }
    match query.map_request() {
        MapRequest::None => Ok(false),
        MapRequest::Native | MapRequest::Named("diffmap") => Ok(true),
        MapRequest::Named("") => {
            fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY))
        }
        MapRequest::Named(_) => fail(MetricError::new(ErrorKind::NoMap).with_metric(FAMILY)),
        _ => fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY)),
    }
}

fn unpack_bytes(spec: &FrameSpec, pixels: u64) -> u64 {
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        return 0;
    }
    let extracted = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) if fmt.layout() == SampleLayout::RGB8 => {
            pixels.saturating_mul(3)
        }
        _ => pixels.saturating_mul(12),
    };
    extracted.saturating_add(pixels.saturating_mul(12))
}

fn aligned_plane_bytes(w: usize, h: usize) -> Option<u64> {
    let aligned = (w as u64).checked_add(15)? & !15;
    aligned.checked_mul(h as u64)?.checked_mul(4)
}

fn estimate_margarine_prepare_peak(
    w: usize,
    h: usize,
    single_resolution: bool,
    retained: u64,
    ref_unpack: u64,
) -> Option<u64> {
    let full_plane = aligned_plane_bytes(w, h)?;
    let has_half = !single_resolution && w >= 15 && h >= 15;
    let half_plane = if has_half {
        aligned_plane_bytes(w.div_ceil(2), h.div_ceil(2))?
    } else {
        0
    };
    // Row-streamed frequency graph ring + mask blur transient (~512 rows of aligned width + 256 KiB).
    let row_ring = aligned_plane_bytes(w, 512)?.checked_add(256 * 1024)?;
    // Full-scale preparation peaks at ~14 full planes; half-scale preparation keeps 12 full + ~14 half.
    let full_peak = full_plane.checked_mul(14)?.checked_add(row_ring)?;
    let half_peak = if has_half {
        full_plane
            .checked_mul(12)?
            .checked_add(half_plane.checked_mul(14)?)?
            .checked_add(row_ring)?
    } else {
        0
    };
    retained
        .max(full_peak)
        .max(half_peak)
        .checked_add(ref_unpack)
}

fn estimate_margarine_eval_scratch(
    w: usize,
    h: usize,
    single_resolution: bool,
    want_map: bool,
) -> Option<u64> {
    // ScaleStream processes strips of 128 rows plus top/bottom halo (~168 rows max)
    // and recycles strip planes through BufferPool::with_capacity(32).
    const MAX_STRIP_ROWS: usize = 168;
    let full_strip = aligned_plane_bytes(w, h.min(MAX_STRIP_ROWS))?;
    let half_strip = if !single_resolution && w >= 15 && h >= 15 {
        aligned_plane_bytes(w.div_ceil(2), h.div_ceil(2).min(MAX_STRIP_ROWS))?
    } else {
        0
    };
    let strip_unit = full_strip.checked_add(half_strip)?;
    // Active ScaleWork (bands + ac) + BufferPool(32) working planes across active scales (~35 units).
    let mut scratch = strip_unit.checked_mul(35)?;
    if want_map {
        scratch = scratch.checked_add((w as u64).checked_mul(h as u64)?.checked_mul(4)?)?;
    }
    Some(scratch)
}

fn owned_output_bytes(pixels: u64, want_map: bool, delivery: OutputDelivery) -> u64 {
    if want_map && delivery == OutputDelivery::Owned {
        pixels.saturating_mul(4)
    } else {
        0
    }
}

fn query_concurrency(query: &ResourceQuery<'_>) -> u32 {
    query.concurrency().get().min(u32::MAX as usize) as u32
}

fn margarine_threading() -> ThreadingInformation {
    if cfg!(feature = "rayon") {
        ThreadingInformation::parallel(4)
    } else {
        ThreadingInformation::SERIAL
    }
}

/// Configured exact Margarine JXL-RDO factory; preparation borrows `&self`.
#[derive(Clone, Default)]
pub struct MargarineMetric {
    pub config: RdoConfig,
}
/// Owned cache with candidate scratch independent of the factory/input.
pub struct PreparedMargarine {
    reference: MargarineRef,
    config: RdoConfig,
    scratch: MargarineScratch,
}
/// Actual borrowing parent-cache region. No source crop pixels are accepted.
pub struct MargarineRegion<'a> {
    parent: &'a MargarineRef,
    config: RdoConfig,
    rect: Rect,
    scratch: MargarineScratch,
}
impl Metric for MargarineMetric {
    type Output = helpers::Assessment;
    fn id(&self) -> MetricId {
        MetricId::new(FAMILY, api::implementation!(1))
            .with_variant("jxl-rdo-exact")
            .with_reference("Margarine simd-row-malta")
            .with_config("intensity_target", self.config.intensity_target)
            .with_config("single_resolution", self.config.single_resolution)
    }
    fn primary_map_key(&self) -> Option<&str> {
        Some("diffmap")
    }
    fn score_specs(&self) -> &[ScoreSpec] {
        &SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAP_SPECS
    }
    fn min_size(&self) -> Option<(u32, u32)> {
        Some((8, 8))
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels) = validate_plan_spec(query.reference())?;
        let cand = query.effective_candidate();
        let (cw, ch, _) = validate_plan_spec(cand)?;
        if (cw, ch) != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let want_map = validate_plan_controls(query)?;
        let retained = self
            .reference_memory(w as u32, h as u32)
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?
            .persistent_bytes;
        let prep_peak = estimate_margarine_prepare_peak(
            w,
            h,
            self.config.single_resolution,
            retained,
            unpack_bytes(query.reference(), pixels),
        )
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?;
        let scratch_base =
            estimate_margarine_eval_scratch(w, h, self.config.single_resolution, want_map)
                .ok_or_else(|| {
                    whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
                })?;
        let eval_total = retained
            .saturating_add(scratch_base)
            .saturating_add(unpack_bytes(cand, pixels));
        let working = prep_peak.max(eval_total);
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let wall = pixels.div_ceil(30_000).max(1);
        Ok(ResourcePlan::cpu(OperationKind::Evaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(working)))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(margarine_threading())
            .with_concurrency(query_concurrency(query)))
    }
    fn evaluate(
        &mut self,
        a: &FrameView<'_>,
        b: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        if !o.pulse().may_report() {
            let mut prepared = self.warm_reference(a, o)?;
            return prepared.evaluate(b, o);
        }
        use how_far::{Complete, PhaseSpec, Stages, Total};
        let mut stages = Stages::new(
            o.pulse(),
            &[
                PhaseSpec::new("reference", 1, Total::Unknown),
                PhaseSpec::new("candidate", 1, Total::Unknown),
            ],
        );
        let prepared = stages.run_classified(api::is_stopped, |pulse| {
            self.warm_reference(a, o.with_pulse(pulse))
        });
        let result = match prepared {
            Ok(mut prepared) => stages.run_classified(api::is_stopped, |pulse| {
                prepared.evaluate(b, o.with_pulse(pulse))
            }),
            Err(error) => Err(error),
        };
        stages.complete_classified(result, api::is_stopped)
    }
}
impl PrepareReference for MargarineMetric {
    type Prepared = PreparedMargarine;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        MargarineRef::memory_estimate(w as usize, h as usize, self.config).map(|n| {
            ReferenceMemory::new((n + core::mem::size_of::<PreparedMargarine>()) as u64, None)
        })
    }
    fn plan_prepare(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h, pixels) = validate_plan_spec(query.reference())?;
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let _ = validate_plan_controls(query)?;
        let retained = self
            .reference_memory(w as u32, h as u32)
            .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?
            .persistent_bytes;
        let prep_peak = estimate_margarine_prepare_peak(
            w,
            h,
            self.config.single_resolution,
            retained,
            unpack_bytes(query.reference(), pixels),
        )
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?;
        let wall = pixels.div_ceil(60_000).max(1);
        Ok(ResourcePlan::cpu(OperationKind::PrepareReference)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::host_only(conservative_amount(prep_peak)))
            .with_retained(MemoryFootprint::host_only(conservative_amount(retained)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(margarine_threading()))
    }
    fn warm_reference(&self, a: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        with_input(a, o, |input| {
            let reference =
                MargarineRef::new_with_pulse(input, self.config, o.pulse()).map_err(pulse_error)?;
            o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
            Ok(PreparedMargarine {
                reference,
                config: self.config,
                scratch: MargarineScratch::default(),
            })
        })
    }
}
impl WarmReference for PreparedMargarine {
    type Output = helpers::Assessment;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.release();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (cw, ch, pixels) = validate_plan_spec(cand)?;
        let (w, h) = self.reference.size();
        if (cw, ch) != (w, h) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let want_map = validate_plan_controls(query)?;
        let scratch =
            estimate_margarine_eval_scratch(w, h, self.config.single_resolution, want_map)
                .ok_or_else(|| {
                    whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY))
                })?
                .saturating_add(unpack_bytes(cand, pixels));
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let wall = pixels.div_ceil(45_000).max(1);
        Ok(ResourcePlan::cpu(OperationKind::WarmEvaluate)
            .with_bound_scope(BoundScope::MetricOwned)
            .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
            .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
            .with_wall_ms(wall)
            .with_cpu_ms(wall)
            .with_threading(margarine_threading())
            .with_concurrency(query_concurrency(query)))
    }
    fn evaluate(&mut self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        with_input(b, o, |input| {
            let (w, h) = self.reference.size();
            let result = self
                .reference
                .compare_with_pulse(
                    Rect {
                        x: 0,
                        y: 0,
                        width: w,
                        height: h,
                    },
                    input,
                    &mut self.scratch,
                    maps(o),
                    o.pulse(),
                )
                .map_err(pulse_error)?;
            o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
            assessment(result)
        })
    }
}
fn rect(p: PixelRect) -> Rect {
    Rect {
        x: p.x as usize,
        y: p.y as usize,
        width: p.width as usize,
        height: p.height as usize,
    }
}
impl PrepareRegion for PreparedMargarine {
    type Region<'a> = MargarineRegion<'a>;
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            core::mem::size_of::<MargarineRegion<'_>>() as u64,
            None,
        ))
    }
    fn plan_region(
        &self,
        p: PixelRect,
        query: &ResourceQuery<'_>,
    ) -> MetricResult<ResourcePlan> {
        let _ = validate_plan_controls(query)?;
        let r = rect(p);
        if r.width > 0 && r.height > 0 && (r.width < 8 || r.height < 8) {
            return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
        }
        let (pw, ph) = self.reference.size();
        if r.width == 0
            || r.height == 0
            || r.x.checked_add(r.width).is_none_or(|end| end > pw)
            || r.y.checked_add(r.height).is_none_or(|end| end > ph)
        {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        self.reference.validate_region(r).map_err(native)?;
        if query
            .max_pixels()
            .is_some_and(|n| r.width as u64 * r.height as u64 > n)
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        // Borrows parent planes zero-copy: zero prepare peak and zero retained heap state.
        Ok(ResourcePlan::cpu(OperationKind::PrepareRegion { region: p })
            .with_bound_scope(BoundScope::MetricOwned)
            .with_prepare_peak(MemoryFootprint::zero())
            .with_retained(MemoryFootprint::zero())
            .with_threading(ThreadingInformation::SERIAL))
    }
    fn warm_region<'a>(&'a self, p: PixelRect, o: EvalOpts<'_>) -> MetricResult<Self::Region<'a>> {
        controls(o)?;
        let r = rect(p);
        if r.width > 0 && r.height > 0 && (r.width < 8 || r.height < 8) {
            return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
        }
        self.reference.validate_region(r).map_err(native)?;
        if o.max_pixels()
            .is_some_and(|n| r.width as u64 * r.height as u64 > n)
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        Ok(MargarineRegion {
            parent: &self.reference,
            config: self.config,
            rect: r,
            scratch: MargarineScratch::default(),
        })
    }
}
impl WarmReference for MargarineRegion<'_> {
    type Output = helpers::Assessment;
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.release();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let cand = query.effective_candidate();
        let (cw, ch, pixels) = validate_plan_spec(cand)?;
        if (cw, ch) != (self.rect.width, self.rect.height) {
            return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
        }
        if query.max_pixels().is_some_and(|cap| pixels > cap) {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        let want_map = validate_plan_controls(query)?;
        let scratch = estimate_margarine_eval_scratch(
            self.rect.width,
            self.rect.height,
            self.config.single_resolution,
            want_map,
        )
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?
        .saturating_add(unpack_bytes(cand, pixels));
        let out_bytes = owned_output_bytes(pixels, want_map, query.delivery());
        let region = PixelRect::new(
            self.rect.x as u32,
            self.rect.y as u32,
            self.rect.width as u32,
            self.rect.height as u32,
        );
        let wall = pixels.div_ceil(45_000).max(1);
        Ok(
            ResourcePlan::cpu(OperationKind::WarmRegionEvaluate { region })
                .with_bound_scope(BoundScope::MetricOwned)
                .with_eval_scratch(MemoryFootprint::host_only(conservative_amount(scratch)))
                .with_output(MemoryFootprint::host_only(MemoryAmount::exact(out_bytes)))
                .with_wall_ms(wall)
                .with_cpu_ms(wall)
                .with_threading(margarine_threading())
                .with_concurrency(query_concurrency(query)),
        )
    }
    fn evaluate(&mut self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        with_input(b, o, |input| {
            let result = self
                .parent
                .compare_with_pulse(self.rect, input, &mut self.scratch, maps(o), o.pulse())
                .map_err(pulse_error)?;
            o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
            assessment(result)
        })
    }
}

#[cfg(test)]
#[path = "zenpsy_tests.rs"]
mod tests;
