//! Optional zenpsy adapter. Native exact linear-sRGB input; XYB stays codec-specific.
use crate::{
    JxlInput, MapRequest as NativeMaps, MargarineRef, MargarineScratch, Planes, RdoConfig,
    RdoError, RdoEvaluation, Rect,
};
use api::zenpixels::PixelRect;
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
// Calibrated externally via `zenpsy_testkit::calibration::calibrate_prepared_metric`.
const DUAL_PROFILE: MetricCostProfile =
    MetricCostProfile::new(ScaleLayout::new(2, 15, 0, 16), (8, 8))
        .with_threading(
            if cfg!(feature = "rayon") { 4 } else { 1 },
            !cfg!(feature = "rayon"),
        )
        .with_context_init(MemoryFootprint::host_only(MemoryAmount::bounded(
            212_992, 385_024,
        )))
        .with_host_formulas(
            MemoryFormula::ZERO
                .with_linear(1_006, 378)
                .with_scales_q8([6_033, 26_861, 0, 0])
                .with_strip(64, 0, 16_536, 0)
                .with_bound(29, 65_536),
            MemoryFormula::ZERO
                .with_fixed(557)
                .with_linear(0, 9)
                .with_scales_q8([12_036, 13_250, 0, 0])
                .with_bound(13, 65_536),
            MemoryFormula::ZERO
                .with_fixed(9_791)
                .with_scale0_q8(6_717)
                .with_strip(64, 0, 0, 43_842)
                .with_bound(51, 65_536),
        )
        .with_layout_deltas(
            MemoryFormula::ZERO
                .with_fixed(16_717)
                .with_scale0_q8(3_024)
                .with_bound(10, 0),
            MemoryFormula::ZERO
                .with_fixed(16_717)
                .with_scale0_q8(3_024)
                .with_bound(10, 0),
            MemoryFormula::ZERO
                .with_fixed(16_717)
                .with_scale0_q8(3_024)
                .with_bound(10, 0),
        )
        .with_map_deltas(
            MemoryFormula::ZERO
                .with_fixed(24_527)
                .with_all_scales_q8(230)
                .with_bound(200, 32_768),
            MemoryFormula::ZERO,
            1024,
        )
        .with_wall_ns_per_px(33, 67);

const SINGLE_PROFILE: MetricCostProfile =
    MetricCostProfile::new(ScaleLayout::new(1, 0, 0, 16), (8, 8))
        .with_threading(
            if cfg!(feature = "rayon") { 4 } else { 1 },
            !cfg!(feature = "rayon"),
        )
        .with_context_init(MemoryFootprint::host_only(MemoryAmount::bounded(
            212_992, 385_024,
        )))
        .with_host_formulas(
            MemoryFormula::ZERO
                .with_linear(767, 374)
                .with_scale0_q8(11_194)
                .with_strip(64, 0, 20_434, 0)
                .with_bound(28, 65_536),
            MemoryFormula::ZERO
                .with_fixed(480)
                .with_scale0_q8(12_288)
                .with_bound(12, 65_536),
            MemoryFormula::ZERO
                .with_linear(1_359, 225)
                .with_scale0_q8(2_633)
                .with_strip(128, 0, 29_882, 0)
                .with_bound(45, 65_536),
        )
        .with_layout_deltas(
            MemoryFormula::ZERO.with_scale0_q8(3_072).with_bound(10, 0),
            MemoryFormula::ZERO
                .with_linear(24, 0)
                .with_scale0_q8(3_214)
                .with_bound(30, 0),
            MemoryFormula::ZERO
                .with_linear(24, 0)
                .with_scale0_q8(3_214)
                .with_bound(30, 0),
        )
        .with_map_deltas(
            MemoryFormula::ZERO
                .with_linear(91, 0)
                .with_scale0_q8(719)
                .with_bound(46, 32_768),
            MemoryFormula::ZERO,
            1024,
        )
        .with_wall_ns_per_px(27, 52);

const fn cost_profile(single_resolution: bool) -> &'static MetricCostProfile {
    if single_resolution {
        &SINGLE_PROFILE
    } else {
        &DUAL_PROFILE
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
        cost_profile(self.config.single_resolution).plan_standard_rgb(
            OperationKind::Evaluate,
            query,
            &["diffmap"],
            None,
            FAMILY,
        )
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
        cost_profile(self.config.single_resolution).plan_standard_rgb(
            OperationKind::PrepareReference,
            query,
            &["diffmap"],
            None,
            FAMILY,
        )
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
        let (w, h) = self.reference.size();
        cost_profile(self.config.single_resolution).plan_standard_rgb(
            OperationKind::WarmEvaluate,
            query,
            &["diffmap"],
            Some((w as u32, h as u32)),
            FAMILY,
        )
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
        let (pw, ph) = self.reference.size();
        let plan = cost_profile(self.config.single_resolution).plan_standard_rgb(
            OperationKind::PrepareRegion { region: p },
            query,
            &["diffmap"],
            Some((pw as u32, ph as u32)),
            FAMILY,
        )?;
        self.reference.validate_region(rect(p)).map_err(native)?;
        Ok(plan)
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
        let region = PixelRect::new(
            self.rect.x as u32,
            self.rect.y as u32,
            self.rect.width as u32,
            self.rect.height as u32,
        );
        cost_profile(self.config.single_resolution).plan_standard_rgb(
            OperationKind::WarmRegionEvaluate { region },
            query,
            &["diffmap"],
            Some((self.rect.width as u32, self.rect.height as u32)),
            FAMILY,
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
