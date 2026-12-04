//! Optional zenpsy adapter. Native exact linear-sRGB input; XYB stays codec-specific.
use crate::{
    JxlInput, MapRequest as NativeMaps, MargarineRef, MargarineScratch, Planes, RdoConfig,
    RdoError, RdoEvaluation, Rect,
};
use api::zenpixels::PixelRect;
use zenpsy_api::{self as api, helpers, *};

const FAMILY: &str = "margarine";
const SPECS: [ScoreSpec; 5] = [
    ScoreSpec::new("max", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p1", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p2", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p3", Direction::Lower).with_perfect(0.0),
    ScoreSpec::new("p6", Direction::Lower).with_perfect(0.0),
];
fn native(e: RdoError) -> whereat::At<MetricError> {
    let kind = match e {
        RdoError::Resource(_) => ErrorKind::Resource,
        RdoError::DimensionMismatch => ErrorKind::DimensionMismatch,
        RdoError::InvalidConfig(_) => ErrorKind::InvalidConfig,
        RdoError::InvalidRegion | RdoError::InvalidInput(_) => ErrorKind::InvalidInput,
    };
    whereat::at(MetricError::from_detail(kind, e).with_metric(FAMILY))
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
fn observed(e: crate::rdo::ObservedError<whereat::At<MetricError>>) -> whereat::At<MetricError> {
    match e {
        crate::rdo::ObservedError::Native(e) => native(e),
        crate::rdo::ObservedError::Checkpoint(e) => helpers::context(e, FAMILY),
    }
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
            ScoreSpec::new("diffmap", Direction::Lower).with_perfect(0.0),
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
    if let helpers::RgbInput::LinearPlanar(p) = input {
        let planes = p.planes();
        let data = [0, 1, 2].map(|c| {
            bytemuck::try_cast_slice::<u8, f32>(planes[c].data()).map_err(|_| {
                whereat::at(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY))
            })
        });
        let [r, g, b] = data;
        let strides = [0, 1, 2].map(|c| planes[c].stride_bytes() / 4);
        let view = Planes::new(
            [r?, g?, b?],
            p.width() as usize,
            p.height() as usize,
            strides,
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
/// Configured exact Margarine JXL-RDO factory; preparation borrows `&self`.
#[derive(Default)]
pub struct MargarineMetric {
    pub config: RdoConfig,
}
/// Owned cache with candidate scratch independent of the factory/input.
pub struct PreparedMargarine {
    reference: MargarineRef,
    scratch: MargarineScratch,
}
/// Actual borrowing parent-cache region. No source crop pixels are accepted.
pub struct MargarineRegion<'a> {
    parent: &'a MargarineRef,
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
    fn evaluate(
        &mut self,
        a: &FrameView<'_>,
        b: &FrameView<'_>,
        o: EvalOpts<'_>,
    ) -> MetricResult<Self::Output> {
        let mut prepared = self.warm_reference(a, o)?;
        prepared.evaluate(b, o)
    }
}
impl PrepareReference for MargarineMetric {
    type Prepared = PreparedMargarine;
    fn reference_memory(&self, w: u32, h: u32) -> Option<ReferenceMemory> {
        MargarineRef::memory_estimate(w as usize, h as usize, self.config).map(|n| {
            ReferenceMemory::new((n + std::mem::size_of::<PreparedMargarine>()) as u64, None)
        })
    }
    fn warm_reference(&self, a: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        with_input(a, o, |input| {
            let reference = MargarineRef::new(input, self.config).map_err(native)?;
            o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
            Ok(PreparedMargarine {
                reference,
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
    fn evaluate(&mut self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        with_input(b, o, |input| {
            input.admit(&self.reference.config()).map_err(native)?;
            let (w, h) = self.reference.size();
            let result = self
                .reference
                .compare_observed(
                    Rect {
                        x: 0,
                        y: 0,
                        width: w,
                        height: h,
                    },
                    &input,
                    &mut self.scratch,
                    maps(o),
                    &mut || o.checkpoint(),
                )
                .map_err(observed)?;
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
            std::mem::size_of::<MargarineRegion<'_>>() as u64,
            None,
        ))
    }
    fn warm_region<'a>(&'a self, p: PixelRect, o: EvalOpts<'_>) -> MetricResult<Self::Region<'a>> {
        controls(o)?;
        let r = rect(p);
        self.reference.validate_region(r).map_err(native)?;
        if o.max_pixels()
            .is_some_and(|n| r.width as u64 * r.height as u64 > n)
        {
            return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
        }
        Ok(MargarineRegion {
            parent: &self.reference,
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
    fn evaluate(&mut self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        with_input(b, o, |input| {
            input.admit(&self.parent.config()).map_err(native)?;
            let result = self
                .parent
                .compare_observed(self.rect, &input, &mut self.scratch, maps(o), &mut || {
                    o.checkpoint()
                })
                .map_err(observed)?;
            o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
            assessment(result)
        })
    }
}

#[cfg(test)]
#[path = "zenpsy_tests.rs"]
mod tests;
