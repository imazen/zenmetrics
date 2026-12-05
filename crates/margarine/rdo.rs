//! Native planar inputs, immutable reference caches and bounded candidate scoring.
use crate::row_psycho::RowSource as _;
use crate::{ButteraugliParams, bounded_diff, image, mask, opsin, psycho, row_psycho};
use core::fmt;
use how_far::{
    AsStopReason, Complete, NoPulse, Paced, PhaseSpec, Pulse, Stages, StopReason, Total,
};

/// Native failures, retained as adapter error details.
#[derive(Debug)]
pub enum RdoError {
    /// Invalid geometry, a nonfinite sample or an unrepresentable transform.
    InvalidInput(&'static str),
    /// Candidate and reference geometry differ.
    DimensionMismatch,
    /// Invalid target intensity or incompatible experimental features.
    InvalidConfig(&'static str),
    /// Region bounds or scale alignment are invalid.
    InvalidRegion,
    /// Fallible allocation failed.
    Resource(std::collections::TryReserveError),
}
impl fmt::Display for RdoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
impl core::error::Error for RdoError {}
impl From<std::collections::TryReserveError> for RdoError {
    fn from(e: std::collections::TryReserveError) -> Self {
        Self::Resource(e)
    }
}
/// Pulse-aware operation failure. Legacy entry points retain `RdoError`
/// unchanged, including its exhaustive variants.
#[derive(Debug)]
pub enum PulseError {
    /// Existing input, configuration or allocation failure.
    Native(RdoError),
    /// Caller cancellation or deadline, preserving its original reason.
    Stopped(StopReason),
}
impl fmt::Display for PulseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Native(error) => error.fmt(f),
            Self::Stopped(reason) => write!(f, "stopped: {reason}"),
        }
    }
}
impl core::error::Error for PulseError {
    fn source(&self) -> Option<&(dyn core::error::Error + 'static)> {
        match self {
            Self::Native(error) => Some(error),
            Self::Stopped(_) => None,
        }
    }
}
impl From<RdoError> for PulseError {
    fn from(error: RdoError) -> Self {
        Self::Native(error)
    }
}
impl From<StopReason> for PulseError {
    fn from(reason: StopReason) -> Self {
        Self::Stopped(reason)
    }
}
impl AsStopReason for PulseError {
    fn as_stop_reason(&self) -> Option<StopReason> {
        match self {
            Self::Stopped(reason) => Some(*reason),
            Self::Native(_) => None,
        }
    }
}
pub type PulseResult<T> = Result<T, PulseError>;
fn without_stop<T>(result: PulseResult<T>) -> RdoResult<T> {
    match result {
        Ok(value) => Ok(value),
        Err(PulseError::Native(error)) => Err(error),
        Err(PulseError::Stopped(_)) => unreachable!("NoPulse cannot request a stop"),
    }
}
// Non-reporting callers keep their original pulse; Stages::new allocates even
// for NoPulse/StopOnly in how-far 0.1.0, so planning must be bypassed completely.
fn row_operation<T>(
    pulse: &dyn Pulse,
    label: &str,
    rows: usize,
    work: impl FnOnce(&dyn Pulse) -> PulseResult<T>,
) -> PulseResult<T> {
    if !pulse.may_report() {
        return work(pulse);
    }
    let mut stages = Stages::new(
        pulse,
        &[PhaseSpec::new(label, 1, Total::Exact(rows as u64))],
    );
    let result = stages.run(work);
    stages.complete(result)
}
fn finish_rows<T>(pace: Paced<'_>, result: PulseResult<T>) -> PulseResult<T> {
    // Flush even on failure, but never replace a previously observed stop/error.
    let finished = pace.finish().map_err(PulseError::from);
    result.and_then(|value| finished.map(|()| value))
}
pub type RdoResult<T> = Result<T, RdoError>;

/// Checked independently strided full-resolution planes. Padding is never read.
#[derive(Clone, Copy)]
pub struct Planes<'a> {
    planes: [&'a [f32]; 3],
    strides: [usize; 3],
    width: usize,
    height: usize,
}
impl<'a> Planes<'a> {
    pub fn new(
        planes: [&'a [f32]; 3],
        width: usize,
        height: usize,
        strides: [usize; 3],
    ) -> RdoResult<Self> {
        geometry(width, height)?;
        for c in 0..3 {
            let needed = (height - 1)
                .checked_mul(strides[c])
                .and_then(|n| n.checked_add(width))
                .ok_or(RdoError::InvalidInput("plane extent overflow"))?;
            if strides[c] < width || planes[c].len() < needed {
                return Err(RdoError::InvalidInput("short plane"));
            }
            for y in 0..height {
                if planes[c][y * strides[c]..y * strides[c] + width]
                    .iter()
                    .any(|v| !v.is_finite())
                {
                    return Err(RdoError::InvalidInput("nonfinite active sample"));
                }
            }
        }
        Ok(Self {
            planes,
            strides,
            width,
            height,
        })
    }
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }
    fn pixel(&self, x: usize, y: usize) -> [f32; 3] {
        core::array::from_fn(|c| self.planes[c][y * self.strides[c] + x])
    }
}
fn geometry(w: usize, h: usize) -> RdoResult<()> {
    if w == 0
        || h == 0
        || w > isize::MAX as usize / 64
        || h > isize::MAX as usize / 64
        || w.checked_add(15)
            .and_then(|n| (n & !15).checked_mul(h))
            .and_then(|n| n.checked_mul(64))
            .is_none()
    {
        return Err(RdoError::InvalidInput("image geometry overflow or empty"));
    }
    Ok(())
}

/// Exact bridge vs explicitly experimental local (unblurred) adaptation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XybMode {
    Exact,
    ExperimentalLocal,
}

// ISO/IEC 18181-1 default opsin, unscaled XYB. Source cross-check:
// https://github.com/libjxl/libjxl/blob/main/lib/jxl/cms/opsin_params.h
pub(crate) const JXL_BIAS: f32 = 0.003_793_073_3;
pub(crate) const JXL_INVERSE: [[f64; 3]; 3] = [
    [11.031566901960783, -9.866943921568629, -0.16462299647058826],
    [-3.254147380392157, 4.418770392156863, -0.16462299647058826],
    [-3.6588512862745097, 2.7129230470588235, 1.9459282392156863],
];
const BA_MATRIX: [[f64; 3]; 3] = [
    [0.2995655034005832, 0.6337308783382594, 0.07770561782098197],
    [0.22158691104574774, 0.6939138804411614, 0.0987313588422],
    [0.02, 0.02, 0.2048012904102613],
];
const BA_BIAS: [f32; 3] = [1.755_748_4, 1.755_748_4, 12.226_455];
fn uncube([x, y, b]: [f32; 3]) -> [f32; 3] {
    let bias = JXL_BIAS.cbrt();
    [y + x + bias, y - x + bias, b + bias].map(|u| u * u * u - JXL_BIAS)
}

/// Pull source; construction validates every active transformed sample before any clamping.
/// Linear values are relative linear-sRGB, with finite out-of-range values preserved.
#[derive(Clone, Copy)]
pub struct JxlInput<'a> {
    planes: Planes<'a>,
    transform: Option<[[f32; 3]; 3]>,
    mode: XybMode,
    viewing_intensity: f32,
}
impl<'a> JxlInput<'a> {
    /// Direct linear-sRGB planes. No encoded-sRGB LUT or full-image RGB copy.
    pub fn jxlrgb(planes: Planes<'a>) -> Self {
        Self {
            planes,
            transform: None,
            mode: XybMode::Exact,
            viewing_intensity: 0.0,
        }
    }
    /// Standard, unscaled JXL XYB (not encoder-scaled XYB or a custom opsin matrix).
    /// `I_B * (255 / I_J) * A_unit` is composed once in f64 then rounded to f32.
    pub fn jxl_xyb(
        planes: Planes<'a>,
        source_intensity: f32,
        viewing_intensity: f32,
        mode: XybMode,
    ) -> RdoResult<Self> {
        if !source_intensity.is_finite()
            || source_intensity <= 0.0
            || !viewing_intensity.is_finite()
            || viewing_intensity <= 0.0
        {
            return Err(RdoError::InvalidConfig(
                "positive finite target intensities required",
            ));
        }
        let scale = f64::from(viewing_intensity) * (255.0 / f64::from(source_intensity));
        let transform = core::array::from_fn(|r| {
            core::array::from_fn(|c| {
                (scale
                    * (0..3)
                        .map(|k| BA_MATRIX[r][k] * JXL_INVERSE[k][c])
                        .sum::<f64>()) as f32
            })
        });
        if transform.iter().flatten().any(|v| !v.is_finite()) {
            return Err(RdoError::InvalidInput("XYB matrix overflow"));
        }
        let input = Self {
            planes,
            transform: Some(transform),
            mode,
            viewing_intensity,
        };
        for y in 0..planes.height {
            for x in 0..planes.width {
                if input.pixel(x, y).iter().any(|v| !v.is_finite()) {
                    return Err(RdoError::InvalidInput("XYB cube/matrix overflow"));
                }
            }
        }
        Ok(input)
    }
    pub fn size(&self) -> (usize, usize) {
        self.planes.size()
    }
    fn pixel(&self, x: usize, y: usize) -> [f32; 3] {
        let p = self.planes.pixel(x, y);
        match self.transform {
            None => p,
            Some(a) => {
                let u = uncube(p);
                core::array::from_fn(|c| {
                    a[c][0] * u[0] + a[c][1] * u[1] + a[c][2] * u[2] + BA_BIAS[c]
                })
            }
        }
    }
    pub(crate) fn admit(&self, config: &RdoConfig) -> RdoResult<()> {
        if self.transform.is_some() && self.viewing_intensity != config.intensity_target {
            return Err(RdoError::InvalidConfig(
                "XYB viewing intensity must match metric",
            ));
        }
        if self.transform.is_none() {
            for y in 0..self.planes.height {
                for x in 0..self.planes.width {
                    let [r, g, b] = self.pixel(x, y).map(|v| v * config.intensity_target);
                    let p = opsin::opsin_absorbance(r, g, b, false);
                    if !r.is_finite()
                        || !g.is_finite()
                        || !b.is_finite()
                        || !p.0.is_finite()
                        || !p.1.is_finite()
                        || !p.2.is_finite()
                    {
                        return Err(RdoError::InvalidInput("RGB absorbance overflow"));
                    }
                }
            }
        }
        Ok(())
    }
}
impl row_psycho::RowSource for JxlInput<'_> {
    fn size(&self) -> (usize, usize) {
        self.size()
    }
    fn opsin(&self, a: &[f32], b: &[f32], intensity: f32, w: usize, out: &mut [f32]) {
        if self.transform.is_some() {
            raw_opsin_row(a, b, w, self.mode == XybMode::ExperimentalLocal, out);
        } else {
            row_psycho::encoded_opsin(a, b, intensity, w, out);
        }
    }
    fn cheap(&self) -> bool {
        self.mode == XybMode::ExperimentalLocal
    }
    fn row(&self, y: usize, factor: usize, out: [&mut [f32]; 3]) {
        let [r, g, b] = out;
        for (x, ((r, g), b)) in r.iter_mut().zip(g).zip(b).enumerate() {
            let x = x * factor;
            let a = self.pixel(x, y);
            let value = if factor == 1 {
                a
            } else {
                let right = (x + 1 < self.planes.width).then(|| self.pixel(x + 1, y));
                let down = (y + 1 < self.planes.height).then(|| self.pixel(x, y + 1));
                match (right, down) {
                    (Some(right), Some(down)) => {
                        let corner = self.pixel(x + 1, y + 1);
                        core::array::from_fn(|c| (a[c] + right[c] + down[c] + corner[c]) * 0.25)
                    }
                    (Some(right), None) => core::array::from_fn(|c| (a[c] + right[c]) * 0.5),
                    (None, Some(down)) => core::array::from_fn(|c| (a[c] + down[c]) * 0.5),
                    (None, None) => a,
                }
            };
            [*r, *g, *b] = value;
        }
    }
}

pub(crate) fn raw_opsin_row(a: &[f32], blurred: &[f32], w: usize, cheap: bool, out: &mut [f32]) {
    for x in 0..w {
        let v: [f32; 3] = core::array::from_fn(|c| {
            let i = c * w + x;
            let adaptation = if cheap { a[i] } else { blurred[i] };
            let p = adaptation.max(BA_BIAS[c]).max(1e-4);
            (a[i] * (opsin::gamma(p) / p).max(1e-4)).max(BA_BIAS[c])
        });
        out[x] = v[0] - v[1];
        out[w + x] = v[0] + v[1];
        out[2 * w + x] = v[2];
    }
}

/// Configuration of the frozen row-Malta arithmetic. No fitted constants.
#[derive(Clone, Copy, Debug)]
pub struct RdoConfig {
    pub intensity_target: f32,
    pub single_resolution: bool,
}
impl Default for RdoConfig {
    fn default() -> Self {
        Self {
            intensity_target: 80.0,
            single_resolution: false,
        }
    }
}
impl RdoConfig {
    fn params(&self) -> RdoResult<ButteraugliParams> {
        if !self.intensity_target.is_finite() || self.intensity_target <= 0.0 {
            return Err(RdoError::InvalidConfig("invalid viewing intensity"));
        }
        if cfg!(any(
            feature = "coarse-gaussian",
            feature = "native-gaussian",
            feature = "native-mask",
            feature = "phase-rows",
            feature = "tiles",
            feature = "compact",
            feature = "sparse",
            feature = "pooled",
            feature = "perceptual",
            feature = "physical",
            feature = "simd-opsin",
            feature = "wide-malta",
            feature = "native-uhf"
        )) {
            return Err(RdoError::InvalidConfig(
                "JXL-RDO requires the frozen row-Malta feature family",
            ));
        }
        Ok(ButteraugliParams::default()
            .with_intensity_target(self.intensity_target)
            .with_single_resolution(self.single_resolution))
    }
}
/// Diagnostics are opt-in; None retains no full-image map at either scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapRequest {
    None,
    Diffmap,
}
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Norms {
    pub max: f64,
    pub p1: f64,
    pub p2: f64,
    pub p3: f64,
    pub p6: f64,
}
#[derive(Debug)]
pub struct RdoEvaluation {
    pub norms: Norms,
    pub diffmap: Option<Vec<f32>>,
    pub width: usize,
    pub height: usize,
}
/// Rectangle in parent-cache pixels. Half-scale parents require even origins.
#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}
/// Caller-owned reusable temporary storage. References hold no pools or locks.
pub struct MargarineScratch {
    pool: image::BufferPool,
}
impl Default for MargarineScratch {
    fn default() -> Self {
        Self {
            pool: image::BufferPool::with_capacity(32),
        }
    }
}
impl MargarineScratch {
    pub fn release(&mut self) {
        self.pool.clear();
    }
    pub fn retained_bytes(&self) -> usize {
        self.pool.retained_bytes()
    }
}
struct CachedScale {
    bands: psycho::PsychoImage,
    mask: mask::PrecomputedMask,
}
fn plane_mut(p: &mut psycho::PsychoImage, c: usize) -> &mut image::ImageF {
    match c {
        0..=1 => &mut p.uhf[c],
        2..=3 => &mut p.hf[c - 2],
        4..=6 => p.mf.plane_mut(c - 4),
        _ => p.lf.plane_mut(c - 7),
    }
}
fn slice_bands(p: &psycho::PsychoImage, r: Rect) -> psycho::PsychoImage {
    let v = |p: &image::ImageF| p.view(r.x, r.y, r.width, r.height);
    psycho::PsychoImage {
        uhf: p.uhf.each_ref().map(v),
        hf: p.hf.each_ref().map(v),
        mf: image::Image3F::from_planes(v(p.mf.plane(0)), v(p.mf.plane(1)), v(p.mf.plane(2))),
        lf: image::Image3F::from_planes(v(p.lf.plane(0)), v(p.lf.plane(1)), v(p.lf.plane(2))),
    }
}
impl CachedScale {
    fn prepare(
        input: &dyn row_psycho::RowSource,
        factor: usize,
        config: RdoConfig,
        pace: &mut Paced<'_>,
    ) -> PulseResult<Self> {
        let pool = image::BufferPool::with_capacity(0);
        let mut graph = row_psycho::Graph::new(input, factor, config.intensity_target);
        pace.check()?;
        let mut bands =
            graph.prepare_rows(0, input.size().1.div_ceil(factor), &pool, || pace.step(1))?;
        pace.check()?;
        let mut mask = mask::precompute_reference_mask(&bands.hf, &bands.uhf, &pool);
        for c in 0..10 {
            plane_mut(&mut bands, c).freeze();
        }
        mask.mask.freeze();
        mask.blurred.freeze();
        Ok(Self { bands, mask })
    }
    fn slice(&self, r: Rect) -> Self {
        Self {
            bands: slice_bands(&self.bands, r),
            mask: mask::PrecomputedMask {
                mask: self.mask.mask.view(r.x, r.y, r.width, r.height),
                blurred: self.mask.blurred.view(r.x, r.y, r.width, r.height),
            },
        }
    }
}
/// Owned immutable reference decomposition and reference masks at both scales.
/// Region comparisons borrow this cache; there is no stored source RGB or crop.
pub struct MargarineRef {
    config: RdoConfig,
    cheap: bool,
    full: CachedScale,
    half: Option<CachedScale>,
    width: usize,
    height: usize,
}
impl MargarineRef {
    pub fn new(reference: JxlInput<'_>, config: RdoConfig) -> RdoResult<Self> {
        without_stop(Self::new_with_pulse(reference, config, &NoPulse))
    }
    /// Prepare owned reference bands with completed-row progress and cooperative
    /// cancellation in the frequency row walk. Units cover every active scale.
    pub fn new_with_pulse(
        reference: JxlInput<'_>,
        config: RdoConfig,
        pulse: &dyn Pulse,
    ) -> PulseResult<Self> {
        pulse.check()?;
        config.params()?;
        reference.admit(&config)?;
        let (width, height) = reference.size();
        geometry(width, height)?;
        if width < 8 || height < 8 {
            return Err(RdoError::InvalidInput("minimum size is 8 by 8").into());
        }
        let half = !config.single_resolution && width >= 15 && height >= 15;
        let rows = height + if half { height.div_ceil(2) } else { 0 };
        row_operation(pulse, "prepare frequency rows", rows, |leaf| {
            let mut pace = Paced::new(leaf, 32);
            let result = (|| {
                let full = CachedScale::prepare(&reference, 1, config, &mut pace)?;
                let half = if half {
                    Some(CachedScale::prepare(&reference, 2, config, &mut pace)?)
                } else {
                    None
                };
                Ok(Self {
                    config,
                    cheap: reference.cheap(),
                    full,
                    half,
                    width,
                    height,
                })
            })();
            finish_rows(pace, result)
        })
    }
    pub fn size(&self) -> (usize, usize) {
        (self.width, self.height)
    }
    pub(crate) fn config(&self) -> RdoConfig {
        self.config
    }
    pub fn memory_bytes(&self) -> usize {
        core::mem::size_of::<Self>()
            + self.full.bands.byte_size()
            + self.full.mask.byte_size()
            + self
                .half
                .as_ref()
                .map_or(0, |s| s.bands.byte_size() + s.mask.byte_size())
            + 12 * (1 + usize::from(self.half.is_some()))
                * (core::mem::size_of::<Vec<f32>>() + 2 * core::mem::size_of::<usize>())
    }
    /// Conservative persistent cache estimate including backing metadata, excluding scratch.
    pub fn memory_estimate(w: usize, h: usize, config: RdoConfig) -> Option<usize> {
        geometry(w, h).ok()?;
        config.params().ok()?;
        if w < 8 || h < 8 {
            return None;
        }
        let plane =
            |w: usize, h: usize| ((w.checked_add(15)? & !15).checked_mul(h)?).checked_mul(4);
        let half = !config.single_resolution && w >= 15 && h >= 15;
        let payload = plane(w, h)?
            .checked_add(if half {
                plane(w.div_ceil(2), h.div_ceil(2))?
            } else {
                0
            })?
            .checked_mul(12)?;
        payload
            .checked_add(core::mem::size_of::<Self>())?
            .checked_add(
                12 * (1 + usize::from(half))
                    * (core::mem::size_of::<Vec<f32>>() + 2 * core::mem::size_of::<usize>()),
            )
    }
    pub fn validate_region(&self, r: Rect) -> RdoResult<()> {
        if r.width < 8
            || r.height < 8
            || r.x.checked_add(r.width).is_none_or(|n| n > self.width)
            || r.y.checked_add(r.height).is_none_or(|n| n > self.height)
            || (self.half.is_some() && (!r.x.is_multiple_of(2) || !r.y.is_multiple_of(2)))
        {
            return Err(RdoError::InvalidRegion);
        }
        Ok(())
    }
    pub fn compare(
        &self,
        candidate: JxlInput<'_>,
        scratch: &mut MargarineScratch,
        maps: MapRequest,
    ) -> RdoResult<RdoEvaluation> {
        self.compare_region(
            Rect {
                x: 0,
                y: 0,
                width: self.width,
                height: self.height,
            },
            candidate,
            scratch,
            maps,
        )
    }
    /// Slices parent cached bands and masks directly; no reference recomputation or crop pixels.
    /// Candidate preprocessing uses region-local boundaries, unlike parent cached reference context.
    pub fn compare_region(
        &self,
        r: Rect,
        candidate: JxlInput<'_>,
        scratch: &mut MargarineScratch,
        maps: MapRequest,
    ) -> RdoResult<RdoEvaluation> {
        without_stop(self.compare_with_pulse(r, candidate, scratch, maps, &NoPulse))
    }
    /// Compare a full frame or parent-cache rectangle, counting each completed
    /// full/half-scale output row exactly once. Non-reporting pulses never plan.
    pub fn compare_with_pulse(
        &self,
        r: Rect,
        candidate: JxlInput<'_>,
        scratch: &mut MargarineScratch,
        maps: MapRequest,
        pulse: &dyn Pulse,
    ) -> PulseResult<RdoEvaluation> {
        pulse.check()?;
        self.validate_region(r)?;
        if candidate.size() != (r.width, r.height) {
            return Err(RdoError::DimensionMismatch.into());
        }
        candidate.admit(&self.config)?;
        if candidate.cheap() != self.cheap {
            return Err(
                RdoError::InvalidConfig("exact and experimental reference modes differ").into(),
            );
        }
        let rows = r.height
            + if self.half.is_some() {
                r.height.div_ceil(2)
            } else {
                0
            };
        row_operation(pulse, "compare output rows", rows, |leaf| {
            let mut pace = Paced::new(leaf, 32);
            let result = self.compare_rows(r, &candidate, scratch, maps, &mut pace);
            finish_rows(pace, result)
        })
    }
    fn compare_rows(
        &self,
        r: Rect,
        input: &dyn row_psycho::RowSource,
        scratch: &mut MargarineScratch,
        maps: MapRequest,
        pace: &mut Paced<'_>,
    ) -> PulseResult<RdoEvaluation> {
        pace.check()?;
        let full = self.full.slice(r);
        let half = self.half.as_ref().map(|s| {
            s.slice(Rect {
                x: r.x / 2,
                y: r.y / 2,
                width: r.width.div_ceil(2),
                height: r.height.div_ceil(2),
            })
        });
        let mut full_stream = ScaleStream::new(&full, input, 1, self.config, &scratch.pool);
        let mut half_stream = half
            .as_ref()
            .map(|s| ScaleStream::new(s, input, 2, self.config, &scratch.pool));
        let mut map = if maps == MapRequest::Diffmap {
            let mut v = Vec::new();
            v.try_reserve_exact(r.width * r.height)
                .map_err(RdoError::from)?;
            Some(v)
        } else {
            None
        };
        let mut norms = Accumulator::default();
        let mut row = Vec::new();
        row.try_reserve_exact(r.width).map_err(RdoError::from)?;
        row.resize(r.width, 0.0);
        for y in 0..r.height {
            row.copy_from_slice(full_stream.row(y));
            if let Some(sub) = &mut half_stream {
                let sub = sub.row(y / 2);
                for (x, v) in row.iter_mut().enumerate() {
                    *v = v.mul_add(0.85, 0.5 * sub[x / 2]);
                }
            }
            if row.iter().any(|v| !v.is_finite()) {
                return Err(RdoError::InvalidInput("nonfinite metric output").into());
            }
            norms.row(&row);
            if let Some(map) = &mut map {
                map.extend_from_slice(&row);
            }
            pace.step(1 + u64::from(half_stream.is_some() && y.is_multiple_of(2)))?;
        }
        Ok(RdoEvaluation {
            norms: norms.finish(r.width * r.height),
            diffmap: map,
            width: r.width,
            height: r.height,
        })
    }
}
struct ScaleWork {
    bands: psycho::PsychoImage,
    ac: image::Image3F,
    reference: CachedScale,
}
struct ScaleStream<'a> {
    reference: &'a CachedScale,
    graph: row_psycho::Graph<'a>,
    pool: &'a image::BufferPool,
    work: Option<ScaleWork>,
    row: Vec<f32>,
    start: usize,
    end: usize,
    height: usize,
}
impl<'a> ScaleStream<'a> {
    fn new(
        reference: &'a CachedScale,
        input: &'a dyn row_psycho::RowSource,
        factor: usize,
        config: RdoConfig,
        pool: &'a image::BufferPool,
    ) -> Self {
        Self {
            reference,
            graph: row_psycho::Graph::new(input, factor, config.intensity_target),
            pool,
            work: None,
            row: vec![0.0; input.size().0.div_ceil(factor)],
            start: 0,
            end: 0,
            height: input.size().1.div_ceil(factor),
        }
    }
    fn release(&mut self) {
        if let Some(work) = self.work.take() {
            work.bands.recycle(self.pool);
            work.ac.recycle(self.pool);
        }
    }
    fn row(&mut self, y: usize) -> &[f32] {
        if y >= self.end {
            self.release();
            let halo = 4.max(crate::blur::support(crate::consts::MASK_RADIUS) + 3);
            self.start = y.saturating_sub(halo) / 4 * 4;
            self.end = (y + 128).min(self.height);
            let bottom = (self.end + halo)
                .div_ceil(4)
                .saturating_mul(4)
                .min(self.height);
            let r = Rect {
                x: 0,
                y: self.start,
                width: self.reference.bands.width(),
                height: bottom - self.start,
            };
            let reference = self.reference.slice(r);
            let bands = self.graph.prepare(self.start, bottom, self.pool);
            let mut ac = bounded_diff::compute(&reference.bands, &bands, 1.0, self.pool);
            mask::apply_mask_correction_precomputed(
                &reference.mask,
                &bands.hf,
                &bands.uhf,
                Some(ac.plane_mut(1)),
                self.pool,
            );
            self.work = Some(ScaleWork {
                reference,
                bands,
                ac,
            });
        }
        let work = self.work.as_ref().unwrap();
        combine_row(
            &work.reference.mask.mask,
            &work.reference.bands.lf,
            &work.bands.lf,
            &work.ac,
            y - self.start,
            &mut self.row,
        );
        &self.row
    }
}
impl Drop for ScaleStream<'_> {
    fn drop(&mut self) {
        self.release();
    }
}
// Exact expression/order from vendor/butteraugli/diff.rs::combine_channels_to_diffmap_fused,
// adapted to one logical row. No final-map plane is allocated, even for tiny inputs.
fn combine_row(
    mask: &image::ImageF,
    a: &image::Image3F,
    b: &image::Image3F,
    ac: &image::Image3F,
    y: usize,
    out: &mut [f32],
) {
    use crate::consts::*;
    let m = mask.row(y);
    let aa = [0, 1, 2].map(|c| a.plane(c).row(y));
    let bb = [0, 1, 2].map(|c| b.plane(c).row(y));
    let cc = [0, 1, 2].map(|c| ac.plane(c).row(y));
    for (x, v) in out.iter_mut().enumerate() {
        let c_y = MASK_Y_MUL as f32 / (MASK_Y_SCALER as f32).mul_add(m[x], MASK_Y_OFFSET as f32);
        let r_y = GLOBAL_SCALE.mul_add(c_y, GLOBAL_SCALE);
        let maskval = r_y * r_y;
        let c_dc =
            MASK_DC_Y_MUL as f32 / (MASK_DC_Y_SCALER as f32).mul_add(m[x], MASK_DC_Y_OFFSET as f32);
        let r_dc = GLOBAL_SCALE.mul_add(c_dc, GLOBAL_SCALE);
        let dc_maskval = r_dc * r_dc;
        let [d0, d1, d2] = core::array::from_fn(|c| aa[c][x] - bb[c][x]);
        let dc = (d0 * d0 * WMUL[6] as f32 * 1.0).mul_add(
            dc_maskval,
            (d1 * d1 * WMUL[7] as f32).mul_add(dc_maskval, d2 * d2 * WMUL[8] as f32 * dc_maskval),
        );
        let ac = (cc[0][x] * 1.0).mul_add(maskval, cc[1][x].mul_add(maskval, cc[2][x] * maskval));
        *v = (dc + ac).sqrt();
    }
}
#[derive(Default)]
struct Accumulator {
    max: f64,
    sums: [[f64; 3]; 3],
    p3: [[f64; 8]; 3],
}
impl Accumulator {
    fn row(&mut self, row: &[f32]) {
        for (x, &v) in row.iter().enumerate() {
            let d = f64::from(v);
            self.max = self.max.max(d);
            for (j, p) in [1.0, 2.0, 6.0].into_iter().enumerate() {
                let a = d.powf(p);
                let b = a * a;
                self.sums[j][0] += a;
                self.sums[j][1] += b;
                self.sums[j][2] += b * b;
            }
            let lane = if x < row.len() / 8 * 8 { x % 8 } else { 0 };
            let d3 = d * d * d;
            let d6 = d3 * d3;
            self.p3[0][lane] += d3;
            self.p3[1][lane] += d6;
            self.p3[2][lane] += d6 * d6;
        }
    }
    fn finish(self, n: usize) -> Norms {
        let inv = 1.0 / n as f64;
        let reduce = |s: [f64; 3], p: f64| {
            s.into_iter()
                .enumerate()
                .map(|(i, s)| (inv * s).powf(1.0 / (p * f64::from(1u32 << i))))
                .sum::<f64>()
                / 3.0
        };
        Norms {
            max: self.max,
            p1: reduce(self.sums[0], 1.0),
            p2: reduce(self.sums[1], 2.0),
            p3: reduce(self.p3.map(|s| s.iter().sum()), 3.0),
            p6: reduce(self.sums[2], 6.0),
        }
    }
}
/// Uncached native evaluation (reference preparation included).
pub fn compare_jxl(
    reference: JxlInput<'_>,
    candidate: JxlInput<'_>,
    config: RdoConfig,
    maps: MapRequest,
) -> RdoResult<RdoEvaluation> {
    MargarineRef::new(reference, config)?.compare(candidate, &mut MargarineScratch::default(), maps)
}

#[cfg(test)]
#[path = "rdo_tests.rs"]
pub(crate) mod tests;
