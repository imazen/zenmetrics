//! Optional zenpsy adapter. Supports BT.709, Display P3, and BT.2020 SDR
//! (`RGB8`/`RGB16`/`RGBF32` sRGB and `RGBF32` linear packed or planar); XYB
//! stays codec-specific.
use crate::{
    JxlInput, MapRequest as NativeMaps, MargarineRef, MargarineScratch, Planes, RdoConfig,
    RdoError, RdoEvaluation, Rect,
};
use api::zenpixels::{
    AlphaMode, ColorSpace, Orientation, PixelRect, PlaneFormat, PlaneRole, Primaries, SampleLayout,
    SampleType, SignalRange, Transfer,
};
use zenpsy_api::{self as api, helpers, *};

const FAMILY: &str = "margarine";
static SPECS: [ScoreSpec; 5] = [
    ScoreSpec::new("max", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_spatial_pooling(SpatialPooling::Max),
    ScoreSpec::new("p1", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_spatial_pooling(SpatialPooling::Mean),
    ScoreSpec::new("p2", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_spatial_pooling(SpatialPooling::Lp(2)),
    ScoreSpec::new("p3", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_spatial_pooling(SpatialPooling::Lp(3)),
    ScoreSpec::new("p6", Direction::Lower)
        .with_perfect(0.0)
        .with_scale(ScoreScale::PerceptualDistance)
        .with_spatial_pooling(SpatialPooling::Lp(6)),
];
static MAP_SPECS: [ScoreSpec; 1] = [ScoreSpec::new("diffmap", Direction::Lower)
    .with_perfect(0.0)
    .with_scale(ScoreScale::PerceptualDistance)
    .with_map_normalization(MapNormalization::Density)
    .with_spatial_pooling(SpatialPooling::Max)];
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
    if o.skip_scores() && !o.diagnostics() {
        return fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY));
    }
    helpers::validate_map_request(o, ["diffmap"]).map_err(|e| helpers::context(e, FAMILY))?;
    Ok(())
}

fn force_serial(o: EvalOpts<'_>) -> bool {
    // Margarine uses Rayon's global pool and cannot cap it to an arbitrary
    // n > 1 without spawning more than n workers; running serially for any
    // explicit ceiling obeys `threads <= n` without initializing Rayon.
    o.max_threads().is_some()
}
fn maps(o: EvalOpts<'_>) -> NativeMaps {
    if o.map_request().wants_key("diffmap") {
        NativeMaps::Diffmap
    } else {
        NativeMaps::None
    }
}
fn assessment(result: RdoEvaluation, skip_scores: bool) -> MetricResult<helpers::Assessment> {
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
    if skip_scores {
        return helpers::Assessment::from_maps(maps).map_err(|e| helpers::context(e, FAMILY));
    }
    let n = result.norms;
    let mut values = helpers::reserved(5)?;
    values.extend([n.max, n.p1, n.p2, n.p3, n.p6]);
    helpers::Assessment::new(&SPECS, values, maps).map_err(|e| helpers::context(e, FAMILY))
}
const P3_TO_BT709: [[f32; 3]; 3] = match Primaries::DisplayP3.gamut_matrix_to(Primaries::Bt709) {
    Some(m) => m,
    None => unreachable!(),
};
const BT2020_TO_BT709: [[f32; 3]; 3] = match Primaries::Bt2020.gamut_matrix_to(Primaries::Bt709) {
    Some(m) => m,
    None => unreachable!(),
};

#[inline]
fn srgb_f32_to_linear(v: f32) -> f32 {
    let v = v.clamp(0.0, 1.0);
    if v <= 0.04045 {
        v * (1.0 / 12.92)
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn gamut_to_bt709(rgb: [f32; 3], primaries: Primaries) -> [f32; 3] {
    let m = match primaries {
        Primaries::Bt709 => return rgb,
        Primaries::DisplayP3 => &P3_TO_BT709,
        Primaries::Bt2020 => &BT2020_TO_BT709,
        _ => unreachable!("validated primaries"),
    };
    let (r, g, b) = (f64::from(rgb[0]), f64::from(rgb[1]), f64::from(rgb[2]));
    [
        (f64::from(m[0][0]) * r + f64::from(m[0][1]) * g + f64::from(m[0][2]) * b) as f32,
        (f64::from(m[1][0]) * r + f64::from(m[1][1]) * g + f64::from(m[1][2]) * b) as f32,
        (f64::from(m[2][0]) * r + f64::from(m[2][1]) * g + f64::from(m[2][2]) * b) as f32,
    ]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClassifiedKind {
    Rgb8Srgb(Primaries),
    Rgb16Srgb(Primaries),
    RgbF32Srgb(Primaries),
    RgbF32Linear(Primaries),
    PlanarF32Linear(Primaries),
}

fn classify_color(color: &ColorSpace, is_planar: bool) -> MetricResult<(Primaries, Transfer)> {
    let ColorSpace::Rgb {
        primaries,
        transfer,
        range,
        alpha,
        diffuse_white,
        ..
    } = *color
    else {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    };
    if range != SignalRange::Full
        || alpha != AlphaMode::None
        || diffuse_white.is_some()
        || !matches!(
            primaries,
            Primaries::Bt709 | Primaries::DisplayP3 | Primaries::Bt2020
        )
    {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    let transfer_ok = if is_planar {
        transfer == Transfer::Linear
    } else {
        matches!(transfer, Transfer::Srgb | Transfer::Linear)
    };
    if !transfer_ok {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    Ok((primaries, transfer))
}

fn classify_spec(spec: &FrameSpec, min_size: (u32, u32)) -> MetricResult<ClassifiedKind> {
    let (w, h) = spec.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if spec.orientation() != Orientation::Identity || spec.has_hdr() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    let kind = match spec.layout() {
        FrameLayoutSpec::Packed(fmt) => {
            let (prim, tf) = classify_color(fmt.color(), false)?;
            match (fmt.layout(), tf) {
                (SampleLayout::RGB8, Transfer::Srgb) => ClassifiedKind::Rgb8Srgb(prim),
                (SampleLayout::RGB16, Transfer::Srgb) => ClassifiedKind::Rgb16Srgb(prim),
                (SampleLayout::RGBF32, Transfer::Srgb) => ClassifiedKind::RgbF32Srgb(prim),
                (SampleLayout::RGBF32, Transfer::Linear) => ClassifiedKind::RgbF32Linear(prim),
                _ => {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
                }
            }
        }
        FrameLayoutSpec::Planar(p) => {
            let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
            if p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.signal_range().is_some_and(|r| r != SignalRange::Full)
                || p.alpha_mode().is_some_and(|a| a != AlphaMode::None)
                || p.planes()
                    .iter()
                    .enumerate()
                    .any(|(i, pl)| *pl != PlaneFormat::new(roles[i], SampleType::F32))
            {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            }
            let c = p.color().ok_or_else(|| {
                whereat::at(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY))
            })?;
            let (prim, _) = classify_color(c, true)?;
            ClassifiedKind::PlanarF32Linear(prim)
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    };
    if w < min_size.0 || h < min_size.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    Ok(kind)
}

fn classify_frame(frame: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<ClassifiedKind> {
    let (w, h) = frame.size();
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if o.max_pixels()
        .is_some_and(|cap| u64::from(w) * u64::from(h) > cap)
    {
        return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
    }
    if !frame.hdr().is_empty() {
        return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
    }
    let kind = match frame {
        FrameView::Packed(p) => {
            if p.orientation() != Orientation::Identity {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            }
            let (prim, tf) = classify_color(p.format().color(), false)?;
            match (p.format().layout(), tf) {
                (SampleLayout::RGB8, Transfer::Srgb) => ClassifiedKind::Rgb8Srgb(prim),
                (SampleLayout::RGB16, Transfer::Srgb) => ClassifiedKind::Rgb16Srgb(prim),
                (SampleLayout::RGBF32, Transfer::Srgb) => ClassifiedKind::RgbF32Srgb(prim),
                (SampleLayout::RGBF32, Transfer::Linear) => ClassifiedKind::RgbF32Linear(prim),
                _ => {
                    return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
                }
            }
        }
        FrameView::Planar(p) => {
            let roles = [PlaneRole::R, PlaneRole::G, PlaneRole::B];
            if p.orientation() != Orientation::Identity
                || p.planes().len() != 3
                || p.matrix_coefficients().is_some()
                || p.effective_range().is_some_and(|r| r != SignalRange::Full)
                || p.effective_alpha().is_some_and(|a| a != AlphaMode::None)
                || p.planes().iter().enumerate().any(|(i, pl)| {
                    pl.width() != w
                        || pl.height() != h
                        || pl.format() != PlaneFormat::new(roles[i], SampleType::F32)
                })
            {
                return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY));
            }
            let c = p.color().ok_or_else(|| {
                whereat::at(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY))
            })?;
            let (prim, _) = classify_color(c, true)?;
            ClassifiedKind::PlanarF32Linear(prim)
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    };
    if w < MIN_DIM.0 || h < MIN_DIM.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    Ok(kind)
}

#[inline]
fn read_u16_ne(b: &[u8], off: usize) -> u16 {
    u16::from_ne_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_f32_ne(b: &[u8], off: usize) -> f32 {
    f32::from_ne_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

// Preserve independent native planar pitches for BT.709 linear; direct-convert
// RGB16, RGBF32 sRGB, and wide-gamut Display P3 / BT.2020 into fallible planes.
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
    let kind = classify_frame(frame, o)?;
    if matches!(
        kind,
        ClassifiedKind::Rgb8Srgb(Primaries::Bt709)
            | ClassifiedKind::RgbF32Linear(Primaries::Bt709)
            | ClassifiedKind::PlanarF32Linear(Primaries::Bt709)
    ) {
        let input =
            helpers::validate_rgb(frame, o, MIN_DIM).map_err(|e| helpers::context(e, FAMILY))?;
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
        let data =
            helpers::extract_rgb(frame, o, MIN_DIM).map_err(|e| helpers::context(e, FAMILY))?;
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
        return f(JxlInput::jxlrgb(view));
    }

    let (w_u32, h_u32) = frame.size();
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let n = w
        .checked_mul(h)
        .ok_or_else(|| native(RdoError::InvalidInput("input overflow")))?;
    let mut planes: [Vec<f32>; 3] = [
        helpers::reserved(n)?,
        helpers::reserved(n)?,
        helpers::reserved(n)?,
    ];
    match (kind, frame) {
        (ClassifiedKind::Rgb8Srgb(prim), FrameView::Packed(p)) => {
            for y in 0..h_u32 {
                if y & 63 == 0 {
                    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
                }
                for px in p.row(y).as_chunks::<3>().0.iter().take(w) {
                    let lin = [
                        crate::opsin::srgb_to_linear(px[0]),
                        crate::opsin::srgb_to_linear(px[1]),
                        crate::opsin::srgb_to_linear(px[2]),
                    ];
                    let out = gamut_to_bt709(lin, prim);
                    planes[0].push(out[0]);
                    planes[1].push(out[1]);
                    planes[2].push(out[2]);
                }
            }
        }
        (ClassifiedKind::Rgb16Srgb(prim), FrameView::Packed(p)) => {
            const INV: f32 = 1.0 / 65_535.0;
            for y in 0..h_u32 {
                if y & 63 == 0 {
                    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
                }
                for px in p.row(y).as_chunks::<6>().0.iter().take(w) {
                    let lin = [
                        srgb_f32_to_linear(f32::from(read_u16_ne(px, 0)) * INV),
                        srgb_f32_to_linear(f32::from(read_u16_ne(px, 2)) * INV),
                        srgb_f32_to_linear(f32::from(read_u16_ne(px, 4)) * INV),
                    ];
                    let out = gamut_to_bt709(lin, prim);
                    planes[0].push(out[0]);
                    planes[1].push(out[1]);
                    planes[2].push(out[2]);
                }
            }
        }
        (ClassifiedKind::RgbF32Srgb(prim), FrameView::Packed(p)) => {
            for y in 0..h_u32 {
                if y & 63 == 0 {
                    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
                }
                for px in p.row(y).as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    let lin = [
                        srgb_f32_to_linear(r),
                        srgb_f32_to_linear(g),
                        srgb_f32_to_linear(b),
                    ];
                    let out = gamut_to_bt709(lin, prim);
                    planes[0].push(out[0]);
                    planes[1].push(out[1]);
                    planes[2].push(out[2]);
                }
            }
        }
        (ClassifiedKind::RgbF32Linear(prim), FrameView::Packed(p)) => {
            for y in 0..h_u32 {
                if y & 63 == 0 {
                    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
                }
                for px in p.row(y).as_chunks::<12>().0.iter().take(w) {
                    let r = read_f32_ne(px, 0);
                    let g = read_f32_ne(px, 4);
                    let b = read_f32_ne(px, 8);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    let out = gamut_to_bt709([r, g, b], prim);
                    if !(out[0].is_finite() && out[1].is_finite() && out[2].is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    planes[0].push(out[0]);
                    planes[1].push(out[1]);
                    planes[2].push(out[2]);
                }
            }
        }
        (ClassifiedKind::PlanarF32Linear(prim), FrameView::Planar(p)) => {
            let ps = p.planes();
            for y in 0..h_u32 {
                if y & 63 == 0 {
                    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
                }
                let r_row = ps[0].row(y);
                let g_row = ps[1].row(y);
                let b_row = ps[2].row(y);
                for x in 0..w {
                    let off = x * 4;
                    let r = read_f32_ne(r_row, off);
                    let g = read_f32_ne(g_row, off);
                    let b = read_f32_ne(b_row, off);
                    if !(r.is_finite() && g.is_finite() && b.is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    let out = gamut_to_bt709([r, g, b], prim);
                    if !(out[0].is_finite() && out[1].is_finite() && out[2].is_finite()) {
                        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
                    }
                    planes[0].push(out[0]);
                    planes[1].push(out[1]);
                    planes[2].push(out[2]);
                }
            }
        }
        _ => return fail(MetricError::new(ErrorKind::UnsupportedInput).with_metric(FAMILY)),
    }
    let view = Planes::new(planes.each_ref().map(Vec::as_slice), w, h, [w; 3]).map_err(native)?;
    o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
    f(JxlInput::jxlrgb(view))
}
const MIN_DIM: (u32, u32) = (8, 8);

#[inline]
fn tag_family(e: whereat::At<MetricError>) -> whereat::At<MetricError> {
    helpers::context(e, FAMILY)
}

#[inline]
fn check_dims(w: u32, h: u32, query: &ResourceQuery<'_>) -> MetricResult<u64> {
    if w == 0 || h == 0 {
        return fail(MetricError::new(ErrorKind::InvalidInput).with_metric(FAMILY));
    }
    if w < MIN_DIM.0 || h < MIN_DIM.1 {
        return fail(MetricError::new(ErrorKind::TooSmall).with_metric(FAMILY));
    }
    crate::rdo::plan::check_geometry(w as usize, h as usize).map_err(native)?;
    let px = u64::from(w)
        .checked_mul(u64::from(h))
        .ok_or_else(|| whereat::at(MetricError::new(ErrorKind::Resource).with_metric(FAMILY)))?;
    if query.max_pixels().is_some_and(|cap| px > cap) {
        return fail(MetricError::new(ErrorKind::Resource).with_metric(FAMILY));
    }
    Ok(px)
}

#[inline]
fn check_map_request(req: MapRequest<'_>) -> MetricResult<bool> {
    match req {
        MapRequest::None => Ok(false),
        MapRequest::Named("") => {
            fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY))
        }
        MapRequest::NamedSet(ks) if ks.is_empty() || ks.iter().any(|k| k.is_empty()) => {
            fail(MetricError::new(ErrorKind::InvalidConfig).with_metric(FAMILY))
        }
        MapRequest::Native | MapRequest::Named("diffmap") => Ok(true),
        MapRequest::NamedSet(ks) if ks.iter().all(|&k| k == "diffmap") => Ok(true),
        _ => fail(MetricError::new(ErrorKind::NoMap).with_metric(FAMILY)),
    }
}

/// Exact `(copy_peak_bytes, live_during_call_bytes)` allocated by `with_input_inner`
/// for `spec` of dimensions `(w, h)`.
#[inline]
fn unpack_bytes(spec: &FrameSpec, w: u64, h: u64) -> (u64, u64) {
    let px = w.saturating_mul(h);
    if spec.is_linear_srgb_f32_planar() && spec.storage() != StorageKind::Banded {
        return (0, 0);
    }
    let planes_live = 12u64.saturating_mul(px);
    let extracted = match spec.layout() {
        FrameLayoutSpec::Packed(fmt)
            if fmt.layout() == SampleLayout::RGB8 && *fmt.color() == ColorSpace::SRGB =>
        {
            3u64.saturating_mul(px)
        }
        FrameLayoutSpec::Packed(fmt)
            if fmt.layout() == SampleLayout::RGBF32 && *fmt.color() == ColorSpace::LINEAR_SRGB =>
        {
            12u64.saturating_mul(px)
        }
        FrameLayoutSpec::Planar(_) if spec.is_linear_srgb_f32_planar() => 12u64.saturating_mul(px),
        // Direct conversion paths (RGB16 sRGB, RGBF32 sRGB, and wide-gamut
        // Display P3 / BT.2020) write directly into `planes` without `extract_rgb`.
        _ => 0,
    };
    (planes_live.saturating_add(extracted), planes_live)
}

const ASSESSMENT_SCORE_BYTES: u64 = (SPECS.len() * size_of::<(ScoreSpec, f64)>()) as u64;
const TEMP_SCORE_BYTES: u64 = (SPECS.len() * size_of::<f64>()) as u64;

#[inline]
const fn owned_output_bytes(px: u64, want_map: bool, delivery: OutputDelivery) -> u64 {
    if !matches!(delivery, OutputDelivery::Owned) {
        return 0;
    }
    let map_bytes = if want_map {
        px.saturating_mul(size_of::<f32>() as u64)
            .saturating_add(size_of::<helpers::MapData>() as u64)
    } else {
        0
    };
    ASSESSMENT_SCORE_BYTES.saturating_add(map_bytes)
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
fn pool_threads(query: &ResourceQuery<'_>) -> MetricResult<(usize, bool)> {
    #[cfg(feature = "rayon")]
    {
        if query.max_threads().is_some() {
            return Ok((1, false));
        }
        let pool = if rayon::current_thread_index().is_some() {
            rayon::current_num_threads()
        } else {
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
        };
        Ok((pool, true))
    }
    #[cfg(not(feature = "rayon"))]
    {
        let _ = query;
        Ok((1, false))
    }
}

#[inline]
const fn rayon_context_init(threads: usize, use_rayon: bool) -> MemoryFootprint {
    // Serial cold runs on Linux used up to 759 KiB of resident code and
    // allocator pages beyond the heap plan.
    let runtime = if cfg!(target_family = "wasm") {
        0
    } else {
        2 * 1024 * 1024
    };
    if use_rayon {
        let threads = threads as u64;
        // In tiny repeated cold calls, resident Rayon stacks and allocator
        // pages could exceed the process allowance even at 40 workers.
        let resident_worker = if cfg!(target_family = "wasm") {
            0
        } else {
            48 * 1024
        };
        MemoryFootprint::host_only(MemoryAmount::bounded(
            5_000 + 7_150 * threads,
            8_192 + (8_192 + resident_worker) * threads + runtime,
        ))
    } else if runtime > 0 {
        MemoryFootprint::host_only(MemoryAmount::bounded(0, runtime))
    } else {
        MemoryFootprint::ZERO
    }
}

fn parallel_allocator_residency(pixels: u64, parallel: bool) -> u64 {
    // With parallel distance bands, the Linux allocator retains pages from
    // work that has already been freed. At 2560x1440 the residual reached
    // 12,678 KiB. A single-arena control lowered it. Charge six bytes per
    // evaluated pixel to the upper bound, leaving the live-heap model exact.
    if parallel && !cfg!(target_family = "wasm") {
        pixels.saturating_mul(6)
    } else {
        0
    }
}

fn plan_margarine(
    config: RdoConfig,
    op: OperationKind,
    query: &ResourceQuery<'_>,
    bound_size: Option<(u32, u32)>,
    parent_has_half: Option<bool>,
) -> MetricResult<ResourcePlan> {
    match op {
        OperationKind::Evaluate => {
            classify_spec(query.reference(), MIN_DIM)?;
            classify_spec(query.effective_candidate(), MIN_DIM)?;
        }
        OperationKind::PrepareReference => {
            classify_spec(query.reference(), MIN_DIM)?;
        }
        OperationKind::WarmEvaluate | OperationKind::WarmRegionEvaluate { .. } => {
            classify_spec(query.effective_candidate(), MIN_DIM)?;
        }
        OperationKind::PrepareRegion { .. } => {}
        _ => return fail(MetricError::new(ErrorKind::UnsupportedRequest).with_metric(FAMILY)),
    }

    let want_map = check_map_request(query.map_request())?;
    let (threads, use_rayon) = pool_threads(query)?;
    let est_par = use_rayon && threads > 1;
    let bnd_par = use_rayon;
    let max_scaling = if bnd_par { 2 } else { 1 };
    let lanes = query.concurrency().get().min(u32::MAX as usize) as u32;
    let ctx = rayon_context_init(threads, use_rayon);
    let (prep_ns, eval_ns) = if config.single_resolution {
        (27, 52)
    } else {
        (33, 67)
    };
    // Lending uses the trait's default adapter and holds the whole result
    // during the callback. Owned delivery reports retained output separately.
    let score_bytes = if matches!(query.delivery(), OutputDelivery::Owned) {
        TEMP_SCORE_BYTES
    } else {
        TEMP_SCORE_BYTES + ASSESSMENT_SCORE_BYTES
    };

    match op {
        OperationKind::PrepareRegion { region } => {
            let (pw, ph) = bound_size.unwrap_or_else(|| query.reference().size());
            let _ = check_dims(region.width, region.height, query)?;
            if region.x.checked_add(region.width).is_none_or(|e| e > pw)
                || region.y.checked_add(region.height).is_none_or(|e| e > ph)
            {
                return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
            }
            Ok(ResourcePlan::modeled(op))
        }
        OperationKind::PrepareReference => {
            let r = query.reference();
            let px = check_dims(r.width(), r.height(), query)?;
            let (w, h) = (r.width() as usize, r.height() as usize);
            let ret = crate::rdo::plan::ref_retained_bytes(w, h, config.single_resolution);
            let inner = crate::rdo::plan::ref_prepare_peak_bytes(w, h, config.single_resolution);
            let (ucopy, ulive) = unpack_bytes(r, u64::from(r.width()), u64::from(r.height()));
            let prep = ucopy.max(ulive.saturating_add(inner)).max(ret);
            Ok(ResourcePlan::modeled(op)
                .with_context_init(ctx)
                .with_prepare_peak(MemoryFootprint::host_only(MemoryAmount::Exact(prep)))
                .with_retained(MemoryFootprint::host_only(MemoryAmount::Exact(ret)))
                .with_max_scaling_threads(max_scaling)
                .with_wall_ms(wall_ms(px, prep_ns)))
        }
        OperationKind::WarmEvaluate | OperationKind::WarmRegionEvaluate { .. } => {
            let c = query.effective_candidate();
            let px = check_dims(c.width(), c.height(), query)?;
            if bound_size.is_some_and(|bs| bs != c.size()) {
                return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
            }
            let (w, h) = (c.width() as usize, c.height() as usize);
            let has_half = parent_has_half.unwrap_or_else(|| {
                crate::rdo::plan::has_half_scale(w, h, config.single_resolution)
            });
            // PreparedMargarine / MargarineRegion inherit default `with_evaluation`, which
            // builds Assessment + optional map internally even on Lending delivery.
            let is_owned = matches!(query.delivery(), OutputDelivery::Owned);
            let include_map_in_scratch = want_map && !is_owned;
            let map_result = if include_map_in_scratch {
                owned_output_bytes(px, true, OutputDelivery::Owned) - ASSESSMENT_SCORE_BYTES
            } else {
                0
            };
            let (ucopy, ulive) = unpack_bytes(c, u64::from(c.width()), u64::from(c.height()));
            let (est_core, bnd_core) = crate::rdo::plan::compare_peak_bytes(
                w,
                h,
                has_half,
                include_map_in_scratch,
                est_par,
                bnd_par,
            );
            // `assessment(result)` allocates after `compare_rows` drops its streams,
            // so its tiny score-vector overhead only dominates on the smallest inputs.
            let est_inner = est_core.max(score_bytes.saturating_add(map_result));
            let bnd_inner = bnd_core.max(score_bytes.saturating_add(map_result));
            let est = ucopy.max(ulive.saturating_add(est_inner));
            let parallel_runtime = parallel_allocator_residency(px, est_par);
            let bnd_slack = if bnd_par { 2048 } else { 0 };
            let bnd = ucopy
                .max(ulive.saturating_add(bnd_inner))
                .saturating_add(bnd_slack)
                .saturating_add(parallel_runtime);
            let eval_amt = if est == bnd {
                MemoryAmount::Exact(est)
            } else {
                MemoryAmount::bounded(est, bnd)
            };
            let out_bytes = owned_output_bytes(px, want_map, query.delivery());
            Ok(ResourcePlan::modeled(op)
                .with_eval_scratch(MemoryFootprint::host_only(eval_amt))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_concurrency(lanes)
                .with_max_scaling_threads(max_scaling)
                .with_wall_ms(wall_ms(px, eval_ns)))
        }
        OperationKind::Evaluate => {
            let (r, c) = (query.reference(), query.effective_candidate());
            let px = check_dims(r.width(), r.height(), query)?;
            if r.size() != c.size() {
                return fail(MetricError::new(ErrorKind::DimensionMismatch).with_metric(FAMILY));
            }
            let (w, h) = (r.width() as usize, r.height() as usize);
            let has_half = crate::rdo::plan::has_half_scale(w, h, config.single_resolution);
            let ret = crate::rdo::plan::ref_retained_bytes(w, h, config.single_resolution);
            let prep_inner =
                crate::rdo::plan::ref_prepare_peak_bytes(w, h, config.single_resolution);
            let (r_ucopy, r_ulive) = unpack_bytes(r, u64::from(r.width()), u64::from(r.height()));
            let prep = r_ucopy.max(r_ulive.saturating_add(prep_inner)).max(ret);

            let is_owned = matches!(query.delivery(), OutputDelivery::Owned);
            let include_map_in_scratch = want_map && !is_owned;
            let map_result = if include_map_in_scratch {
                owned_output_bytes(px, true, OutputDelivery::Owned) - ASSESSMENT_SCORE_BYTES
            } else {
                0
            };
            let (c_ucopy, c_ulive) = unpack_bytes(c, u64::from(c.width()), u64::from(c.height()));
            let (eval_est_core, eval_bnd_core) = crate::rdo::plan::compare_peak_bytes(
                w,
                h,
                has_half,
                include_map_in_scratch,
                est_par,
                bnd_par,
            );
            let eval_est_inner = eval_est_core.max(score_bytes.saturating_add(map_result));
            let eval_bnd_inner = eval_bnd_core.max(score_bytes.saturating_add(map_result));
            let eval_est = c_ucopy.max(c_ulive.saturating_add(eval_est_inner));
            let bnd_slack = if bnd_par { 2048 } else { 0 };
            let eval_bnd = c_ucopy
                .max(c_ulive.saturating_add(eval_bnd_inner))
                .saturating_add(bnd_slack)
                .saturating_add(parallel_allocator_residency(px, est_par));

            let cold_est = prep.max(ret.saturating_add(eval_est));
            let cold_bnd = prep.max(ret.saturating_add(eval_bnd));
            let cold_amt = if cold_est == cold_bnd {
                MemoryAmount::Exact(cold_est)
            } else {
                MemoryAmount::bounded(cold_est, cold_bnd)
            };
            let out_bytes = owned_output_bytes(px, want_map, query.delivery());
            Ok(ResourcePlan::modeled(op)
                .with_context_init(ctx)
                .with_eval_scratch(MemoryFootprint::host_only(cold_amt))
                .with_output(MemoryFootprint::host_only(MemoryAmount::Exact(out_bytes)))
                .with_concurrency(lanes)
                .with_max_scaling_threads(max_scaling)
                .with_wall_ms(wall_ms(px, prep_ns + eval_ns)))
        }
        _ => unreachable!(),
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
    fn preferred_input_format(&self) -> InputFormatPreference {
        InputFormatPreference::LinearRgbF32Planar
    }
    fn plan_resources(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        plan_margarine(self.config, OperationKind::Evaluate, query, None, None)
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
        plan_margarine(
            self.config,
            OperationKind::PrepareReference,
            query,
            None,
            None,
        )
    }
    fn warm_reference(&self, a: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Prepared> {
        crate::bounded_diff::with_serial_cap(force_serial(o), || {
            with_input(a, o, |input| {
                let reference = MargarineRef::new_with_pulse(input, self.config, o.pulse())
                    .map_err(pulse_error)?;
                o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
                Ok(PreparedMargarine {
                    reference,
                    config: self.config,
                    scratch: MargarineScratch::default(),
                })
            })
        })
    }
}
impl WarmReference for PreparedMargarine {
    type Output = helpers::Assessment;
    fn score_specs(&self) -> &[ScoreSpec] {
        &SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAP_SPECS
    }
    fn is_deterministic(&self) -> bool {
        true
    }
    fn release_scratch(&mut self) {
        self.scratch.release();
    }
    fn plan_eval(&self, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (w, h) = self.reference.size();
        plan_margarine(
            self.config,
            OperationKind::WarmEvaluate,
            query,
            Some((w as u32, h as u32)),
            Some(self.reference.has_half()),
        )
    }
    fn evaluate(&mut self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        eval_margarine_rect(&self.reference, None, b, o, &mut self.scratch)
    }
    fn evaluate_shared(&self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        let mut scratch = MargarineScratch::default();
        eval_margarine_rect(&self.reference, None, b, o, &mut scratch)
    }
}
fn eval_margarine_rect(
    reference: &MargarineRef,
    region: Option<Rect>,
    b: &FrameView<'_>,
    o: EvalOpts<'_>,
    scratch: &mut MargarineScratch,
) -> MetricResult<helpers::Assessment> {
    crate::bounded_diff::with_serial_cap(force_serial(o), || {
        with_input(b, o, |input| {
            let r = region.unwrap_or_else(|| {
                let (w, h) = reference.size();
                Rect {
                    x: 0,
                    y: 0,
                    width: w,
                    height: h,
                }
            });
            let req_maps = maps(o);
            let skip_scores = o.skip_scores() && req_maps == NativeMaps::Diffmap;
            let result = reference
                .compare_with_pulse_mode(r, input, scratch, req_maps, skip_scores, o.pulse())
                .map_err(pulse_error)?;
            o.checkpoint().map_err(|e| helpers::context(e, FAMILY))?;
            assessment(result, skip_scores)
        })
    })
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
    fn region_alignment_pixels(&self) -> Option<u32> {
        // When `has_half()` is true, `validate_region` requires even `(x, y)`
        // origins while permitting arbitrary interior dimensions `>= 8` (e.g.
        // `PixelRect::new(2, 4, 17, 19)`). Declaring `Some(2)` would cause
        // checked `prepare_region` to reject odd interior widths/heights, so
        // leave alignment unspecified and let `validate_region` enforce exact
        // origin parity with `ErrorKind::InvalidInput`.
        None
    }
    fn region_memory(&self, _w: u32, _h: u32) -> Option<ReferenceMemory> {
        Some(ReferenceMemory::new(
            core::mem::size_of::<MargarineRegion<'_>>() as u64,
            None,
        ))
    }
    fn plan_region(&self, p: PixelRect, query: &ResourceQuery<'_>) -> MetricResult<ResourcePlan> {
        let (pw, ph) = self.reference.size();
        let plan = plan_margarine(
            self.config,
            OperationKind::PrepareRegion { region: p },
            query,
            Some((pw as u32, ph as u32)),
            Some(self.reference.has_half()),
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
    fn score_specs(&self) -> &[ScoreSpec] {
        &SPECS
    }
    fn map_specs(&self) -> &[ScoreSpec] {
        &MAP_SPECS
    }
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
        plan_margarine(
            self.config,
            OperationKind::WarmRegionEvaluate { region },
            query,
            Some((self.rect.width as u32, self.rect.height as u32)),
            Some(self.parent.has_half()),
        )
    }
    fn evaluate(&mut self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        eval_margarine_rect(self.parent, Some(self.rect), b, o, &mut self.scratch)
    }
    fn evaluate_shared(&self, b: &FrameView<'_>, o: EvalOpts<'_>) -> MetricResult<Self::Output> {
        let mut scratch = MargarineScratch::default();
        eval_margarine_rect(self.parent, Some(self.rect), b, o, &mut scratch)
    }
}

#[cfg(test)]
#[path = "zenpsy_tests.rs"]
mod tests;
