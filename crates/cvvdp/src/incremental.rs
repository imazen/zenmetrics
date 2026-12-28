//! Region-incremental still-image ColorVideoVDP (v0.5.7) scoring for encoder RDO loops.
//!
//! Matches [`crate::Cvvdp::score_from_linear_planes`] to `< 1e-3 JOD` using the
//! exact Burt-Adelson 5-tap Gaussian pyramid, Weber contrast bands, 32×32
//! castleCSF LUT, 13-tap σ = 3 phase-uncertainty Gaussian blur, cross-channel
//! masking (`crate::math::mask_fold_pool_into`), and 8×8-tiled spatial L2 +
//! band L4 + channel L4 Minkowski pooling.
//!
//! Because background luminance `L_bkg` and CSF sensitivity depend only on the
//! reference image, [`IncrementalRef`] precomputes per-band CSF-weighted
//! reference contrasts and folded sensitivity multipliers once per frame;
//! candidate evaluations never run `log10` or `exp` CSF lookups.

use alloc::vec;
use alloc::vec::Vec;
use core::ops::Range;

use crate::kernels::csf::{
    CSF_BASEBAND_RHO, CsfChannel, SENSITIVITY_CORRECTION_DB, precompute_logs_row,
};
use crate::kernels::masking::{
    CH_GAIN, D_MAX, MASK_C, MASK_P, MASK_Q, PU_BLUR_KERNEL_1D, PU_PADSIZE, XCM_3X3,
};
use crate::kernels::pool::{BASEBAND_W, BETA_BAND, BETA_CH, IMAGE_INT, JOD_A, JOD_EXP, PER_CH_W};
use crate::kernels::pyramid::{GAUSS5, band_frequencies};
use crate::params::{DisplayGeometry, DisplayModel};
use crate::{Error, Result};

/// Phase-uncertainty Gaussian blur radius (`13 = 2 * 6 + 1` taps).
pub const HALO_RADIUS_PX: usize = 6;

const PU_RADIUS: usize = HALO_RADIUS_PX;
const PU_TAPS: usize = 2 * PU_RADIUS + 1;
const TILE: usize = 8;
const ROW_SLOTS: usize = 48;
const POOL_ROWS: usize = 32;
const SAFE_EPS: f32 = 1e-5;
const SAFE_EPS_F64: f64 = 1e-5;
const CSF_L_BKG_AXIS_MIN: f32 = -2.301_03;
const CSF_L_BKG_INV_STEP: f32 = 4.919_830_6;
const CSF_L_BKG_MAX_IDX: f32 = 30.999_999;
const LOG_SENSITIVITY_CORRECTION: f32 = SENSITIVITY_CORRECTION_DB / 20.0;

/// Half-open pixel rectangle `[x0, x1) × [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    /// Inclusive left x coordinate.
    pub x0: usize,
    /// Inclusive top y coordinate.
    pub y0: usize,
    /// Exclusive right x coordinate.
    pub x1: usize,
    /// Exclusive bottom y coordinate.
    pub y1: usize,
}

impl Rect {
    /// Construct a half-open pixel rectangle `[x0, x1) × [y0, y1)`.
    #[inline]
    #[must_use]
    pub const fn new(x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        Self { x0, y0, x1, y1 }
    }

    /// Full image rectangle `[0, w) × [0, h)`.
    #[inline]
    #[must_use]
    pub const fn full(w: usize, h: usize) -> Self {
        Self::new(0, 0, w, h)
    }

    /// Rectangle width (`0` if empty).
    #[inline]
    #[must_use]
    pub const fn width(self) -> usize {
        self.x1.saturating_sub(self.x0)
    }

    /// Rectangle height (`0` if empty).
    #[inline]
    #[must_use]
    pub const fn height(self) -> usize {
        self.y1.saturating_sub(self.y0)
    }

    /// True when the rectangle covers zero pixels.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    #[inline]
    #[must_use]
    fn clamp(self, w: usize, h: usize) -> Self {
        Self::new(
            self.x0.min(w),
            self.y0.min(h),
            self.x1.min(w),
            self.y1.min(h),
        )
    }

    #[inline]
    #[must_use]
    fn expand(self, r: usize, w: usize, h: usize) -> Self {
        Self::new(
            self.x0.saturating_sub(r),
            self.y0.saturating_sub(r),
            self.x1.saturating_add(r).min(w),
            self.y1.saturating_add(r).min(h),
        )
    }

    #[inline]
    #[must_use]
    fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        Self::new(
            self.x0.min(other.x0),
            self.y0.min(other.y0),
            self.x1.max(other.x1),
            self.y1.max(other.y1),
        )
    }

    #[inline]
    #[must_use]
    fn align_tiles(self, w: usize, h: usize) -> Self {
        Self::new(
            (self.x0 / TILE) * TILE,
            (self.y0 / TILE) * TILE,
            self.x1.div_ceil(TILE).saturating_mul(TILE).min(w),
            self.y1.div_ceil(TILE).saturating_mul(TILE).min(h),
        )
    }

    #[inline]
    #[must_use]
    fn tile_indices(self) -> Self {
        Self::new(
            self.x0 / TILE,
            self.y0 / TILE,
            self.x1.div_ceil(TILE),
            self.y1.div_ceil(TILE),
        )
    }
}

/// Borrowed planar linear-RGB `[0, 1]` image or patch.
#[derive(Clone, Copy, Debug)]
pub struct LinearPlanes<'a> {
    /// Planar `[R, G, B]` slices.
    pub planes: [&'a [f32]; 3],
    /// Visible width in pixels.
    pub width: usize,
    /// Visible height in pixels.
    pub height: usize,
    /// Row stride in samples (`>= width`).
    pub stride: usize,
}

impl<'a> LinearPlanes<'a> {
    /// Validate and build a planar linear-RGB view.
    pub fn new(planes: [&'a [f32]; 3], width: usize, height: usize, stride: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidImageSize {
                width: width as u32,
                height: height as u32,
            });
        }
        if stride < width {
            return Err(Error::PlaneShapeMismatch {
                expected: width,
                got: stride,
            });
        }
        let needed = (height - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(width))
            .ok_or(Error::InvalidImageSize {
                width: width as u32,
                height: height as u32,
            })?;
        for plane in planes {
            if plane.len() < needed {
                return Err(Error::PlaneShapeMismatch {
                    expected: needed,
                    got: plane.len(),
                });
            }
        }
        Ok(Self {
            planes,
            width,
            height,
            stride,
        })
    }

    #[inline]
    fn row(&self, c: usize, y: usize) -> &'a [f32] {
        let start = y * self.stride;
        &self.planes[c][start..start + self.width]
    }
}

/// Internal planar linear-RGB view supporting both uniform-stride [`LinearPlanes`]
/// and independently-strided `zenpixels::TypedGridView<f32>` planes zero-copy.
#[derive(Clone, Copy, Debug)]
pub(crate) enum StridedPlanes<'a> {
    Uniform(LinearPlanes<'a>),
    #[cfg(feature = "zenpsy")]
    Grids([zenpixels::TypedGridView<'a, f32>; 3]),
}

impl<'a> StridedPlanes<'a> {
    #[inline]
    pub(crate) fn width(&self) -> usize {
        match self {
            Self::Uniform(p) => p.width,
            #[cfg(feature = "zenpsy")]
            Self::Grids(g) => g[0].width() as usize,
        }
    }

    #[inline]
    pub(crate) fn height(&self) -> usize {
        match self {
            Self::Uniform(p) => p.height,
            #[cfg(feature = "zenpsy")]
            Self::Grids(g) => g[0].height() as usize,
        }
    }

    #[inline]
    pub(crate) fn row(&self, c: usize, y: usize) -> &'a [f32] {
        match self {
            Self::Uniform(p) => p.row(c, y),
            #[cfg(feature = "zenpsy")]
            Self::Grids(g) => g[c].row(y as u32),
        }
    }
}

/// Combined ColorVideoVDP score: higher-is-better `jod` (`10.0` = identical) and
/// lower-is-better pre-JOD `distortion` (`0.0` = identical).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CvvdpScore {
    /// Quality in Just-Objectionable-Differences (`10.0` = identical).
    pub jod: f64,
    /// Pre-JOD pooled distortion `Q = Q_tc * IMAGE_INT` (`0.0` = identical).
    pub distortion: f64,
}

// =============================================================================
// Footprint helpers & border reflections
// =============================================================================

#[inline]
fn reduce_footprint(fine: Rect, nw: usize, nh: usize) -> Rect {
    if fine.is_empty() {
        return Rect::new(0, 0, 0, 0);
    }
    Rect::new(
        fine.x0.saturating_sub(2) / 2,
        fine.y0.saturating_sub(2) / 2,
        fine.x1.div_ceil(2) + 1,
        fine.y1.div_ceil(2) + 1,
    )
    .clamp(nw, nh)
}

#[inline]
fn expand_footprint(coarse: Rect, w: usize, h: usize) -> Rect {
    if coarse.is_empty() {
        return Rect::new(0, 0, 0, 0);
    }
    Rect::new(
        (2 * coarse.x0).saturating_sub(2),
        (2 * coarse.y0).saturating_sub(2),
        2 * coarse.x1 + 2,
        2 * coarse.y1 + 2,
    )
    .clamp(w, h)
}

/// Inclusive reflection (`-1 -> 0`, `-2 -> 1`, `n -> n-1`, `n+1 -> n-2`) for 5-tap reduce.
#[inline(always)]
fn reflect_inc(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let ni = n as isize;
    let mut j = i;
    while j < 0 || j >= ni {
        if j < 0 {
            j = -j - 1;
        }
        if j >= ni {
            j = 2 * ni - 1 - j;
        }
    }
    j as usize
}

/// Exclusive reflection (`-1 -> 1`, `n -> n-2`) matching torchvision for 13-tap PU blur.
#[inline(always)]
fn reflect_exc(i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let ni = n as isize;
    let mut j = i;
    while j < 0 || j >= ni {
        if j < 0 {
            j = -j;
        }
        if j >= ni {
            j = 2 * ni - 2 - j;
        }
    }
    j as usize
}

// =============================================================================
// Safe cross-arch SIMD kernels (archmage + magetypes, #![forbid(unsafe_code)])
// =============================================================================

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn linear_row_to_dkl_inner(
    token: Token,
    r: &[f32],
    g: &[f32],
    b: &[f32],
    s: f32,
    bias: f32,
    m: &[[f32; 3]; 3],
    oa: &mut [f32],
    org: &mut [f32],
    ovy: &mut [f32],
) {
    let n = oa.len();
    let vs = f32x8::splat_t(token, s);
    let vb = f32x8::splat_t(token, bias);
    let m00 = f32x8::splat_t(token, m[0][0]);
    let m01 = f32x8::splat_t(token, m[0][1]);
    let m02 = f32x8::splat_t(token, m[0][2]);
    let m10 = f32x8::splat_t(token, m[1][0]);
    let m11 = f32x8::splat_t(token, m[1][1]);
    let m12 = f32x8::splat_t(token, m[1][2]);
    let m20 = f32x8::splat_t(token, m[2][0]);
    let m21 = f32x8::splat_t(token, m[2][1]);
    let m22 = f32x8::splat_t(token, m[2][2]);

    let full = n & !7;
    let mut i = 0;
    while i < full {
        let lr = vs * f32x8::from_slice_t(token, &r[i..i + 8]) + vb;
        let lg = vs * f32x8::from_slice_t(token, &g[i..i + 8]) + vb;
        let lb = vs * f32x8::from_slice_t(token, &b[i..i + 8]) + vb;
        oa[i..i + 8].copy_from_slice(&(m00 * lr + m01 * lg + m02 * lb).to_array());
        org[i..i + 8].copy_from_slice(&(m10 * lr + m11 * lg + m12 * lb).to_array());
        ovy[i..i + 8].copy_from_slice(&(m20 * lr + m21 * lg + m22 * lb).to_array());
        i += 8;
    }
    while i < n {
        let lr = s * r[i] + bias;
        let lg = s * g[i] + bias;
        let lb = s * b[i] + bias;
        oa[i] = m[0][0] * lr + m[0][1] * lg + m[0][2] * lb;
        org[i] = m[1][0] * lr + m[1][1] * lg + m[1][2] * lb;
        ovy[i] = m[2][0] * lr + m[2][1] * lg + m[2][2] * lb;
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn linear_row_to_dkl(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    s: f32,
    bias: f32,
    m: &[[f32; 3]; 3],
    oa: &mut [f32],
    org: &mut [f32],
    ovy: &mut [f32],
) {
    archmage::attuned!(
        linear_row_to_dkl_inner(r, g, b, s, bias, m, oa, org, ovy),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn blur13_h_padded_inner(token: Token, padded: &[f32], out: &mut [f32]) {
    let n = out.len();
    debug_assert!(padded.len() >= n + 2 * PU_RADIUS);
    let k6 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[0]);
    let k5 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[1]);
    let k4 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[2]);
    let k3 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[3]);
    let k2 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[4]);
    let k1 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[5]);
    let k0 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[6]);

    let full = n & !7;
    let mut i = 0;
    while i < full {
        let mut acc = k0 * f32x8::from_slice_t(token, &padded[i + 6..i + 14]);
        acc += k1
            * (f32x8::from_slice_t(token, &padded[i + 5..i + 13])
                + f32x8::from_slice_t(token, &padded[i + 7..i + 15]));
        acc += k2
            * (f32x8::from_slice_t(token, &padded[i + 4..i + 12])
                + f32x8::from_slice_t(token, &padded[i + 8..i + 16]));
        acc += k3
            * (f32x8::from_slice_t(token, &padded[i + 3..i + 11])
                + f32x8::from_slice_t(token, &padded[i + 9..i + 17]));
        acc += k4
            * (f32x8::from_slice_t(token, &padded[i + 2..i + 10])
                + f32x8::from_slice_t(token, &padded[i + 10..i + 18]));
        acc += k5
            * (f32x8::from_slice_t(token, &padded[i + 1..i + 9])
                + f32x8::from_slice_t(token, &padded[i + 11..i + 19]));
        acc += k6
            * (f32x8::from_slice_t(token, &padded[i..i + 8])
                + f32x8::from_slice_t(token, &padded[i + 12..i + 20]));
        out[i..i + 8].copy_from_slice(&acc.to_array());
        i += 8;
    }
    let k = PU_BLUR_KERNEL_1D;
    while i < n {
        let mut acc = k[6] * padded[i + 6];
        acc += k[5] * (padded[i + 5] + padded[i + 7]);
        acc += k[4] * (padded[i + 4] + padded[i + 8]);
        acc += k[3] * (padded[i + 3] + padded[i + 9]);
        acc += k[2] * (padded[i + 2] + padded[i + 10]);
        acc += k[1] * (padded[i + 1] + padded[i + 11]);
        acc += k[0] * (padded[i] + padded[i + 12]);
        out[i] = acc;
        i += 1;
    }
}

#[inline]
fn blur13_h_padded(padded: &[f32], out: &mut [f32]) {
    archmage::attuned!(
        blur13_h_padded_inner(padded, out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn blur13_v_scaled_inner(token: Token, rows: [&[f32]; PU_TAPS], scale: f32, out: &mut [f32]) {
    let n = out.len();
    let k6 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[0]);
    let k5 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[1]);
    let k4 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[2]);
    let k3 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[3]);
    let k2 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[4]);
    let k1 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[5]);
    let k0 = f32x8::splat_t(token, PU_BLUR_KERNEL_1D[6]);
    let vscale = f32x8::splat_t(token, scale);

    let full = n & !7;
    let mut i = 0;
    while i < full {
        let mut acc = k0 * f32x8::from_slice_t(token, &rows[6][i..i + 8]);
        acc += k1
            * (f32x8::from_slice_t(token, &rows[5][i..i + 8])
                + f32x8::from_slice_t(token, &rows[7][i..i + 8]));
        acc += k2
            * (f32x8::from_slice_t(token, &rows[4][i..i + 8])
                + f32x8::from_slice_t(token, &rows[8][i..i + 8]));
        acc += k3
            * (f32x8::from_slice_t(token, &rows[3][i..i + 8])
                + f32x8::from_slice_t(token, &rows[9][i..i + 8]));
        acc += k4
            * (f32x8::from_slice_t(token, &rows[2][i..i + 8])
                + f32x8::from_slice_t(token, &rows[10][i..i + 8]));
        acc += k5
            * (f32x8::from_slice_t(token, &rows[1][i..i + 8])
                + f32x8::from_slice_t(token, &rows[11][i..i + 8]));
        acc += k6
            * (f32x8::from_slice_t(token, &rows[0][i..i + 8])
                + f32x8::from_slice_t(token, &rows[12][i..i + 8]));
        out[i..i + 8].copy_from_slice(&(acc * vscale).to_array());
        i += 8;
    }
    let k = PU_BLUR_KERNEL_1D;
    while i < n {
        let mut acc = k[6] * rows[6][i];
        acc += k[5] * (rows[5][i] + rows[7][i]);
        acc += k[4] * (rows[4][i] + rows[8][i]);
        acc += k[3] * (rows[3][i] + rows[9][i]);
        acc += k[2] * (rows[2][i] + rows[10][i]);
        acc += k[1] * (rows[1][i] + rows[11][i]);
        acc += k[0] * (rows[0][i] + rows[12][i]);
        out[i] = acc * scale;
        i += 1;
    }
}

#[inline]
fn blur13_v_scaled(rows: [&[f32]; PU_TAPS], scale: f32, out: &mut [f32]) {
    archmage::attuned!(
        blur13_v_scaled_inner(rows, scale, out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn reduce5_v_row_inner(token: Token, rows: [&[f32]; 5], out: &mut [f32]) {
    let n = out.len();
    let k0 = f32x8::splat_t(token, GAUSS5[0]);
    let k1 = f32x8::splat_t(token, GAUSS5[1]);
    let k2 = f32x8::splat_t(token, GAUSS5[2]);
    let full = n & !7;
    let mut i = 0;
    while i < full {
        let a0 = f32x8::from_slice_t(token, &rows[0][i..i + 8])
            + f32x8::from_slice_t(token, &rows[4][i..i + 8]);
        let a1 = f32x8::from_slice_t(token, &rows[1][i..i + 8])
            + f32x8::from_slice_t(token, &rows[3][i..i + 8]);
        let a2 = f32x8::from_slice_t(token, &rows[2][i..i + 8]);
        let acc = k0 * a0 + k1 * a1 + k2 * a2;
        out[i..i + 8].copy_from_slice(&acc.to_array());
        i += 8;
    }
    while i < n {
        out[i] = GAUSS5[0] * (rows[0][i] + rows[4][i])
            + GAUSS5[1] * (rows[1][i] + rows[3][i])
            + GAUSS5[2] * rows[2][i];
        i += 1;
    }
}

#[inline]
fn reduce5_v_row(rows: [&[f32]; 5], out: &mut [f32]) {
    archmage::attuned!(
        reduce5_v_row_inner(rows, out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

/// Reduce `src` (`sw × sh`) into `dst` (`dw × dh`) over coarse rect `dst_rect`.
fn reduce_rect(
    src: &[f32],
    sw: usize,
    sh: usize,
    dst: &mut [f32],
    dw: usize,
    dst_rect: Rect,
    v_row: &mut Vec<f32>,
) {
    if dst_rect.is_empty() {
        return;
    }
    if v_row.len() < sw {
        v_row.resize(sw, 0.0);
    }
    let k = GAUSS5;
    let x_start_need = (2 * dst_rect.x0).saturating_sub(2);
    let x_end_need = (2 * dst_rect.x1 + 2).min(sw);
    let span = x_end_need.saturating_sub(x_start_need);

    for dy in dst_rect.y0..dst_rect.y1 {
        let cy = 2 * dy as isize;
        let ry0 = reflect_inc(cy - 2, sh) * sw;
        let ry1 = reflect_inc(cy - 1, sh) * sw;
        let ry2 = reflect_inc(cy, sh) * sw;
        let ry3 = reflect_inc(cy + 1, sh) * sw;
        let ry4 = reflect_inc(cy + 2, sh) * sw;

        // Compute vertical 5-tap over needed fine columns (or whole row when near borders).
        let use_full = dst_rect.x0 == 0 || dst_rect.x1 == dw;
        if use_full {
            let rows = [
                &src[ry0..ry0 + sw],
                &src[ry1..ry1 + sw],
                &src[ry2..ry2 + sw],
                &src[ry3..ry3 + sw],
                &src[ry4..ry4 + sw],
            ];
            reduce5_v_row(rows, &mut v_row[..sw]);
        } else if span > 0 {
            let rows = [
                &src[ry0 + x_start_need..ry0 + x_end_need],
                &src[ry1 + x_start_need..ry1 + x_end_need],
                &src[ry2 + x_start_need..ry2 + x_end_need],
                &src[ry3 + x_start_need..ry3 + x_end_need],
                &src[ry4 + x_start_need..ry4 + x_end_need],
            ];
            reduce5_v_row(rows, &mut v_row[x_start_need..x_end_need]);
        }

        let dst_row = &mut dst[dy * dw..];
        let v = &v_row[..sw];
        for dx in dst_rect.x0..dst_rect.x1 {
            let cx = 2 * dx as isize;
            if cx >= 2 && (cx as usize) + 2 < sw {
                let c = cx as usize;
                dst_row[dx] =
                    k[0] * (v[c - 2] + v[c + 2]) + k[1] * (v[c - 1] + v[c + 1]) + k[2] * v[c];
            } else {
                let s0 = v[reflect_inc(cx - 2, sw)];
                let s1 = v[reflect_inc(cx - 1, sw)];
                let s2 = v[reflect_inc(cx, sw)];
                let s3 = v[reflect_inc(cx + 1, sw)];
                let s4 = v[reflect_inc(cx + 2, sw)];
                dst_row[dx] = k[0] * (s0 + s4) + k[1] * (s1 + s3) + k[2] * s2;
            }
        }
    }
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn expand_v_even_inner(token: Token, prev: &[f32], cur: &[f32], next: &[f32], out: &mut [f32]) {
    let n = out.len();
    let full = n & !7;
    let c01 = f32x8::splat_t(token, 0.1);
    let c08 = f32x8::splat_t(token, 0.8);
    let mut i = 0;
    while i < full {
        let vp = f32x8::from_slice_t(token, &prev[i..i + 8]);
        let vc = f32x8::from_slice_t(token, &cur[i..i + 8]);
        let vn = f32x8::from_slice_t(token, &next[i..i + 8]);
        let res = c01 * (vp + vn) + c08 * vc;
        out[i..i + 8].copy_from_slice(&res.to_array());
        i += 8;
    }
    while i < n {
        out[i] = 0.1 * (prev[i] + next[i]) + 0.8 * cur[i];
        i += 1;
    }
}

#[inline]
fn expand_v_even(prev: &[f32], cur: &[f32], next: &[f32], out: &mut [f32]) {
    archmage::attuned!(
        expand_v_even_inner(prev, cur, next, out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn expand_v_odd_inner(token: Token, cur: &[f32], next: &[f32], out: &mut [f32]) {
    let n = out.len();
    let full = n & !7;
    let half = f32x8::splat_t(token, 0.5);
    let mut i = 0;
    while i < full {
        let vc = f32x8::from_slice_t(token, &cur[i..i + 8]);
        let vn = f32x8::from_slice_t(token, &next[i..i + 8]);
        let res = half * (vc + vn);
        out[i..i + 8].copy_from_slice(&res.to_array());
        i += 8;
    }
    while i < n {
        out[i] = 0.5 * (cur[i] + next[i]);
        i += 1;
    }
}

#[inline]
fn expand_v_odd(cur: &[f32], next: &[f32], out: &mut [f32]) {
    archmage::attuned!(
        expand_v_odd_inner(cur, next, out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn expand_h_pairs_inner(token: Token, v: &[f32], base_j: usize, pairs: usize, out: &mut [f32]) {
    let c01 = f32x8::splat_t(token, 0.1);
    let c08 = f32x8::splat_t(token, 0.8);
    let half = f32x8::splat_t(token, 0.5);
    let full = pairs & !7;
    let mut k = 0;
    while k < full {
        let j = base_j + k;
        let vp = f32x8::from_slice_t(token, &v[j - 1..j + 7]);
        let vc = f32x8::from_slice_t(token, &v[j..j + 8]);
        let vn = f32x8::from_slice_t(token, &v[j + 1..j + 9]);
        let ev = (c01 * (vp + vn) + c08 * vc).to_array();
        let od = (half * (vc + vn)).to_array();
        let o = &mut out[2 * k..2 * k + 16];
        o[0] = ev[0];
        o[1] = od[0];
        o[2] = ev[1];
        o[3] = od[1];
        o[4] = ev[2];
        o[5] = od[2];
        o[6] = ev[3];
        o[7] = od[3];
        o[8] = ev[4];
        o[9] = od[4];
        o[10] = ev[5];
        o[11] = od[5];
        o[12] = ev[6];
        o[13] = od[6];
        o[14] = ev[7];
        o[15] = od[7];
        k += 8;
    }
    while k < pairs {
        let j = base_j + k;
        let vc = v[j];
        let vn = v[j + 1];
        out[2 * k] = 0.1 * (v[j - 1] + vn) + 0.8 * vc;
        out[2 * k + 1] = 0.5 * (vc + vn);
        k += 1;
    }
}

#[inline]
fn expand_h_pairs(v: &[f32], base_j: usize, pairs: usize, out: &mut [f32]) {
    archmage::attuned!(
        expand_h_pairs_inner(v, base_j, pairs, out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn compute_tp_and_mask_inner(
    token: Token,
    fine: &[f32],
    exp_c: &[f32],
    exp_l: &[f32],
    sens: &[f32],
    rp: &[f32],
    mask_out: &mut [f32],
) {
    let n = mask_out.len();
    let full = n & !7;
    let min_l = f32x8::splat_t(token, 0.01);
    let lo = f32x8::splat_t(token, -1000.0);
    let hi = f32x8::splat_t(token, 1000.0);
    let mut i = 0;
    while i < full {
        let lb = f32x8::from_slice_t(token, &exp_l[i..i + 8]).max(min_l);
        let diff = f32x8::from_slice_t(token, &fine[i..i + 8])
            - f32x8::from_slice_t(token, &exp_c[i..i + 8]);
        let tp = (diff / lb).clamp(lo, hi) * f32x8::from_slice_t(token, &sens[i..i + 8]);
        let m = tp
            .abs()
            .min(f32x8::from_slice_t(token, &rp[i..i + 8]).abs());
        mask_out[i..i + 8].copy_from_slice(&m.to_array());
        i += 8;
    }
    while i < n {
        let lb = exp_l[i].max(0.01);
        let tp = ((fine[i] - exp_c[i]) / lb).clamp(-1000.0, 1000.0) * sens[i];
        mask_out[i] = tp.abs().min(rp[i].abs());
        i += 1;
    }
}

#[inline]
fn compute_tp_and_mask(
    fine: &[f32],
    exp_c: &[f32],
    exp_l: &[f32],
    sens: &[f32],
    rp: &[f32],
    mask_out: &mut [f32],
) {
    archmage::attuned!(
        compute_tp_and_mask_inner(fine, exp_c, exp_l, sens, rp, mask_out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn compute_tp_and_mask_save_inner(
    token: Token,
    fine: &[f32],
    exp_c: &[f32],
    exp_l: &[f32],
    sens: &[f32],
    rp: &[f32],
    mask_out: &mut [f32],
    tp_save: &mut [f32],
    save_offset: usize,
) {
    let n = mask_out.len();
    let full = n & !7;
    let min_l = f32x8::splat_t(token, 0.01);
    let lo = f32x8::splat_t(token, -1000.0);
    let hi = f32x8::splat_t(token, 1000.0);
    let save_end = save_offset + tp_save.len();
    let mut i = 0;
    while i < full {
        let lb = f32x8::from_slice_t(token, &exp_l[i..i + 8]).max(min_l);
        let diff = f32x8::from_slice_t(token, &fine[i..i + 8])
            - f32x8::from_slice_t(token, &exp_c[i..i + 8]);
        let tp = (diff / lb).clamp(lo, hi) * f32x8::from_slice_t(token, &sens[i..i + 8]);
        let m = tp
            .abs()
            .min(f32x8::from_slice_t(token, &rp[i..i + 8]).abs());
        mask_out[i..i + 8].copy_from_slice(&m.to_array());
        if i >= save_offset && i + 8 <= save_end {
            tp_save[i - save_offset..i - save_offset + 8].copy_from_slice(&tp.to_array());
        } else if i + 8 > save_offset && i < save_end {
            let arr = tp.to_array();
            let a = i.max(save_offset);
            let b = (i + 8).min(save_end);
            tp_save[a - save_offset..b - save_offset].copy_from_slice(&arr[a - i..b - i]);
        }
        i += 8;
    }
    while i < n {
        let lb = exp_l[i].max(0.01);
        let tp = ((fine[i] - exp_c[i]) / lb).clamp(-1000.0, 1000.0) * sens[i];
        mask_out[i] = tp.abs().min(rp[i].abs());
        if i >= save_offset && i < save_end {
            tp_save[i - save_offset] = tp;
        }
        i += 1;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_tp_and_mask_save(
    fine: &[f32],
    exp_c: &[f32],
    exp_l: &[f32],
    sens: &[f32],
    rp: &[f32],
    mask_out: &mut [f32],
    tp_save: &mut [f32],
    save_offset: usize,
) {
    archmage::attuned!(
        compute_tp_and_mask_save_inner(
            fine,
            exp_c,
            exp_l,
            sens,
            rp,
            mask_out,
            tp_save,
            save_offset
        ),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
fn compute_tp_row_inner(
    token: Token,
    fine: &[f32],
    exp_c: &[f32],
    exp_l: &[f32],
    sens: &[f32],
    tp_out: &mut [f32],
) {
    let n = tp_out.len();
    let full = n & !7;
    let min_l = f32x8::splat_t(token, 0.01);
    let lo = f32x8::splat_t(token, -1000.0);
    let hi = f32x8::splat_t(token, 1000.0);
    let mut i = 0;
    while i < full {
        let lb = f32x8::from_slice_t(token, &exp_l[i..i + 8]).max(min_l);
        let diff = f32x8::from_slice_t(token, &fine[i..i + 8])
            - f32x8::from_slice_t(token, &exp_c[i..i + 8]);
        let tp = (diff / lb).clamp(lo, hi) * f32x8::from_slice_t(token, &sens[i..i + 8]);
        tp_out[i..i + 8].copy_from_slice(&tp.to_array());
        i += 8;
    }
    while i < n {
        let lb = exp_l[i].max(0.01);
        tp_out[i] = ((fine[i] - exp_c[i]) / lb).clamp(-1000.0, 1000.0) * sens[i];
        i += 1;
    }
}

#[inline]
fn compute_tp_row(fine: &[f32], exp_c: &[f32], exp_l: &[f32], sens: &[f32], tp_out: &mut [f32]) {
    archmage::attuned!(
        compute_tp_row_inner(fine, exp_c, exp_l, sens, tp_out),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_l2_tiles_row(
    d0: &[f32],
    d1: &[f32],
    d2: &[f32],
    dirty_x0: usize,
    dirty_x1: usize,
    tile_x0: usize,
    tile_x1: usize,
    tiles: &mut [[f64; 3]],
) {
    let mut lx = 0usize;
    for tx in tile_x0..tile_x1 {
        let tile_end = ((tx + 1) * TILE).min(dirty_x1) - dirty_x0;
        let tile = &mut tiles[tx];
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        for x in lx..tile_end {
            s0 += l2_term_f64(d0[x]);
            s1 += l2_term_f64(d1[x]);
            s2 += l2_term_f64(d2[x]);
        }
        tile[0] += s0;
        tile[1] += s1;
        tile[2] += s2;
        lx = tile_end;
    }
}

/// Expand one fine row `fy` (`cols = x0..x1`) from coarse level (`cw × ch`) into `out[..cols.len()]`.
fn expand_row_segment(
    coarse: &[f32],
    cw: usize,
    ch: usize,
    fy: usize,
    cols: Range<usize>,
    v_tmp: &mut Vec<f32>,
    out: &mut [f32],
) {
    let cx0 = (cols.start / 2).saturating_sub(1);
    let cx1 = (cols.end.div_ceil(2) + 1).min(cw);
    let clen = cx1 - cx0;
    if v_tmp.len() < clen {
        v_tmp.resize(clen, 0.0);
    }

    // Vertical sparse 5-tap expand for row `fy` across coarse columns `cx0..cx1`.
    if fy & 1 == 0 {
        let cy = fy / 2;
        let y_prev = cy.saturating_sub(1) * cw + cx0;
        let y_cur = cy.min(ch - 1) * cw + cx0;
        let y_next = (cy + 1).min(ch - 1) * cw + cx0;
        expand_v_even(
            &coarse[y_prev..y_prev + clen],
            &coarse[y_cur..y_cur + clen],
            &coarse[y_next..y_next + clen],
            &mut v_tmp[..clen],
        );
    } else {
        let cy = fy / 2;
        let y_cur = cy.min(ch - 1) * cw + cx0;
        let y_next = (cy + 1).min(ch - 1) * cw + cx0;
        expand_v_odd(
            &coarse[y_cur..y_cur + clen],
            &coarse[y_next..y_next + clen],
            &mut v_tmp[..clen],
        );
    }

    // Horizontal sparse 5-tap expand for fine columns `cols`: fast SIMD interior pairs + edge scalar.
    let v = &v_tmp[..clen];
    let x0 = cols.start;
    let x1 = cols.end;
    let int_cx_start = x0.div_ceil(2).max(cx0 + 1);
    let int_cx_end = (x1 / 2).min(cx1.saturating_sub(1));
    let int_fx_start = (int_cx_start * 2).min(x1);
    let int_fx_end = (int_cx_end * 2).max(int_fx_start).min(x1);

    let eval_edge = |fx: usize| -> f32 {
        let cx = fx / 2;
        let c = cx.min(cw - 1) - cx0;
        let n = (cx + 1).min(cw - 1) - cx0;
        if fx & 1 == 0 {
            let p = cx.saturating_sub(1) - cx0;
            0.1 * (v[p] + v[n]) + 0.8 * v[c]
        } else {
            0.5 * (v[c] + v[n])
        }
    };

    for fx in x0..int_fx_start {
        out[fx - x0] = eval_edge(fx);
    }
    if int_fx_end > int_fx_start {
        let pairs = (int_fx_end - int_fx_start) / 2;
        expand_h_pairs(
            v,
            int_cx_start - cx0,
            pairs,
            &mut out[int_fx_start - x0..int_fx_end - x0],
        );
    }
    for fx in int_fx_end..x1 {
        out[fx - x0] = eval_edge(fx);
    }
}

/// Exact `safe_pow_lp(d, 2.0) = (|d| + eps)^2 - eps^2 = d * (d + 2*eps)` for `d >= 0`.
#[inline(always)]
fn l2_term_f64(d: f32) -> f64 {
    let v = f64::from(d.abs());
    v * (v + 2.0 * SAFE_EPS_F64)
}

#[inline]
fn safe_pow_f64(x: f64, p: f64) -> f64 {
    (x.abs() + SAFE_EPS_F64).powf(p) - SAFE_EPS_F64.powf(p)
}

/// Pool per-band spatial L2 sums `[f64; 3]` into [`CvvdpScore`].
fn pool_band_l2_sums(band_sums: &[[f64; 3]], band_pixels: &[usize]) -> CvvdpScore {
    let n_levels = band_sums.len();
    debug_assert_eq!(n_levels, band_pixels.len());
    let mut q_sc = [0.0f64; 3];
    let p_band = f64::from(BETA_BAND);
    let p_ch = f64::from(BETA_CH);

    for c in 0..3 {
        let mut sum_band = 0.0f64;
        for k in 0..n_levels {
            let mean = (band_sums[k][c] / band_pixels[k] as f64).max(0.0);
            let q_spatial = safe_pow_f64(mean, 0.5);
            let sb_w = if k + 1 == n_levels {
                f64::from(BASEBAND_W[c])
            } else {
                1.0
            };
            let wv = q_spatial * f64::from(PER_CH_W[c]) * sb_w;
            sum_band += safe_pow_f64(wv, p_band);
        }
        q_sc[c] = safe_pow_f64(sum_band, 1.0 / p_band);
    }

    let mut sum_ch = 0.0f64;
    for &q in &q_sc {
        sum_ch += safe_pow_f64(q, p_ch);
    }
    let q_tc = safe_pow_f64(sum_ch, 1.0 / p_ch);
    let distortion = q_tc * f64::from(IMAGE_INT);
    let q_t = 0.1f64;
    let jod_a = f64::from(JOD_A);
    let jod_exp = f64::from(JOD_EXP);
    let jod = if distortion <= q_t {
        10.0 - (jod_a * q_t.powf(jod_exp - 1.0)) * distortion
    } else {
        10.0 - jod_a * distortion.powf(jod_exp)
    };
    CvvdpScore { jod, distortion }
}

// =============================================================================
// Prepared reference (shared, immutable)
// =============================================================================

struct RefBand {
    w: usize,
    h: usize,
    /// Pre-folded sensitivity: `sensitivity_corrected * band_mul * CH_GAIN` (or without `CH_GAIN` for baseband).
    sens: [Vec<f32>; 3],
    /// Pre-weighted reference contrast `ref_contrast * sens` (`r_p` for non-baseband, `ref_c * sens` for baseband).
    r_p: [Vec<f32>; 3],
}

/// Precomputed multi-scale ColorVideoVDP reference (pyramid contrasts and
/// CSF sensitivities) reusable across [`FrameWorkspace`] and [`IncrementalState`].
pub struct IncrementalRef {
    width: usize,
    height: usize,
    display: DisplayModel,
    dkl_matrix: [[f32; 3]; 3],
    dkl_scale: f32,
    dkl_bias: f32,
    bands: Vec<RefBand>,
}

/// Linear-RGB/cd/m² → DKL affine transform passed alongside decoded planes.
#[cfg(feature = "zenpsy")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct DklInput {
    pub(crate) matrix: [[f32; 3]; 3],
    pub(crate) scale: f32,
    pub(crate) bias: f32,
}

impl IncrementalRef {
    /// Precompute a ColorVideoVDP reference from planar linear-RGB `[0, 1]`.
    pub fn new(
        display: DisplayModel,
        geometry: DisplayGeometry,
        reference: LinearPlanes<'_>,
    ) -> Result<Self> {
        Self::new_strided(display, geometry, StridedPlanes::Uniform(reference))
    }

    pub(crate) fn new_strided(
        display: DisplayModel,
        geometry: DisplayGeometry,
        reference: StridedPlanes<'_>,
    ) -> Result<Self> {
        Self::new_strided_impl(
            display,
            geometry,
            reference,
            display.primaries.linear_rgb_to_dkl(),
            display.y_peak - display.y_black,
            display.y_black + display.y_refl,
        )
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn new_strided_with_dkl(
        display: DisplayModel,
        geometry: DisplayGeometry,
        reference: StridedPlanes<'_>,
        dkl: DklInput,
    ) -> Result<Self> {
        Self::new_strided_impl(
            display, geometry, reference, dkl.matrix, dkl.scale, dkl.bias,
        )
    }

    fn new_strided_impl(
        display: DisplayModel,
        geometry: DisplayGeometry,
        reference: StridedPlanes<'_>,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) -> Result<Self> {
        let width = reference.width();
        let height = reference.height();
        let ppd = geometry.pixels_per_degree();
        let freqs = if width.min(height) >= 4 {
            band_frequencies(ppd, width, height)
        } else {
            vec![CSF_BASEBAND_RHO]
        };
        let n_levels = freqs.len();

        // Build reference DKL Gaussian pyramid.
        let mut gauss: Vec<([Vec<f32>; 3], usize, usize)> = Vec::with_capacity(n_levels);
        let n0 = width * height;
        let mut g0 = [vec![0.0f32; n0], vec![0.0f32; n0], vec![0.0f32; n0]];
        for y in 0..height {
            let off = y * width;
            let (a, rest) = g0.split_at_mut(1);
            let (rg, vy) = rest.split_at_mut(1);
            linear_row_to_dkl(
                reference.row(0, y),
                reference.row(1, y),
                reference.row(2, y),
                dkl_scale,
                dkl_bias,
                &dkl_matrix,
                &mut a[0][off..off + width],
                &mut rg[0][off..off + width],
                &mut vy[0][off..off + width],
            );
        }
        gauss.push((g0, width, height));

        let mut v_row = vec![0.0f32; width];
        for k in 1..n_levels {
            let (prev_planes, pw, ph) = &gauss[k - 1];
            let (pw, ph) = (*pw, *ph);
            let dw = pw.div_ceil(2);
            let dh = ph.div_ceil(2);
            let mut next = [
                vec![0.0f32; dw * dh],
                vec![0.0f32; dw * dh],
                vec![0.0f32; dw * dh],
            ];
            for c in 0..3 {
                reduce_rect(
                    &prev_planes[c],
                    pw,
                    ph,
                    &mut next[c],
                    dw,
                    Rect::full(dw, dh),
                    &mut v_row,
                );
            }
            gauss.push((next, dw, dh));
        }

        // Precompute Weber contrast, CSF sensitivities, and CSF-weighted r_p per band.
        let mut bands = Vec::with_capacity(n_levels);
        let mut v_tmp = vec![0.0f32; width];
        let mut exp_l = vec![0.0f32; width];
        let mut exp_c = vec![0.0f32; width];
        let mut log_l_row = vec![0.0f32; width];

        for k in 0..n_levels {
            let is_first = k == 0;
            let is_baseband = k + 1 == n_levels;
            let band_mul: f32 = if is_first || is_baseband { 1.0 } else { 2.0 };
            let rho = if is_baseband {
                CSF_BASEBAND_RHO
            } else {
                freqs[k]
            };
            let rows_csf = [
                precompute_logs_row(rho, CsfChannel::A),
                precompute_logs_row(rho, CsfChannel::Rg),
                precompute_logs_row(rho, CsfChannel::Vy),
            ];

            let (ref_planes, bw, bh) = &gauss[k];
            let (bw, bh) = (*bw, *bh);
            let npix = bw * bh;
            let mut sens = [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]];
            let mut r_p = [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]];

            if is_baseband {
                let sum_l: f32 = ref_planes[0].iter().map(|v| v.max(0.01)).sum();
                let l_mean = sum_l / npix as f32;
                let log_l = libm_log10f(l_mean);
                let mut s_const = [0.0f32; 3];
                for c in 0..3 {
                    let mut tmp = [0.0f32; 1];
                    crate::math::gather_lerp_exp_into(
                        &[log_l],
                        &rows_csf[c],
                        CSF_L_BKG_AXIS_MIN,
                        CSF_L_BKG_INV_STEP,
                        CSF_L_BKG_MAX_IDX,
                        LOG_SENSITIVITY_CORRECTION,
                        core::f32::consts::LN_10,
                        &mut tmp,
                    );
                    s_const[c] = tmp[0];
                }
                for c in 0..3 {
                    let sc = s_const[c];
                    sens[c].fill(sc);
                    for i in 0..npix {
                        r_p[c][i] = (ref_planes[c][i] / l_mean) * sc;
                    }
                }
            } else {
                let (coarse_planes, cw, ch) = &gauss[k + 1];
                let (cw, ch) = (*cw, *ch);
                for y in 0..bh {
                    let off = y * bw;
                    expand_row_segment(
                        &coarse_planes[0],
                        cw,
                        ch,
                        y,
                        0..bw,
                        &mut v_tmp,
                        &mut exp_l[..bw],
                    );
                    for x in 0..bw {
                        log_l_row[x] = libm_log10f(exp_l[x].max(0.01));
                    }
                    for c in 0..3 {
                        crate::math::gather_lerp_exp_into(
                            &log_l_row[..bw],
                            &rows_csf[c],
                            CSF_L_BKG_AXIS_MIN,
                            CSF_L_BKG_INV_STEP,
                            CSF_L_BKG_MAX_IDX,
                            LOG_SENSITIVITY_CORRECTION,
                            core::f32::consts::LN_10,
                            &mut sens[c][off..off + bw],
                        );
                        let mul = band_mul * CH_GAIN[c];
                        let s_slice = &mut sens[c][off..off + bw];
                        for sv in s_slice.iter_mut() {
                            *sv = (*sv * band_mul) * CH_GAIN[c];
                        }
                        let _ = mul;

                        let exp_slice = if c == 0 {
                            &exp_l[..bw]
                        } else {
                            expand_row_segment(
                                &coarse_planes[c],
                                cw,
                                ch,
                                y,
                                0..bw,
                                &mut v_tmp,
                                &mut exp_c[..bw],
                            );
                            &exp_c[..bw]
                        };
                        for x in 0..bw {
                            let l_bkg = exp_l[x].max(0.01);
                            let contrast = ((ref_planes[c][off + x] - exp_slice[x]) / l_bkg)
                                .clamp(-1000.0, 1000.0);
                            r_p[c][off + x] = contrast * sens[c][off + x];
                        }
                    }
                }
            }

            bands.push(RefBand {
                w: bw,
                h: bh,
                sens,
                r_p,
            });
        }

        Ok(Self {
            width,
            height,
            display,
            dkl_matrix,
            dkl_scale,
            dkl_bias,
            bands,
        })
    }

    /// Convenience constructor loading a named [`crate::display::DisplayPreset`].
    pub fn from_preset(
        preset: crate::display::DisplayPreset,
        reference: LinearPlanes<'_>,
    ) -> Result<Self> {
        Self::new(preset.model(), preset.geometry(), reference)
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn from_preset_strided_with_dkl(
        preset: crate::display::DisplayPreset,
        reference: StridedPlanes<'_>,
        dkl: DklInput,
    ) -> Result<Self> {
        Self::new_strided_with_dkl(preset.model(), preset.geometry(), reference, dkl)
    }

    /// Image width in pixels.
    #[inline]
    #[must_use]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Image height in pixels.
    #[inline]
    #[must_use]
    pub fn height(&self) -> usize {
        self.height
    }

    /// Display model used by this reference.
    #[inline]
    #[must_use]
    pub fn display(&self) -> DisplayModel {
        self.display
    }

    /// Number of pyramid bands.
    #[inline]
    #[must_use]
    pub fn band_count(&self) -> usize {
        self.bands.len()
    }

    /// Approximate heap bytes retained by this reference.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.bands
            .iter()
            .map(|b| {
                let s: usize = b.sens.iter().map(|v| v.capacity() * 4).sum();
                let r: usize = b.r_p.iter().map(|v| v.capacity() * 4).sum();
                s + r
            })
            .sum()
    }
}

#[inline]
fn libm_log10f(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.log10()
    }
    #[cfg(not(feature = "std"))]
    {
        let mut out = [0.0f32; 1];
        crate::math::vlog_into(&[x], &mut out);
        out[0] * core::f32::consts::LOG10_E
    }
}

#[inline]
fn powf_const(base: f32, exp: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        base.powf(exp)
    }
    #[cfg(not(feature = "std"))]
    {
        let mut out = [0.0f32; 1];
        crate::math::vpow_into(&[base], &mut out, exp);
        out[0]
    }
}

// =============================================================================
// Reusable full-frame workspace (for calibration probes)
// =============================================================================

/// Reusable full-frame ColorVideoVDP evaluator paired with [`IncrementalRef`].
#[derive(Default)]
pub struct FrameWorkspace {
    gauss: Vec<[Vec<f32>; 3]>,
    v_row: Vec<f32>,
    v_tmp: Vec<f32>,
    exp_l: Vec<f32>,
    exp_c: Vec<f32>,
    t_p: [Vec<f32>; 3],
    m_h: [Vec<f32>; 3],
    m_mm: [Vec<f32>; 3],
    d_out: [Vec<f32>; 3],
    pad: Vec<f32>,
    band_sums: Vec<[f64; 3]>,
    band_pixels: Vec<usize>,
}

impl FrameWorkspace {
    /// Create an empty reusable workspace.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Score a full-frame `candidate` against `reference`.
    pub fn compare(
        &mut self,
        reference: &IncrementalRef,
        candidate: LinearPlanes<'_>,
    ) -> Result<CvvdpScore> {
        self.compare_strided(reference, StridedPlanes::Uniform(candidate))
    }

    pub(crate) fn compare_strided(
        &mut self,
        reference: &IncrementalRef,
        candidate: StridedPlanes<'_>,
    ) -> Result<CvvdpScore> {
        self.compare_strided_impl(
            reference,
            candidate,
            reference.dkl_matrix,
            reference.dkl_scale,
            reference.dkl_bias,
        )
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn compare_strided_with_dkl(
        &mut self,
        reference: &IncrementalRef,
        candidate: StridedPlanes<'_>,
        dkl: DklInput,
    ) -> Result<CvvdpScore> {
        self.compare_strided_impl(reference, candidate, dkl.matrix, dkl.scale, dkl.bias)
    }

    fn compare_strided_impl(
        &mut self,
        reference: &IncrementalRef,
        candidate: StridedPlanes<'_>,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) -> Result<CvvdpScore> {
        if candidate.width() != reference.width || candidate.height() != reference.height {
            return Err(Error::DimensionMismatch {
                expected: reference.width * reference.height * 3,
                got: candidate.width() * candidate.height() * 3,
            });
        }
        let n_levels = reference.bands.len();
        if self.gauss.len() < n_levels {
            self.gauss.resize_with(n_levels, Default::default);
        }
        let (w0, h0) = (reference.width, reference.height);
        let n0 = w0 * h0;
        for c in 0..3 {
            if self.gauss[0][c].len() < n0 {
                self.gauss[0][c].resize(n0, 0.0);
            }
        }
        for y in 0..h0 {
            let off = y * w0;
            let (a, rest) = self.gauss[0].split_at_mut(1);
            let (rg, vy) = rest.split_at_mut(1);
            linear_row_to_dkl(
                candidate.row(0, y),
                candidate.row(1, y),
                candidate.row(2, y),
                dkl_scale,
                dkl_bias,
                &dkl_matrix,
                &mut a[0][off..off + w0],
                &mut rg[0][off..off + w0],
                &mut vy[0][off..off + w0],
            );
        }

        for k in 1..n_levels {
            let (pw, ph) = (reference.bands[k - 1].w, reference.bands[k - 1].h);
            let (dw, dh) = (reference.bands[k].w, reference.bands[k].h);
            let (prev_slice, cur_slice) = self.gauss.split_at_mut(k);
            let prev = &prev_slice[k - 1];
            let cur = &mut cur_slice[0];
            for c in 0..3 {
                if cur[c].len() < dw * dh {
                    cur[c].resize(dw * dh, 0.0);
                }
                reduce_rect(
                    &prev[c][..pw * ph],
                    pw,
                    ph,
                    &mut cur[c][..dw * dh],
                    dw,
                    Rect::full(dw, dh),
                    &mut self.v_row,
                );
            }
        }

        let mask_c_lin = powf_const(10.0, MASK_C);
        let d_max_lin = powf_const(10.0, D_MAX);
        let eps_p = powf_const(SAFE_EPS, MASK_P);
        let eps_qs = [
            powf_const(SAFE_EPS, MASK_Q[0]),
            powf_const(SAFE_EPS, MASK_Q[1]),
            powf_const(SAFE_EPS, MASK_Q[2]),
        ];

        self.band_sums.clear();
        self.band_pixels.clear();

        for k in 0..n_levels {
            let rb = &reference.bands[k];
            let (bw, bh) = (rb.w, rb.h);
            let npix = bw * bh;
            self.band_pixels.push(npix);
            let is_baseband = k + 1 == n_levels;

            if is_baseband {
                let g = &self.gauss[k];
                let sum_l: f32 = g[0][..npix].iter().map(|v| v.max(0.01)).sum();
                let l_mean = sum_l / npix as f32;
                let mut sums = [0.0f64; 3];
                for c in 0..3 {
                    let sc = rb.sens[c][0];
                    let rp = &rb.r_p[c];
                    let gc = &g[c];
                    let mut acc = 0.0f64;
                    for i in 0..npix {
                        let tp = (gc[i] / l_mean) * sc;
                        let d = (tp - rp[i]).abs();
                        acc += l2_term_f64(d);
                    }
                    sums[c] = acc;
                }
                self.band_sums.push(sums);
                continue;
            }

            if self.exp_l.len() < bw {
                self.exp_l.resize(bw, 0.0);
            }
            if self.exp_c.len() < bw {
                self.exp_c.resize(bw, 0.0);
            }
            for c in 0..3 {
                if self.t_p[c].len() < npix {
                    self.t_p[c].resize(npix, 0.0);
                }
                if self.m_h[c].len() < npix {
                    self.m_h[c].resize(npix, 0.0);
                }
                if self.m_mm[c].len() < bw {
                    self.m_mm[c].resize(bw, 0.0);
                }
                if self.d_out[c].len() < bw {
                    self.d_out[c].resize(bw, 0.0);
                }
            }
            let blur_active = bw > PU_PADSIZE && bh > PU_PADSIZE;
            if self.pad.len() < bw + 2 * PU_RADIUS {
                self.pad.resize(bw + 2 * PU_RADIUS, 0.0);
            }

            let (cw, ch) = (reference.bands[k + 1].w, reference.bands[k + 1].h);
            for y in 0..bh {
                let off = y * bw;
                expand_row_segment(
                    &self.gauss[k + 1][0][..cw * ch],
                    cw,
                    ch,
                    y,
                    0..bw,
                    &mut self.v_tmp,
                    &mut self.exp_l[..bw],
                );
                for c in 0..3 {
                    let exp_slice = if c == 0 {
                        &self.exp_l[..bw]
                    } else {
                        expand_row_segment(
                            &self.gauss[k + 1][c][..cw * ch],
                            cw,
                            ch,
                            y,
                            0..bw,
                            &mut self.v_tmp,
                            &mut self.exp_c[..bw],
                        );
                        &self.exp_c[..bw]
                    };
                    let fine = &self.gauss[k][c][off..off + bw];
                    let sens = &rb.sens[c][off..off + bw];
                    let tp = &mut self.t_p[c][off..off + bw];
                    let rp = &rb.r_p[c][off..off + bw];
                    if blur_active {
                        let p = &mut self.pad[..bw + 2 * PU_RADIUS];
                        for x in 0..bw {
                            let l_bkg = self.exp_l[x].max(0.01);
                            let val =
                                ((fine[x] - exp_slice[x]) / l_bkg).clamp(-1000.0, 1000.0) * sens[x];
                            tp[x] = val;
                            p[PU_RADIUS + x] = val.abs().min(rp[x].abs());
                        }
                        for r in 0..PU_RADIUS {
                            let lx = reflect_exc(-(PU_RADIUS as isize) + r as isize, bw);
                            let rx = reflect_exc(bw as isize + r as isize, bw);
                            p[r] = p[PU_RADIUS + lx];
                            p[PU_RADIUS + bw + r] = p[PU_RADIUS + rx];
                        }
                        blur13_h_padded(p, &mut self.m_h[c][off..off + bw]);
                    } else {
                        let mh = &mut self.m_h[c][off..off + bw];
                        for x in 0..bw {
                            let l_bkg = self.exp_l[x].max(0.01);
                            let val =
                                ((fine[x] - exp_slice[x]) / l_bkg).clamp(-1000.0, 1000.0) * sens[x];
                            tp[x] = val;
                            mh[x] = val.abs().min(rp[x].abs()) * mask_c_lin;
                        }
                    }
                }
            }

            let mut sums = [0.0f64; 3];
            for y in 0..bh {
                let off = y * bw;
                if blur_active {
                    for c in 0..3 {
                        let rows: [&[f32]; PU_TAPS] = core::array::from_fn(|t| {
                            let sy = reflect_exc(y as isize + t as isize - PU_RADIUS as isize, bh);
                            &self.m_h[c][sy * bw..(sy + 1) * bw]
                        });
                        blur13_v_scaled(rows, mask_c_lin, &mut self.m_mm[c][..bw]);
                    }
                } else {
                    for c in 0..3 {
                        self.m_mm[c][..bw].copy_from_slice(&self.m_h[c][off..off + bw]);
                    }
                }
                let [da, drg, dvy] = &mut self.d_out;
                crate::math::mask_fold_pool_into(
                    [&mut da[..bw], &mut drg[..bw], &mut dvy[..bw]],
                    [
                        &self.t_p[0][off..off + bw],
                        &self.t_p[1][off..off + bw],
                        &self.t_p[2][off..off + bw],
                    ],
                    [
                        &rb.r_p[0][off..off + bw],
                        &rb.r_p[1][off..off + bw],
                        &rb.r_p[2][off..off + bw],
                    ],
                    [
                        &self.m_mm[0][..bw],
                        &self.m_mm[1][..bw],
                        &self.m_mm[2][..bw],
                    ],
                    SAFE_EPS,
                    MASK_P,
                    eps_p,
                    MASK_Q,
                    eps_qs,
                    &XCM_3X3,
                    d_max_lin,
                );
                for c in 0..3 {
                    let ds = &self.d_out[c][..bw];
                    let mut acc = 0.0f64;
                    for &v in ds {
                        acc += l2_term_f64(v);
                    }
                    sums[c] += acc;
                }
            }
            self.band_sums.push(sums);
        }

        Ok(pool_band_l2_sums(&self.band_sums, &self.band_pixels))
    }
}

// =============================================================================
// Row ring cache for horizontally-blurred PU masks
// =============================================================================

struct MaskRowCache {
    width: usize,
    data: Vec<f32>,
    row: [usize; ROW_SLOTS],
    valid: [(usize, usize); ROW_SLOTS],
}

impl MaskRowCache {
    fn new(width: usize, active: bool) -> Self {
        Self {
            width,
            data: if active {
                vec![0.0f32; ROW_SLOTS * width]
            } else {
                Vec::new()
            },
            row: [usize::MAX; ROW_SLOTS],
            valid: [(0, 0); ROW_SLOTS],
        }
    }

    #[inline]
    fn invalidate(&mut self, rows: Range<usize>) {
        if self.data.is_empty() {
            return;
        }
        for y in rows {
            let slot = y % ROW_SLOTS;
            if self.row[slot] == y {
                self.row[slot] = usize::MAX;
            }
        }
    }

    #[inline]
    fn covers(&self, y: usize, cols: Range<usize>) -> bool {
        let slot = y % ROW_SLOTS;
        let (a, b) = self.valid[slot];
        self.row[slot] == y && a <= cols.start && cols.end <= b
    }

    #[inline]
    fn row(&self, y: usize) -> &[f32] {
        let slot = y % ROW_SLOTS;
        debug_assert_eq!(self.row[slot], y);
        &self.data[slot * self.width..(slot + 1) * self.width]
    }

    #[inline]
    fn write_span(&mut self, y: usize, cols: Range<usize>, values: &[f32]) {
        let slot = y % ROW_SLOTS;
        if self.row[slot] != y {
            self.row[slot] = y;
            self.valid[slot] = (cols.start, cols.end);
        } else {
            let (a, b) = self.valid[slot];
            if a < b && cols.start <= b && a <= cols.end {
                self.valid[slot] = (a.min(cols.start), b.max(cols.end));
            } else {
                self.valid[slot] = (cols.start, cols.end);
            }
        }
        let base = slot * self.width;
        self.data[base + cols.start..base + cols.end].copy_from_slice(values);
    }
}

// =============================================================================
// Region-incremental state + exact checkpoint/rollback
// =============================================================================

struct LevelState {
    w: usize,
    h: usize,
    gauss: [Vec<f32>; 3],
    tiles_x: usize,
    /// Per-`8×8` tile L2 sums `[f64; 3]`; empty for baseband.
    tiles: Vec<[f64; 3]>,
    /// Deterministic row sums of tiles; empty for baseband.
    row_sums: Vec<[f64; 3]>,
    /// Total band L2 sum `[f64; 3]`.
    band_sum: [f64; 3],
    /// Horizontally-blurred PU mask row caches per channel.
    masks: [MaskRowCache; 3],
}

impl LevelState {
    fn recompute_row_sum(&mut self, ty: usize) {
        let mut s = [0.0f64; 3];
        for t in &self.tiles[ty * self.tiles_x..(ty + 1) * self.tiles_x] {
            s[0] += t[0];
            s[1] += t[1];
            s[2] += t[2];
        }
        self.row_sums[ty] = s;
    }

    fn recompute_band_sum(&mut self) {
        let mut s = [0.0f64; 3];
        for r in &self.row_sums {
            s[0] += r[0];
            s[1] += r[1];
            s[2] += r[2];
        }
        self.band_sum = s;
    }
}

#[derive(Default)]
struct IncScratch {
    v_row: Vec<f32>,
    v_tmp: Vec<f32>,
    exp_l: Vec<f32>,
    exp_c: Vec<f32>,
    t_p_row: [Vec<f32>; 3],
    strip_tp: [Vec<f32>; 3],
    m_mm: [Vec<f32>; 3],
    d_out: [Vec<f32>; 3],
    h_out: Vec<f32>,
    pad: Vec<f32>,
}

struct BandUndo {
    gauss_rect: Rect,
    mask_inval: Range<usize>,
    tile_rect: Rect,
    band_sum: [f64; 3],
}

/// Saved overwritten state for exact [`IncrementalState::rollback`].
#[derive(Default)]
pub struct Checkpoint {
    active: bool,
    bands: Vec<BandUndo>,
    gauss_data: Vec<f32>,
    tile_data: Vec<[f64; 3]>,
    score: Option<CvvdpScore>,
}

#[cfg(feature = "zenpsy")]
impl Checkpoint {
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.active = false;
        self.bands.clear();
        self.gauss_data.clear();
        self.tile_data.clear();
        self.score = None;
    }

    pub(crate) fn release(&mut self) {
        *self = Self::default();
    }
}

/// Live region-incremental ColorVideoVDP state supporting exact local updates
/// and bit-exact [`Self::rollback`].
pub struct IncrementalState {
    levels: Vec<LevelState>,
    score: CvvdpScore,
    scratch: IncScratch,
}

impl IncrementalState {
    /// Build an initial incremental state for `initial` against `reference`.
    pub fn new(reference: &IncrementalRef, initial: LinearPlanes<'_>) -> Result<Self> {
        Self::new_strided(reference, StridedPlanes::Uniform(initial))
    }

    pub(crate) fn new_strided(
        reference: &IncrementalRef,
        initial: StridedPlanes<'_>,
    ) -> Result<Self> {
        Self::new_strided_impl(
            reference,
            initial,
            reference.dkl_matrix,
            reference.dkl_scale,
            reference.dkl_bias,
        )
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn new_strided_with_dkl(
        reference: &IncrementalRef,
        initial: StridedPlanes<'_>,
        dkl: DklInput,
    ) -> Result<Self> {
        Self::new_strided_impl(reference, initial, dkl.matrix, dkl.scale, dkl.bias)
    }

    fn new_strided_impl(
        reference: &IncrementalRef,
        initial: StridedPlanes<'_>,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) -> Result<Self> {
        if initial.width() != reference.width || initial.height() != reference.height {
            return Err(Error::DimensionMismatch {
                expected: reference.width * reference.height * 3,
                got: initial.width() * initial.height() * 3,
            });
        }
        let n_levels = reference.bands.len();
        let mut levels = Vec::with_capacity(n_levels);
        for (k, rb) in reference.bands.iter().enumerate() {
            let is_baseband = k + 1 == n_levels;
            let blur_active = !is_baseband && rb.w > PU_PADSIZE && rb.h > PU_PADSIZE;
            let tiles_x = rb.w.div_ceil(TILE);
            let tiles_y = rb.h.div_ceil(TILE);
            let npix = rb.w * rb.h;
            levels.push(LevelState {
                w: rb.w,
                h: rb.h,
                gauss: [vec![0.0f32; npix], vec![0.0f32; npix], vec![0.0f32; npix]],
                tiles_x,
                tiles: if is_baseband {
                    Vec::new()
                } else {
                    vec![[0.0f64; 3]; tiles_x * tiles_y]
                },
                row_sums: if is_baseband {
                    Vec::new()
                } else {
                    vec![[0.0f64; 3]; tiles_y]
                },
                band_sum: [0.0f64; 3],
                masks: core::array::from_fn(|_| MaskRowCache::new(rb.w, blur_active)),
            });
        }

        let mut state = Self {
            levels,
            score: CvvdpScore {
                jod: 10.0,
                distortion: 0.0,
            },
            scratch: IncScratch::default(),
        };

        let full = Rect::full(reference.width, reference.height);
        state.write_scale0_full_impl(initial, full, dkl_matrix, dkl_scale, dkl_bias);
        state.propagate(reference, full, None);
        Ok(state)
    }

    /// Current ColorVideoVDP score (`jod` and pre-JOD `distortion`).
    #[inline]
    #[must_use]
    pub fn score(&self) -> CvvdpScore {
        self.score
    }

    /// Approximate heap bytes retained by this state (excluding reference).
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.levels
            .iter()
            .map(|l| {
                let g: usize = l.gauss.iter().map(|v| v.capacity() * 4).sum();
                let t = l.tiles.capacity() * core::mem::size_of::<[f64; 3]>();
                let r = l.row_sums.capacity() * core::mem::size_of::<[f64; 3]>();
                let m: usize = l.masks.iter().map(|c| c.data.capacity() * 4).sum();
                g + t + r + m
            })
            .sum()
    }

    /// Update `rect` from a full-frame `candidate` in place (no checkpoint).
    pub fn update(
        &mut self,
        reference: &IncrementalRef,
        candidate: LinearPlanes<'_>,
        rect: Rect,
    ) -> Result<CvvdpScore> {
        if candidate.width != reference.width || candidate.height != reference.height {
            return Err(Error::DimensionMismatch {
                expected: reference.width * reference.height * 3,
                got: candidate.width * candidate.height * 3,
            });
        }
        let rect = rect.clamp(reference.width, reference.height);
        if rect.is_empty() {
            return Ok(self.score);
        }
        self.write_scale0_full(reference, StridedPlanes::Uniform(candidate), rect);
        self.propagate(reference, rect, None);
        Ok(self.score)
    }

    /// Update `rect` from a full-frame `candidate`, saving overwritten state into `checkpoint`.
    pub fn update_checkpointed(
        &mut self,
        reference: &IncrementalRef,
        candidate: LinearPlanes<'_>,
        rect: Rect,
        checkpoint: &mut Checkpoint,
    ) -> Result<CvvdpScore> {
        if candidate.width != reference.width || candidate.height != reference.height {
            return Err(Error::DimensionMismatch {
                expected: reference.width * reference.height * 3,
                got: candidate.width * candidate.height * 3,
            });
        }
        let rect = rect.clamp(reference.width, reference.height);
        checkpoint.active = true;
        checkpoint.bands.clear();
        checkpoint.gauss_data.clear();
        checkpoint.tile_data.clear();
        checkpoint.score = Some(self.score);
        if rect.is_empty() {
            return Ok(self.score);
        }
        self.save_gauss_rect(0, rect, &mut checkpoint.gauss_data);
        self.write_scale0_full(reference, StridedPlanes::Uniform(candidate), rect);
        self.propagate(reference, rect, Some(checkpoint));
        Ok(self.score)
    }

    /// Update `rect` directly from a tightly-bounded `patch` (`patch.width == rect.width()`,
    /// `patch.height == rect.height()`), saving overwritten state into `checkpoint`.
    pub fn update_patch_checkpointed(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: LinearPlanes<'_>,
        checkpoint: &mut Checkpoint,
    ) -> Result<CvvdpScore> {
        self.update_patch_checkpointed_strided(
            reference,
            rect,
            StridedPlanes::Uniform(patch),
            checkpoint,
        )
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn update_patch_checkpointed_strided_with_dkl(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: StridedPlanes<'_>,
        checkpoint: &mut Checkpoint,
        dkl: DklInput,
    ) -> Result<CvvdpScore> {
        self.update_patch_checkpointed_strided_impl(
            reference, rect, patch, checkpoint, dkl.matrix, dkl.scale, dkl.bias,
        )
    }

    pub(crate) fn update_patch_checkpointed_strided(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: StridedPlanes<'_>,
        checkpoint: &mut Checkpoint,
    ) -> Result<CvvdpScore> {
        self.update_patch_checkpointed_strided_impl(
            reference,
            rect,
            patch,
            checkpoint,
            reference.dkl_matrix,
            reference.dkl_scale,
            reference.dkl_bias,
        )
    }

    fn update_patch_checkpointed_strided_impl(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: StridedPlanes<'_>,
        checkpoint: &mut Checkpoint,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) -> Result<CvvdpScore> {
        let rect = rect.clamp(reference.width, reference.height);
        checkpoint.active = true;
        checkpoint.bands.clear();
        checkpoint.gauss_data.clear();
        checkpoint.tile_data.clear();
        checkpoint.score = Some(self.score);
        if rect.is_empty() {
            return Ok(self.score);
        }
        if patch.width() != rect.width() || patch.height() != rect.height() {
            return Err(Error::DimensionMismatch {
                expected: rect.width() * rect.height() * 3,
                got: patch.width() * patch.height() * 3,
            });
        }
        self.save_gauss_rect(0, rect, &mut checkpoint.gauss_data);
        self.write_scale0_patch_impl(rect, patch, dkl_matrix, dkl_scale, dkl_bias);
        self.propagate(reference, rect, Some(checkpoint));
        Ok(self.score)
    }

    /// Update `rect` directly from a `patch` in place (no checkpoint).
    pub fn update_patch(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: LinearPlanes<'_>,
    ) -> Result<CvvdpScore> {
        self.update_patch_strided(reference, rect, StridedPlanes::Uniform(patch))
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn update_patch_strided_with_dkl(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: StridedPlanes<'_>,
        dkl: DklInput,
    ) -> Result<CvvdpScore> {
        self.update_patch_strided_impl(reference, rect, patch, dkl.matrix, dkl.scale, dkl.bias)
    }

    pub(crate) fn update_patch_strided(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: StridedPlanes<'_>,
    ) -> Result<CvvdpScore> {
        self.update_patch_strided_impl(
            reference,
            rect,
            patch,
            reference.dkl_matrix,
            reference.dkl_scale,
            reference.dkl_bias,
        )
    }

    fn update_patch_strided_impl(
        &mut self,
        reference: &IncrementalRef,
        rect: Rect,
        patch: StridedPlanes<'_>,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) -> Result<CvvdpScore> {
        let rect = rect.clamp(reference.width, reference.height);
        if rect.is_empty() {
            return Ok(self.score);
        }
        if patch.width() != rect.width() || patch.height() != rect.height() {
            return Err(Error::DimensionMismatch {
                expected: rect.width() * rect.height() * 3,
                got: patch.width() * patch.height() * 3,
            });
        }
        self.write_scale0_patch_impl(rect, patch, dkl_matrix, dkl_scale, dkl_bias);
        self.propagate(reference, rect, None);
        Ok(self.score)
    }

    /// Roll back the exact state saved by the most recent checkpointed update.
    pub fn rollback(&mut self, checkpoint: &Checkpoint) {
        if !checkpoint.active {
            return;
        }
        if let Some(prev) = checkpoint.score {
            self.score = prev;
        }
        if checkpoint.bands.is_empty() {
            return;
        }
        let mut g_at = 0usize;
        let mut t_at = 0usize;
        for (k, undo) in checkpoint.bands.iter().enumerate() {
            let level = &mut self.levels[k];
            let gr = undo.gauss_rect;
            if !gr.is_empty() {
                let gw = gr.width();
                for c in 0..3 {
                    for y in gr.y0..gr.y1 {
                        let start = y * level.w + gr.x0;
                        level.gauss[c][start..start + gw]
                            .copy_from_slice(&checkpoint.gauss_data[g_at..g_at + gw]);
                        g_at += gw;
                    }
                }
            }
            if !undo.mask_inval.is_empty() {
                for c in 0..3 {
                    level.masks[c].invalidate(undo.mask_inval.clone());
                }
            }
            if !undo.tile_rect.is_empty() && !level.tiles.is_empty() {
                let tr = undo.tile_rect;
                let tw = tr.width();
                for ty in tr.y0..tr.y1 {
                    let start = ty * level.tiles_x + tr.x0;
                    level.tiles[start..start + tw]
                        .copy_from_slice(&checkpoint.tile_data[t_at..t_at + tw]);
                    t_at += tw;
                    level.recompute_row_sum(ty);
                }
            }
            level.band_sum = undo.band_sum;
        }
        debug_assert_eq!(g_at, checkpoint.gauss_data.len());
        debug_assert_eq!(t_at, checkpoint.tile_data.len());
    }

    /// Capture the current (post-patch) state along the exact geometry recorded
    /// in `shape_from` into `dst`, reusing capacities when large enough or
    /// reserving exact capacity fallibly. Replaying `dst` via [`Self::rollback`]
    /// commits the staged candidate in place with zero recomputation.
    #[cfg(feature = "zenpsy")]
    pub(crate) fn capture_checkpoint_shape(
        &self,
        shape_from: &Checkpoint,
        dst: &mut Checkpoint,
    ) -> core::result::Result<(), alloc::collections::TryReserveError> {
        let n_bands = shape_from.bands.len();
        let n_gauss = shape_from.gauss_data.len();
        let n_tiles = shape_from.tile_data.len();
        let reuse = dst.bands.capacity() >= n_bands
            && dst.gauss_data.capacity() >= n_gauss
            && dst.tile_data.capacity() >= n_tiles;

        if reuse {
            dst.bands.clear();
            dst.gauss_data.clear();
            dst.tile_data.clear();
            self.copy_checkpoint_shape(
                shape_from,
                &mut dst.bands,
                &mut dst.gauss_data,
                &mut dst.tile_data,
            );
            dst.score = Some(self.score);
            dst.active = true;
            return Ok(());
        }

        // If `dst` is currently empty, drop old capacities first so peak memory
        // never holds old + new buffers simultaneously. If `dst` already holds a
        // live staged candidate, allocate replacements first so OOM preserves it.
        if !dst.active {
            dst.bands = Vec::new();
            dst.gauss_data = Vec::new();
            dst.tile_data = Vec::new();
        }
        let mut new_bands = Vec::new();
        new_bands.try_reserve_exact(n_bands)?;
        let mut new_gauss = Vec::new();
        new_gauss.try_reserve_exact(n_gauss)?;
        let mut new_tiles = Vec::new();
        new_tiles.try_reserve_exact(n_tiles)?;
        self.copy_checkpoint_shape(shape_from, &mut new_bands, &mut new_gauss, &mut new_tiles);
        dst.bands = new_bands;
        dst.gauss_data = new_gauss;
        dst.tile_data = new_tiles;
        dst.score = Some(self.score);
        dst.active = true;
        Ok(())
    }

    #[cfg(feature = "zenpsy")]
    fn copy_checkpoint_shape(
        &self,
        shape_from: &Checkpoint,
        bands: &mut Vec<BandUndo>,
        gauss_data: &mut Vec<f32>,
        tile_data: &mut Vec<[f64; 3]>,
    ) {
        for (k, undo) in shape_from.bands.iter().enumerate() {
            let level = &self.levels[k];
            bands.push(BandUndo {
                gauss_rect: undo.gauss_rect,
                mask_inval: undo.mask_inval.clone(),
                tile_rect: undo.tile_rect,
                band_sum: level.band_sum,
            });
            self.save_gauss_rect(k, undo.gauss_rect, gauss_data);
            if !undo.tile_rect.is_empty() && !level.tiles.is_empty() {
                let tr = undo.tile_rect;
                let tw = tr.width();
                for ty in tr.y0..tr.y1 {
                    let start = ty * level.tiles_x + tr.x0;
                    tile_data.extend_from_slice(&level.tiles[start..start + tw]);
                }
            }
        }
        debug_assert_eq!(gauss_data.len(), shape_from.gauss_data.len());
        debug_assert_eq!(tile_data.len(), shape_from.tile_data.len());
    }

    fn save_gauss_rect(&self, k: usize, r: Rect, out: &mut Vec<f32>) {
        if r.is_empty() {
            return;
        }
        let level = &self.levels[k];
        for c in 0..3 {
            for y in r.y0..r.y1 {
                let start = y * level.w + r.x0;
                out.extend_from_slice(&level.gauss[c][start..start + r.width()]);
            }
        }
    }

    fn write_scale0_full(
        &mut self,
        reference: &IncrementalRef,
        candidate: StridedPlanes<'_>,
        rect: Rect,
    ) {
        self.write_scale0_full_impl(
            candidate,
            rect,
            reference.dkl_matrix,
            reference.dkl_scale,
            reference.dkl_bias,
        );
    }

    fn write_scale0_full_impl(
        &mut self,
        candidate: StridedPlanes<'_>,
        rect: Rect,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) {
        let w = self.levels[0].w;
        let rw = rect.width();
        let (a, rest) = self.levels[0].gauss.split_at_mut(1);
        let (rg, vy) = rest.split_at_mut(1);
        for y in rect.y0..rect.y1 {
            let off = y * w + rect.x0;
            linear_row_to_dkl(
                &candidate.row(0, y)[rect.x0..rect.x1],
                &candidate.row(1, y)[rect.x0..rect.x1],
                &candidate.row(2, y)[rect.x0..rect.x1],
                dkl_scale,
                dkl_bias,
                &dkl_matrix,
                &mut a[0][off..off + rw],
                &mut rg[0][off..off + rw],
                &mut vy[0][off..off + rw],
            );
        }
    }

    fn write_scale0_patch_impl(
        &mut self,
        rect: Rect,
        patch: StridedPlanes<'_>,
        dkl_matrix: [[f32; 3]; 3],
        dkl_scale: f32,
        dkl_bias: f32,
    ) {
        let w = self.levels[0].w;
        let rw = rect.width();
        let (a, rest) = self.levels[0].gauss.split_at_mut(1);
        let (rg, vy) = rest.split_at_mut(1);
        for dy in 0..rect.height() {
            let y = rect.y0 + dy;
            let off = y * w + rect.x0;
            linear_row_to_dkl(
                patch.row(0, dy),
                patch.row(1, dy),
                patch.row(2, dy),
                dkl_scale,
                dkl_bias,
                &dkl_matrix,
                &mut a[0][off..off + rw],
                &mut rg[0][off..off + rw],
                &mut vy[0][off..off + rw],
            );
        }
    }

    fn propagate(
        &mut self,
        reference: &IncrementalRef,
        rect0: Rect,
        mut checkpoint: Option<&mut Checkpoint>,
    ) {
        const MAX_LEVELS: usize = 32;
        let n_levels = self.levels.len();
        assert!(n_levels <= MAX_LEVELS);
        let mut dirty_rects = [Rect::new(0, 0, 0, 0); MAX_LEVELS];
        dirty_rects[0] = rect0;

        // Step 1: reduce DKL pyramid levels 1..n_levels on dirty footprints.
        for k in 1..n_levels {
            let (pw, ph) = (self.levels[k - 1].w, self.levels[k - 1].h);
            let (dw, dh) = (self.levels[k].w, self.levels[k].h);
            let dr = reduce_footprint(dirty_rects[k - 1], dw, dh);
            if let Some(ckpt) = checkpoint.as_deref_mut() {
                self.save_gauss_rect(k, dr, &mut ckpt.gauss_data);
            }
            if !dr.is_empty() {
                let (prev_slice, cur_slice) = self.levels.split_at_mut(k);
                let prev = &prev_slice[k - 1];
                let cur = &mut cur_slice[0];
                for c in 0..3 {
                    reduce_rect(
                        &prev.gauss[c],
                        pw,
                        ph,
                        &mut cur.gauss[c],
                        dw,
                        dr,
                        &mut self.scratch.v_row,
                    );
                }
            }
            dirty_rects[k] = dr;
        }

        let mask_c_lin = powf_const(10.0, MASK_C);
        let d_max_lin = powf_const(10.0, D_MAX);
        let eps_p = powf_const(SAFE_EPS, MASK_P);
        let eps_qs = [
            powf_const(SAFE_EPS, MASK_Q[0]),
            powf_const(SAFE_EPS, MASK_Q[1]),
            powf_const(SAFE_EPS, MASK_Q[2]),
        ];

        // Step 2: update each band's tiles + sums.
        for k in 0..n_levels {
            let rb = &reference.bands[k];
            let (bw, bh) = (rb.w, rb.h);
            let is_baseband = k + 1 == n_levels;

            if is_baseband {
                let old_sum = self.levels[k].band_sum;
                let npix = bw * bh;
                let g = &self.levels[k].gauss;
                let sum_l: f32 = g[0].iter().map(|v| v.max(0.01)).sum();
                let l_mean = sum_l / npix as f32;
                let mut sums = [0.0f64; 3];
                for c in 0..3 {
                    let sc = rb.sens[c][0];
                    let rp = &rb.r_p[c];
                    let gc = &g[c];
                    let mut acc = 0.0f64;
                    for i in 0..npix {
                        let tp = (gc[i] / l_mean) * sc;
                        acc += l2_term_f64((tp - rp[i]).abs());
                    }
                    sums[c] = acc;
                }
                self.levels[k].band_sum = sums;
                if let Some(ckpt) = checkpoint.as_deref_mut() {
                    ckpt.bands.push(BandUndo {
                        gauss_rect: dirty_rects[k],
                        mask_inval: 0..0,
                        tile_rect: Rect::new(0, 0, 0, 0),
                        band_sum: old_sum,
                    });
                }
                continue;
            }

            let c_rect = dirty_rects[k].union(expand_footprint(dirty_rects[k + 1], bw, bh));
            let blur_active = bw > PU_PADSIZE && bh > PU_PADSIZE;
            let dirty_pool = if c_rect.is_empty() {
                Rect::new(0, 0, 0, 0)
            } else if blur_active {
                c_rect.expand(PU_RADIUS, bw, bh).align_tiles(bw, bh)
            } else {
                Rect::full(bw, bh)
            };
            let tile_rect = if dirty_pool.is_empty() {
                Rect::new(0, 0, 0, 0)
            } else {
                dirty_pool.tile_indices()
            };

            let old_sum = self.levels[k].band_sum;
            let mask_inval = if blur_active && !c_rect.is_empty() {
                c_rect.y0..c_rect.y1
            } else {
                0..0
            };

            if let Some(ckpt) = checkpoint.as_deref_mut() {
                if !tile_rect.is_empty() {
                    let level = &self.levels[k];
                    for ty in tile_rect.y0..tile_rect.y1 {
                        let start = ty * level.tiles_x + tile_rect.x0;
                        ckpt.tile_data
                            .extend_from_slice(&level.tiles[start..start + tile_rect.width()]);
                    }
                }
                ckpt.bands.push(BandUndo {
                    gauss_rect: dirty_rects[k],
                    mask_inval: mask_inval.clone(),
                    tile_rect,
                    band_sum: old_sum,
                });
            }

            if dirty_pool.is_empty() {
                continue;
            }

            let pw = dirty_pool.width();
            let (cw, ch) = (self.levels[k + 1].w, self.levels[k + 1].h);

            // Split borrow `levels[k]` (mut) and `levels[k + 1]` (immutable).
            let (cur_slice, next_slice) = self.levels.split_at_mut(k + 1);
            let level = &mut cur_slice[k];
            let coarse_level = &next_slice[0];

            if !mask_inval.is_empty() {
                for c in 0..3 {
                    level.masks[c].invalidate(mask_inval.clone());
                }
            }

            // Ensure scratch row buffers.
            if self.scratch.exp_l.len() < bw {
                self.scratch.exp_l.resize(bw, 0.0);
            }
            if self.scratch.exp_c.len() < bw {
                self.scratch.exp_c.resize(bw, 0.0);
            }
            for c in 0..3 {
                if self.scratch.t_p_row[c].len() < pw {
                    self.scratch.t_p_row[c].resize(pw, 0.0);
                }
                if self.scratch.m_mm[c].len() < pw {
                    self.scratch.m_mm[c].resize(pw, 0.0);
                }
                if self.scratch.d_out[c].len() < pw {
                    self.scratch.d_out[c].resize(pw, 0.0);
                }
            }
            if self.scratch.h_out.len() < pw {
                self.scratch.h_out.resize(pw, 0.0);
            }
            let pad_need = pw + 2 * PU_RADIUS;
            if self.scratch.pad.len() < pad_need {
                self.scratch.pad.resize(pad_need, 0.0);
            }

            // Zero out tiles we are about to repopulate.
            for ty in tile_rect.y0..tile_rect.y1 {
                let start = ty * level.tiles_x + tile_rect.x0;
                level.tiles[start..start + tile_rect.width()].fill([0.0f64; 3]);
            }

            // Process `dirty_pool` in vertical strips of at most `POOL_ROWS = 32`
            // rows so `POOL_ROWS + 2 * PU_RADIUS = 44 <= ROW_SLOTS (48)` never
            // evicts a cached halo row before it is consumed.
            let cols = dirty_pool.x0..dirty_pool.x1;
            let near_x_edge = cols.start < PU_RADIUS || cols.end + PU_RADIUS > bw;
            let src_cols = if near_x_edge {
                0..bw
            } else {
                (cols.start - PU_RADIUS)..(cols.end + PU_RADIUS)
            };
            let src_len = src_cols.len();
            let strip_cap = POOL_ROWS * pw;
            for c in 0..3 {
                if self.scratch.strip_tp[c].len() < strip_cap {
                    self.scratch.strip_tp[c].resize(strip_cap, 0.0);
                }
            }
            let mut strip_y0 = dirty_pool.y0;
            while strip_y0 < dirty_pool.y1 {
                let strip_y1 = (strip_y0 + POOL_ROWS).min(dirty_pool.y1);
                let mut saved_mask: [u32; 3] = [0; 3];
                if blur_active {
                    let mut y_min = strip_y0.saturating_sub(PU_RADIUS);
                    let mut y_max = (strip_y1 + PU_RADIUS).min(bh);
                    if strip_y0 < PU_RADIUS {
                        y_min = 0;
                        y_max = y_max.max((PU_RADIUS + 1).min(bh));
                    }
                    if strip_y1 + PU_RADIUS > bh {
                        y_max = bh;
                        y_min = y_min.min(bh.saturating_sub(PU_RADIUS + 1));
                    }
                    for y in y_min..y_max {
                        let all_cached = level.masks[0].covers(y, cols.clone())
                            && level.masks[1].covers(y, cols.clone())
                            && level.masks[2].covers(y, cols.clone());
                        if all_cached {
                            continue;
                        }
                        let off = y * bw;
                        let in_strip = y >= strip_y0 && y < strip_y1;
                        let strip_row = if in_strip { y - strip_y0 } else { 0 };
                        expand_row_segment(
                            &coarse_level.gauss[0],
                            cw,
                            ch,
                            y,
                            src_cols.clone(),
                            &mut self.scratch.v_tmp,
                            &mut self.scratch.exp_l[..src_len],
                        );
                        for c in 0..3 {
                            if level.masks[c].covers(y, cols.clone()) {
                                continue;
                            }
                            let exp_slice = if c == 0 {
                                &self.scratch.exp_l[..src_len]
                            } else {
                                expand_row_segment(
                                    &coarse_level.gauss[c],
                                    cw,
                                    ch,
                                    y,
                                    src_cols.clone(),
                                    &mut self.scratch.v_tmp,
                                    &mut self.scratch.exp_c[..src_len],
                                );
                                &self.scratch.exp_c[..src_len]
                            };
                            let p = &mut self.scratch.pad[..pad_need];
                            if near_x_edge {
                                for j in 0..pad_need {
                                    let sx = reflect_exc(
                                        cols.start as isize + j as isize - PU_RADIUS as isize,
                                        bw,
                                    );
                                    let l_bkg = self.scratch.exp_l[sx].max(0.01);
                                    let tp = ((level.gauss[c][off + sx] - exp_slice[sx]) / l_bkg)
                                        .clamp(-1000.0, 1000.0)
                                        * rb.sens[c][off + sx];
                                    p[j] = tp.abs().min(rb.r_p[c][off + sx].abs());
                                    if in_strip && j >= PU_RADIUS && j < PU_RADIUS + pw {
                                        self.scratch.strip_tp[c]
                                            [strip_row * pw + (j - PU_RADIUS)] = tp;
                                    }
                                }
                                if in_strip {
                                    saved_mask[c] |= 1u32 << strip_row;
                                }
                            } else {
                                let sx0 = src_cols.start;
                                if in_strip {
                                    compute_tp_and_mask_save(
                                        &level.gauss[c][off + sx0..off + sx0 + pad_need],
                                        &exp_slice[..pad_need],
                                        &self.scratch.exp_l[..pad_need],
                                        &rb.sens[c][off + sx0..off + sx0 + pad_need],
                                        &rb.r_p[c][off + sx0..off + sx0 + pad_need],
                                        p,
                                        &mut self.scratch.strip_tp[c]
                                            [strip_row * pw..(strip_row + 1) * pw],
                                        PU_RADIUS,
                                    );
                                    saved_mask[c] |= 1u32 << strip_row;
                                } else {
                                    compute_tp_and_mask(
                                        &level.gauss[c][off + sx0..off + sx0 + pad_need],
                                        &exp_slice[..pad_need],
                                        &self.scratch.exp_l[..pad_need],
                                        &rb.sens[c][off + sx0..off + sx0 + pad_need],
                                        &rb.r_p[c][off + sx0..off + sx0 + pad_need],
                                        p,
                                    );
                                }
                            }
                            blur13_h_padded(p, &mut self.scratch.h_out[..pw]);
                            level.masks[c].write_span(y, cols.clone(), &self.scratch.h_out[..pw]);
                        }
                    }
                }

                for y in strip_y0..strip_y1 {
                    let off = y * bw + dirty_pool.x0;
                    let strip_row = y - strip_y0;
                    let bit = 1u32 << strip_row;
                    let need_any_tp = (saved_mask[0] & bit) == 0
                        || (saved_mask[1] & bit) == 0
                        || (saved_mask[2] & bit) == 0;
                    if need_any_tp {
                        expand_row_segment(
                            &coarse_level.gauss[0],
                            cw,
                            ch,
                            y,
                            cols.clone(),
                            &mut self.scratch.v_tmp,
                            &mut self.scratch.exp_l[..pw],
                        );
                    }
                    for c in 0..3 {
                        if (saved_mask[c] & bit) == 0 {
                            let exp_slice = if c == 0 {
                                &self.scratch.exp_l[..pw]
                            } else {
                                expand_row_segment(
                                    &coarse_level.gauss[c],
                                    cw,
                                    ch,
                                    y,
                                    cols.clone(),
                                    &mut self.scratch.v_tmp,
                                    &mut self.scratch.exp_c[..pw],
                                );
                                &self.scratch.exp_c[..pw]
                            };
                            compute_tp_row(
                                &level.gauss[c][off..off + pw],
                                exp_slice,
                                &self.scratch.exp_l[..pw],
                                &rb.sens[c][off..off + pw],
                                &mut self.scratch.t_p_row[c][..pw],
                            );
                        }
                        if blur_active {
                            let rows: [&[f32]; PU_TAPS] = core::array::from_fn(|t| {
                                let sy =
                                    reflect_exc(y as isize + t as isize - PU_RADIUS as isize, bh);
                                &level.masks[c].row(sy)[dirty_pool.x0..dirty_pool.x1]
                            });
                            blur13_v_scaled(rows, mask_c_lin, &mut self.scratch.m_mm[c][..pw]);
                        } else {
                            let tp_slice = if (saved_mask[c] & bit) != 0 {
                                &self.scratch.strip_tp[c][strip_row * pw..(strip_row + 1) * pw]
                            } else {
                                &self.scratch.t_p_row[c][..pw]
                            };
                            let rp = &rb.r_p[c][off..off + pw];
                            let mm = &mut self.scratch.m_mm[c][..pw];
                            for x in 0..pw {
                                mm[x] = tp_slice[x].abs().min(rp[x].abs()) * mask_c_lin;
                            }
                        }
                    }

                    let tp0 = if (saved_mask[0] & bit) != 0 {
                        &self.scratch.strip_tp[0][strip_row * pw..(strip_row + 1) * pw]
                    } else {
                        &self.scratch.t_p_row[0][..pw]
                    };
                    let tp1 = if (saved_mask[1] & bit) != 0 {
                        &self.scratch.strip_tp[1][strip_row * pw..(strip_row + 1) * pw]
                    } else {
                        &self.scratch.t_p_row[1][..pw]
                    };
                    let tp2 = if (saved_mask[2] & bit) != 0 {
                        &self.scratch.strip_tp[2][strip_row * pw..(strip_row + 1) * pw]
                    } else {
                        &self.scratch.t_p_row[2][..pw]
                    };
                    let [da, drg, dvy] = &mut self.scratch.d_out;
                    crate::math::mask_fold_pool_into(
                        [&mut da[..pw], &mut drg[..pw], &mut dvy[..pw]],
                        [tp0, tp1, tp2],
                        [
                            &rb.r_p[0][off..off + pw],
                            &rb.r_p[1][off..off + pw],
                            &rb.r_p[2][off..off + pw],
                        ],
                        [
                            &self.scratch.m_mm[0][..pw],
                            &self.scratch.m_mm[1][..pw],
                            &self.scratch.m_mm[2][..pw],
                        ],
                        SAFE_EPS,
                        MASK_P,
                        eps_p,
                        MASK_Q,
                        eps_qs,
                        &XCM_3X3,
                        d_max_lin,
                    );

                    // Accumulate into 8×8 tiles along this row (SIMD f32x8 per 8-pixel tile).
                    let ty = y / TILE;
                    let tile_row_base = ty * level.tiles_x;
                    accumulate_l2_tiles_row(
                        &self.scratch.d_out[0][..pw],
                        &self.scratch.d_out[1][..pw],
                        &self.scratch.d_out[2][..pw],
                        dirty_pool.x0,
                        dirty_pool.x1,
                        tile_rect.x0,
                        tile_rect.x1,
                        &mut level.tiles[tile_row_base..tile_row_base + level.tiles_x],
                    );
                }

                strip_y0 = strip_y1;
            }

            for ty in tile_rect.y0..tile_rect.y1 {
                level.recompute_row_sum(ty);
            }
            level.recompute_band_sum();
        }

        // Step 3: pool updated band sums into CvvdpScore (stack-only, 0 allocs).
        let mut band_sums = [[0.0f64; 3]; MAX_LEVELS];
        let mut band_pixels = [0usize; MAX_LEVELS];
        for (k, level) in self.levels.iter().enumerate() {
            band_sums[k] = level.band_sum;
            band_pixels[k] = level.w * level.h;
        }
        self.score = pool_band_l2_sums(&band_sums[..n_levels], &band_pixels[..n_levels]);
    }
}

/// Exact closed-form heap accounting for [`IncrementalRef`], [`FrameWorkspace`],
/// [`IncrementalState`], and [`Checkpoint`].
#[cfg(feature = "zenpsy")]
pub(crate) mod plan {
    use super::*;
    use core::mem::size_of;

    /// Rust `RawVec::MIN_NON_ZERO_CAP` threshold matching liballoc.
    #[inline]
    pub(crate) const fn vec_min_non_zero_cap(elem_size: usize) -> usize {
        if elem_size == 1 {
            8
        } else if elem_size <= 1024 {
            4
        } else {
            1
        }
    }

    /// Capacity allocated when an empty `Vec<T>` grows once via `resize(len)` / `reserve(len)`.
    #[inline]
    pub(crate) const fn vec_grow_once(len: usize, elem_size: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let min_cap = vec_min_non_zero_cap(elem_size);
        if len < min_cap { min_cap } else { len }
    }

    /// Capacity allocated when an empty `Vec<T>` grows via `len` sequential `push()` calls.
    #[inline]
    pub(crate) const fn vec_push_cap(len: usize, elem_size: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let min_cap = vec_min_non_zero_cap(elem_size);
        let target = if len < min_cap { min_cap } else { len };
        target.next_power_of_two()
    }

    /// Simulate one `Vec::extend_from_slice` of `add` elements on amortized capacity `cap`.
    #[inline]
    fn vec_extend_sim(cap: &mut usize, len: &mut usize, add: usize, elem_size: usize) {
        if add == 0 {
            return;
        }
        let needed = len.saturating_add(add);
        if needed > *cap {
            let doubled = cap.saturating_mul(2);
            let min_cap = vec_min_non_zero_cap(elem_size);
            *cap = doubled.max(needed).max(min_cap);
        }
        *len = needed;
    }

    /// Exact pyramid band count matching `crate::kernels::pyramid::band_frequencies(ppd, w, h).len()`
    /// with zero heap allocations and pure `no_std` arithmetic.
    pub(crate) fn band_count(ppd: f32, width: usize, height: usize) -> usize {
        const MIN_FREQ: f32 = 0.2;
        let min_dim = width.min(height);
        if min_dim < 4 {
            return 1;
        }
        let max_levels = (min_dim.ilog2() as usize).saturating_sub(1);
        let half_ppd = ppd / 2.0;
        let mut max_band = max_levels;
        if half_ppd <= MIN_FREQ {
            max_band = 0;
        } else {
            let mut pow = 1.0_f32;
            for f in 0..14usize {
                if 0.3228_f32 * pow * half_ppd <= MIN_FREQ {
                    max_band = f + 1;
                    break;
                }
                pow *= 0.5_f32;
            }
        }
        (max_band + 1).min(max_levels) + 1
    }

    /// Exact retained heap bytes in [`IncrementalRef`] for `(w, h, n_levels)`.
    pub(crate) fn ref_retained_bytes(w: usize, h: usize, n_levels: usize) -> u64 {
        let f32_b = size_of::<f32>() as u64;
        let rb_b = size_of::<RefBand>() as u64;
        let mut sum_px = 0u64;
        let (mut bw, mut bh) = (w, h);
        for _ in 0..n_levels {
            sum_px = sum_px.saturating_add((bw as u64).saturating_mul(bh as u64));
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }
        // bands Vec<RefBand> + 6 * sum_px f32 (3 sens + 3 r_p)
        (n_levels as u64)
            .saturating_mul(rb_b)
            .saturating_add(6u64.saturating_mul(sum_px).saturating_mul(f32_b))
    }

    /// Exact peak heap bytes during `IncrementalRef::new_strided` + input unpack.
    pub(crate) fn ref_prepare_peak_bytes(w: usize, h: usize, n_levels: usize, unpack: u64) -> u64 {
        let f32_b = size_of::<f32>() as u64;
        let gauss_elem_b = size_of::<([Vec<f32>; 3], usize, usize)>() as u64;
        let mut sum_px = 0u64;
        let (mut bw, mut bh) = (w, h);
        for _ in 0..n_levels {
            sum_px = sum_px.saturating_add((bw as u64).saturating_mul(bh as u64));
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        let retained = ref_retained_bytes(w, h, n_levels);
        let freqs = (n_levels as u64).saturating_mul(f32_b);
        let gauss = (n_levels as u64)
            .saturating_mul(gauss_elem_b)
            .saturating_add(3u64.saturating_mul(sum_px).saturating_mul(f32_b));
        // v_row + v_tmp + exp_l + exp_c + log_l_row (5 * w f32)
        let rows = 5u64.saturating_mul(w as u64).saturating_mul(f32_b);

        unpack
            .saturating_add(retained)
            .saturating_add(freqs)
            .saturating_add(gauss)
            .saturating_add(rows)
    }

    /// Exact peak heap bytes for `FrameWorkspace::compare_strided` on a fresh workspace
    /// + input unpack + optional owned `Assessment` score storage.
    pub(crate) fn warm_eval_bytes(
        w: usize,
        h: usize,
        n_levels: usize,
        unpack: u64,
        owned_score_bytes: u64,
    ) -> u64 {
        let f32_b = size_of::<f32>() as u64;
        let gauss_slot_b = size_of::<[Vec<f32>; 3]>() as u64;
        let sum3_b = size_of::<[f64; 3]>() as u64;
        let usize_b = size_of::<usize>() as u64;

        let mut sum_px_grow = 0u64;
        let (mut bw, mut bh) = (w, h);
        for _ in 0..n_levels {
            sum_px_grow = sum_px_grow
                .saturating_add(vec_grow_once(bw.saturating_mul(bh), size_of::<f32>()) as u64);
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        let gauss_hdr = (vec_grow_once(n_levels, size_of::<[Vec<f32>; 3]>()) as u64)
            .saturating_mul(gauss_slot_b);
        let gauss_data = 3u64.saturating_mul(sum_px_grow).saturating_mul(f32_b);

        let non_baseband_scratch = if n_levels >= 2 {
            let n0_grow = vec_grow_once(w.saturating_mul(h), size_of::<f32>()) as u64;
            let w_grow = vec_grow_once(w, size_of::<f32>()) as u64;
            let cw_grow = vec_grow_once(w.div_ceil(2), size_of::<f32>()) as u64;
            let pad_grow = vec_grow_once(w.saturating_add(2 * PU_RADIUS), size_of::<f32>()) as u64;
            // t_p[0..3] + m_h[0..3] = 6 planes at level 0;
            // v_row + exp_l + exp_c + m_mm[0..3] + d_out[0..3] = 9 rows of width w;
            // plus v_tmp (cw) and pad (w + 2*PU_RADIUS).
            6u64.saturating_mul(n0_grow)
                .saturating_add(9u64.saturating_mul(w_grow))
                .saturating_add(cw_grow)
                .saturating_add(pad_grow)
                .saturating_mul(f32_b)
        } else {
            0
        };

        let band_sums =
            (vec_push_cap(n_levels, size_of::<[f64; 3]>()) as u64).saturating_mul(sum3_b);
        let band_pixels =
            (vec_push_cap(n_levels, size_of::<usize>()) as u64).saturating_mul(usize_b);

        unpack
            .saturating_add(gauss_hdr)
            .saturating_add(gauss_data)
            .saturating_add(non_baseband_scratch)
            .saturating_add(band_sums)
            .saturating_add(band_pixels)
            .saturating_add(owned_score_bytes)
    }

    /// Exact retained heap bytes in [`IncrementalState`] after `new_strided` finishes
    /// (includes `levels` and the populated `IncScratch` retained inside `IncrementalState`).
    pub(crate) fn patch_session_retained_bytes(w: usize, h: usize, n_levels: usize) -> u64 {
        let f32_b = size_of::<f32>() as u64;
        let level_b = size_of::<LevelState>() as u64;
        let sum3_b = size_of::<[f64; 3]>() as u64;

        let mut total = (n_levels as u64).saturating_mul(level_b);
        let (mut bw, mut bh) = (w, h);
        for k in 0..n_levels {
            let is_baseband = k + 1 == n_levels;
            let npix = (bw as u64).saturating_mul(bh as u64);
            // gauss[0..3]: vec![0.0; npix]
            total = total.saturating_add(3u64.saturating_mul(npix).saturating_mul(f32_b));
            if !is_baseband {
                let tiles_x = bw.div_ceil(TILE) as u64;
                let tiles_y = bh.div_ceil(TILE) as u64;
                total = total.saturating_add(
                    tiles_x
                        .saturating_mul(tiles_y)
                        .saturating_add(tiles_y)
                        .saturating_mul(sum3_b),
                );
                if bw > PU_PADSIZE && bh > PU_PADSIZE {
                    // 3 * MaskRowCache::new(bw, true): 3 * ROW_SLOTS * bw f32
                    total = total.saturating_add(
                        3u64.saturating_mul(ROW_SLOTS as u64)
                            .saturating_mul(bw as u64)
                            .saturating_mul(f32_b),
                    );
                }
            }
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        // IncScratch populated during the initial full-frame propagate():
        if n_levels >= 2 {
            let w_grow = vec_grow_once(w, size_of::<f32>()) as u64;
            let cw_grow = vec_grow_once(w.div_ceil(2), size_of::<f32>()) as u64;
            let strip_grow = vec_grow_once(POOL_ROWS.saturating_mul(w), size_of::<f32>()) as u64;
            let pad_grow = vec_grow_once(w.saturating_add(2 * PU_RADIUS), size_of::<f32>()) as u64;
            // v_row + exp_l + exp_c + t_p_row[3] + m_mm[3] + d_out[3] + h_out = 13 * w_grow
            // + v_tmp (cw_grow) + strip_tp[3] (3 * POOL_ROWS * w) + pad
            let scratch_bytes = 13u64
                .saturating_mul(w_grow)
                .saturating_add(cw_grow)
                .saturating_add(3u64.saturating_mul(strip_grow))
                .saturating_add(pad_grow)
                .saturating_mul(f32_b);
            total = total.saturating_add(scratch_bytes);
        }

        total
    }

    /// Shared dirty-rect & tile-rect pyramid walk for both `patch_probe_bytes`
    /// and `staged_checkpoint_bytes` so the two planners cannot drift apart.
    fn walk_patch_footprint(
        fw: usize,
        fh: usize,
        n_levels: usize,
        rect: Rect,
        mut on_gauss: impl FnMut(Rect),
        mut on_tile_rect: impl FnMut(Rect),
    ) -> bool {
        const MAX_LEVELS: usize = 32;
        let rect0 = rect.clamp(fw, fh);
        if rect0.is_empty() || n_levels == 0 || n_levels > MAX_LEVELS {
            return false;
        }

        let mut widths = [0usize; MAX_LEVELS];
        let mut heights = [0usize; MAX_LEVELS];
        let (mut bw, mut bh) = (fw, fh);
        for k in 0..n_levels {
            widths[k] = bw;
            heights[k] = bh;
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        let mut dirty_rects = [Rect::new(0, 0, 0, 0); MAX_LEVELS];
        dirty_rects[0] = rect0;
        on_gauss(rect0);
        for k in 1..n_levels {
            let dr = reduce_footprint(dirty_rects[k - 1], widths[k], heights[k]);
            on_gauss(dr);
            dirty_rects[k] = dr;
        }

        for k in 0..n_levels.saturating_sub(1) {
            let (bw, bh) = (widths[k], heights[k]);
            let c_rect = dirty_rects[k].union(expand_footprint(dirty_rects[k + 1], bw, bh));
            if c_rect.is_empty() {
                continue;
            }
            let blur_active = bw > PU_PADSIZE && bh > PU_PADSIZE;
            let dirty_pool = if blur_active {
                c_rect.expand(PU_RADIUS, bw, bh).align_tiles(bw, bh)
            } else {
                Rect::full(bw, bh)
            };
            on_tile_rect(dirty_pool.tile_indices());
        }
        true
    }

    /// Exact peak heap bytes allocated during `probe_patch` / `with_probe_patch` / `try_patch`
    /// on a fresh `Checkpoint` (simulates exact dirty-rect propagation and `Vec` growth).
    pub(crate) fn patch_probe_bytes(
        fw: usize,
        fh: usize,
        n_levels: usize,
        rect: Rect,
        unpack: u64,
        owned_score_bytes: u64,
    ) -> u64 {
        let mut gauss_cap = 0usize;
        let mut gauss_len = 0usize;
        let mut tile_cap = 0usize;
        let mut tile_len = 0usize;

        let active = walk_patch_footprint(
            fw,
            fh,
            n_levels,
            rect,
            |r| {
                if !r.is_empty() {
                    let gw = r.width();
                    let rows = r.height();
                    for _ in 0..3 {
                        for _ in 0..rows {
                            vec_extend_sim(&mut gauss_cap, &mut gauss_len, gw, size_of::<f32>());
                        }
                    }
                }
            },
            |tr| {
                let tw = tr.width();
                for _ in tr.y0..tr.y1 {
                    vec_extend_sim(&mut tile_cap, &mut tile_len, tw, size_of::<[f64; 3]>());
                }
            },
        );
        if !active {
            return unpack.saturating_add(owned_score_bytes);
        }

        let bands_bytes = (vec_push_cap(n_levels, size_of::<BandUndo>()) as u64)
            .saturating_mul(size_of::<BandUndo>() as u64);
        let gauss_bytes = (gauss_cap as u64).saturating_mul(size_of::<f32>() as u64);
        let tile_bytes = (tile_cap as u64).saturating_mul(size_of::<[f64; 3]>() as u64);

        unpack
            .saturating_add(bands_bytes)
            .saturating_add(gauss_bytes)
            .saturating_add(tile_bytes)
            .saturating_add(owned_score_bytes)
    }

    /// Exact bytes for a `staged_best` checkpoint reserved via `try_reserve_exact`.
    pub(crate) fn staged_checkpoint_bytes(
        fw: usize,
        fh: usize,
        n_levels: usize,
        rect: Rect,
    ) -> u64 {
        let mut gauss_len = 0usize;
        let mut tile_len = 0usize;
        let active = walk_patch_footprint(
            fw,
            fh,
            n_levels,
            rect,
            |r| {
                gauss_len += r.width() * r.height() * 3;
            },
            |tr| {
                tile_len += tr.width() * tr.height();
            },
        );
        if !active {
            return 0;
        }
        let bands_bytes = (n_levels as u64).saturating_mul(size_of::<BandUndo>() as u64);
        let gauss_bytes = (gauss_len as u64).saturating_mul(size_of::<f32>() as u64);
        let tile_bytes = (tile_len as u64).saturating_mul(size_of::<[f64; 3]>() as u64);
        bands_bytes
            .saturating_add(gauss_bytes)
            .saturating_add(tile_bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display::DisplayPreset;
    use crate::{Cvvdp, CvvdpParams};

    fn make_linear_image(w: usize, h: usize, seed: u32) -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..w * h)
                .map(|i| {
                    let x = i % w;
                    let y = i / w;
                    let h = ((i as u32).wrapping_mul(2_654_435_761) ^ seed ^ (c as u32 * 53)) >> 24;
                    let base = ((x * 7 + y * 5 + c * 29) % 190) as f32 / 255.0;
                    (base + (h as f32) / 768.0).clamp(0.0, 1.0)
                })
                .collect()
        })
    }

    #[test]
    fn incremental_and_workspace_match_official_cvvdp() {
        for preset in [DisplayPreset::MacbookPro16, DisplayPreset::Standard4k] {
            let model = preset.model();
            let geom = preset.geometry();
            let params = CvvdpParams {
                display: model,
                ..CvvdpParams::default()
            };
            for (w, h) in [(64, 64), (137, 113), (256, 192)] {
                let src = make_linear_image(w, h, 1);
                let noise = make_linear_image(w, h, 9);
                let mut dst = src.clone();
                for c in 0..3 {
                    for i in 0..w * h {
                        dst[c][i] = (src[c][i] + (noise[c][i] - 0.35) * 0.12).clamp(0.0, 1.0);
                    }
                }
                let mut official = Cvvdp::with_geometry(w as u32, h as u32, params, geom).unwrap();
                let official_jod = official
                    .score_from_linear_planes(
                        &src[0], &src[1], &src[2], &dst[0], &dst[1], &dst[2], w,
                    )
                    .unwrap() as f64;

                let ref_view =
                    LinearPlanes::new(src.each_ref().map(Vec::as_slice), w, h, w).unwrap();
                let dst_view =
                    LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap();
                let iref = IncrementalRef::new(model, geom, ref_view).unwrap();
                let mut ws = FrameWorkspace::new();
                let ws_score = ws.compare(&iref, dst_view).unwrap();
                let state = IncrementalState::new(&iref, dst_view).unwrap();
                let inc_score = state.score();

                assert!(
                    (ws_score.jod - official_jod).abs() < 5e-3,
                    "{preset:?} {w}x{h}: ws={} official={} diff={}",
                    ws_score.jod,
                    official_jod,
                    (ws_score.jod - official_jod).abs()
                );
                assert!(
                    (inc_score.jod - ws_score.jod).abs() < 1e-6,
                    "{preset:?} {w}x{h}: inc={} ws={} diff={}",
                    inc_score.jod,
                    ws_score.jod,
                    (inc_score.jod - ws_score.jod).abs()
                );
            }
        }
    }

    #[test]
    fn incremental_updates_match_fresh_and_rollback_is_bit_exact() {
        let (w, h) = (137, 113);
        let src = make_linear_image(w, h, 5);
        let mut dst = make_linear_image(w, h, 17);
        for c in 0..3 {
            for i in 0..w * h {
                dst[c][i] = (src[c][i] * 0.85 + dst[c][i] * 0.15).clamp(0.0, 1.0);
            }
        }
        let iref = IncrementalRef::from_preset(
            DisplayPreset::MacbookPro16,
            LinearPlanes::new(src.each_ref().map(Vec::as_slice), w, h, w).unwrap(),
        )
        .unwrap();
        let mut state = IncrementalState::new(
            &iref,
            LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap(),
        )
        .unwrap();
        let mut ckpt = Checkpoint::default();

        for (step, rect) in [
            Rect::new(0, 0, 16, 16),
            Rect::new(24, 32, 56, 64),
            Rect::new(105, 81, 137, 113),
        ]
        .into_iter()
        .enumerate()
        {
            let before = state.score();
            let pitch = rect.width() + 3;
            let patch: [Vec<f32>; 3] = core::array::from_fn(|c| {
                (0..pitch * rect.height())
                    .map(|i| (((i * 41 + c * 17 + step * 59) % 241) as f32) / 255.0)
                    .collect()
            });
            let pview = LinearPlanes::new(
                patch.each_ref().map(Vec::as_slice),
                rect.width(),
                rect.height(),
                pitch,
            )
            .unwrap();

            // Checkpointed update + rollback restores exact bits.
            let trial = state
                .update_patch_checkpointed(&iref, rect, pview, &mut ckpt)
                .unwrap();
            assert_ne!(trial.distortion.to_bits(), before.distortion.to_bits());
            state.rollback(&ckpt);
            assert_eq!(
                state.score().distortion.to_bits(),
                before.distortion.to_bits()
            );
            assert_eq!(state.score().jod.to_bits(), before.jod.to_bits());

            // Commit and compare against fresh IncrementalState on the modified image.
            let committed = state.update_patch(&iref, rect, pview).unwrap();
            assert_eq!(committed.distortion.to_bits(), trial.distortion.to_bits());
            for c in 0..3 {
                for dy in 0..rect.height() {
                    let y = rect.y0 + dy;
                    dst[c][y * w + rect.x0..y * w + rect.x1]
                        .copy_from_slice(&patch[c][dy * pitch..dy * pitch + rect.width()]);
                }
            }
            let fresh = IncrementalState::new(
                &iref,
                LinearPlanes::new(dst.each_ref().map(Vec::as_slice), w, h, w).unwrap(),
            )
            .unwrap();
            assert!(
                (committed.distortion - fresh.score().distortion).abs() < 1e-6,
                "step {step} {rect:?}: committed={} fresh={}",
                committed.distortion,
                fresh.score().distortion
            );
            assert!(
                (committed.jod - fresh.score().jod).abs() < 1e-6,
                "step {step} {rect:?}: committed_jod={} fresh_jod={}",
                committed.jod,
                fresh.score().jod
            );
        }
    }

    #[test]
    fn incremental_patch_matches_workspace_within_1e_12() {
        const SIDE: usize = 64;
        let src: [Vec<f32>; 3] = core::array::from_fn(|channel| {
            (0..SIDE * SIDE)
                .map(|i| 0.1 + ((i * 41 + channel * 59) % 251) as f32 / 300.0)
                .collect()
        });
        let mut baseline = src.clone();
        for plane in &mut baseline {
            for y in 12..52 {
                for x in 12..52 {
                    let value = &mut plane[y * SIDE + x];
                    *value = 1.0 - *value;
                }
            }
        }
        let rects = [
            Rect::new(16, 16, 48, 48),
            Rect::new(7, 5, 20, 16),
            Rect::new(55, 57, 64, 64),
            Rect::new(11, 13, 12, 14),
            Rect::new(0, 0, SIDE, SIDE),
        ];

        for preset in [
            DisplayPreset::MacbookPro16,
            DisplayPreset::Standard4k,
            DisplayPreset::StandardFhd,
        ] {
            let ref_view =
                LinearPlanes::new(src.each_ref().map(Vec::as_slice), SIDE, SIDE, SIDE).unwrap();
            let base_view =
                LinearPlanes::new(baseline.each_ref().map(Vec::as_slice), SIDE, SIDE, SIDE)
                    .unwrap();
            let iref = IncrementalRef::from_preset(preset, ref_view).unwrap();
            let mut ws = FrameWorkspace::new();
            let mut state = IncrementalState::new(&iref, base_view).unwrap();
            let mut ckpt = Checkpoint::default();

            let ws_base = ws.compare(&iref, base_view).unwrap();
            assert!(
                (state.score().distortion - ws_base.distortion).abs() < 1e-11,
                "{preset:?} base distortion: inc={} ws={}",
                state.score().distortion,
                ws_base.distortion
            );
            assert!(
                (state.score().jod - ws_base.jod).abs() < 1e-12,
                "{preset:?} base jod: inc={} ws={}",
                state.score().jod,
                ws_base.jod
            );

            for rect in rects {
                let mut candidate = baseline.clone();
                let mut patch: [Vec<f32>; 3] =
                    core::array::from_fn(|_| Vec::with_capacity(rect.width() * rect.height()));
                for c in 0..3 {
                    for y in rect.y0..rect.y1 {
                        let row = &src[c][y * SIDE + rect.x0..y * SIDE + rect.x1];
                        candidate[c][y * SIDE + rect.x0..y * SIDE + rect.x1].copy_from_slice(row);
                        patch[c].extend_from_slice(row);
                    }
                }
                let pview = LinearPlanes::new(
                    patch.each_ref().map(Vec::as_slice),
                    rect.width(),
                    rect.height(),
                    rect.width(),
                )
                .unwrap();
                let trial = state
                    .update_patch_checkpointed(&iref, rect, pview, &mut ckpt)
                    .unwrap();
                state.rollback(&ckpt);
                let cand_view =
                    LinearPlanes::new(candidate.each_ref().map(Vec::as_slice), SIDE, SIDE, SIDE)
                        .unwrap();
                let ws_score = ws.compare(&iref, cand_view).unwrap();
                assert!(
                    (trial.distortion - ws_score.distortion).abs() < 1e-11,
                    "{preset:?} {rect:?} distortion: trial={} ws={} diff={}",
                    trial.distortion,
                    ws_score.distortion,
                    (trial.distortion - ws_score.distortion).abs()
                );
                assert!(
                    (trial.jod - ws_score.jod).abs() < 1e-12,
                    "{preset:?} {rect:?} jod: trial={} ws={} diff={}",
                    trial.jod,
                    ws_score.jod,
                    (trial.jod - ws_score.jod).abs()
                );
            }
        }
    }

    #[cfg(feature = "zenpsy")]
    #[test]
    fn plan_band_count_matches_band_frequencies() {
        let dims = [
            4usize, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 127, 128, 255, 256, 512, 720, 1080,
            1920, 2160, 3840, 4096,
        ];
        for preset in [
            DisplayPreset::Standard4k,
            DisplayPreset::StandardFhd,
            DisplayPreset::MacbookPro16,
        ] {
            let ppd = preset.geometry().pixels_per_degree();
            for &w in &dims {
                for &h in &dims {
                    let expected = band_frequencies(ppd, w, h).len();
                    let got = super::plan::band_count(ppd, w, h);
                    assert_eq!(got, expected, "{preset:?} {w}x{h} ppd={ppd}");
                }
            }
        }
    }
}
