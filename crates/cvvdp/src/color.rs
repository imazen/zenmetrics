//! sRGB byte / linear-f32 → DKL opponent (A, RG, VY) planar.
//!
//! Honors `display.eotf` (Srgb / Pq / Hlg / Linear / Bt1886 /
//! Gamma(g)) and `display.primaries` (Bt709 / Bt2020 / DisplayP3 /
//! DciP3) via the host-scalar helpers in
//! [`crate::kernels::color`]. For `Eotf::Srgb + Primaries::Bt709`
//! the result is bit-identical to the historical hardcoded path (and
//! to `crate::host_scalar::predict_jod_still_3ch`). For any
//! other configuration the EOTF + matrix dispatch fires per-pixel.
//!
//! The 256-entry sRGB→linear LUT path is preserved for the common
//! sRGB case so the per-pixel work stays at "one LUT load + matrix
//! mul," matching v0.0.1 perf.

use alloc::vec::Vec;

use crate::kernels::color::{
    SRGB8_TO_LINEAR_LUT, display_byte_to_dkl_scalar, display_encoded_to_dkl_scalar,
    display_linear_rgb_to_dkl_scalar,
};
use crate::params::{DisplayModel, Eotf, Primaries};

/// Fast-path inner kernel: packed `RGBRGB…` u8 → DKL planes through the
/// pre-scaled LUT `ls[i] = s*SRGB8_TO_LINEAR_LUT[i] + bias` and the 3×3
/// matrix. Lane-built LUT reads + vector mul/add — per-element op order
/// matches the scalar loop exactly → bit-identical.
#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn srgb8_dkl_lut_packed_inner(
    token: Token,
    src: &[u8],
    ls: &[f32],
    m: &[[f32; 3]; 3],
    oa: &mut [f32],
    org: &mut [f32],
    ovy: &mut [f32],
) {
    let n = oa.len();
    debug_assert!(src.len() >= 3 * n && org.len() == n && ovy.len() == n);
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
    for i in (0..full).step_by(8) {
        let lra: [f32; 8] = core::array::from_fn(|j| ls[src[3 * (i + j)] as usize]);
        let lga: [f32; 8] = core::array::from_fn(|j| ls[src[3 * (i + j) + 1] as usize]);
        let lba: [f32; 8] = core::array::from_fn(|j| ls[src[3 * (i + j) + 2] as usize]);
        let lr = f32x8::load_t(token, &lra);
        let lg = f32x8::load_t(token, &lga);
        let lb = f32x8::load_t(token, &lba);
        (m00 * lr + m01 * lg + m02 * lb).store((&mut oa[i..i + 8]).try_into().unwrap());
        (m10 * lr + m11 * lg + m12 * lb).store((&mut org[i..i + 8]).try_into().unwrap());
        (m20 * lr + m21 * lg + m22 * lb).store((&mut ovy[i..i + 8]).try_into().unwrap());
    }
    for i in full..n {
        let lr = ls[src[3 * i] as usize];
        let lg = ls[src[3 * i + 1] as usize];
        let lb = ls[src[3 * i + 2] as usize];
        oa[i] = m[0][0] * lr + m[0][1] * lg + m[0][2] * lb;
        org[i] = m[1][0] * lr + m[1][1] * lg + m[1][2] * lb;
        ovy[i] = m[2][0] * lr + m[2][1] * lg + m[2][2] * lb;
    }
}

/// Planar-u8 variant of [`srgb8_dkl_lut_packed_inner`]: `pr`/`pg`/`pb`
/// are the band's R/G/B channel slices (`len` pixels each). Identical
/// LUT + matrix op order → bit-identical to the scalar loop.
#[archmage::attune(_*_t, +v4x(cfg(avx512)), define(f32x8))]
#[allow(clippy::too_many_arguments)]
fn srgb8_dkl_lut_planes_inner(
    token: Token,
    pr: &[u8],
    pg: &[u8],
    pb: &[u8],
    ls: &[f32],
    m: &[[f32; 3]; 3],
    oa: &mut [f32],
    org: &mut [f32],
    ovy: &mut [f32],
) {
    let n = oa.len();
    debug_assert!(pr.len() >= n && pg.len() >= n && pb.len() >= n);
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
    for i in (0..full).step_by(8) {
        let lra: [f32; 8] = core::array::from_fn(|j| ls[pr[i + j] as usize]);
        let lga: [f32; 8] = core::array::from_fn(|j| ls[pg[i + j] as usize]);
        let lba: [f32; 8] = core::array::from_fn(|j| ls[pb[i + j] as usize]);
        let lr = f32x8::load_t(token, &lra);
        let lg = f32x8::load_t(token, &lga);
        let lb = f32x8::load_t(token, &lba);
        (m00 * lr + m01 * lg + m02 * lb).store((&mut oa[i..i + 8]).try_into().unwrap());
        (m10 * lr + m11 * lg + m12 * lb).store((&mut org[i..i + 8]).try_into().unwrap());
        (m20 * lr + m21 * lg + m22 * lb).store((&mut ovy[i..i + 8]).try_into().unwrap());
    }
    for i in full..n {
        let lr = ls[pr[i] as usize];
        let lg = ls[pg[i] as usize];
        let lb = ls[pb[i] as usize];
        oa[i] = m[0][0] * lr + m[0][1] * lg + m[0][2] * lb;
        org[i] = m[1][0] * lr + m[1][1] * lg + m[1][2] * lb;
        ovy[i] = m[2][0] * lr + m[2][1] * lg + m[2][2] * lb;
    }
}

/// `ls[i] = s * SRGB8_TO_LINEAR_LUT[i] + bias` — the display scale and
/// bias folded into the LUT once per call; per-element `s*lin+bias`
/// order is preserved, so results are bit-identical to applying it in
/// the inner loop.
fn scaled_srgb_lut(s: f32, bias: f32) -> [f32; 256] {
    core::array::from_fn(|i| s * SRGB8_TO_LINEAR_LUT[i] + bias)
}

fn srgb8_dkl_lut_packed(
    src: &[u8],
    ls: &[f32],
    m: &[[f32; 3]; 3],
    oa: &mut [f32],
    org: &mut [f32],
    ovy: &mut [f32],
) {
    archmage::attuned!(
        srgb8_dkl_lut_packed_inner(src, ls, m, oa, org, ovy),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

#[allow(clippy::too_many_arguments)]
fn srgb8_dkl_lut_planes(
    pr: &[u8],
    pg: &[u8],
    pb: &[u8],
    ls: &[f32],
    m: &[[f32; 3]; 3],
    oa: &mut [f32],
    org: &mut [f32],
    ovy: &mut [f32],
) {
    archmage::attuned!(
        srgb8_dkl_lut_planes_inner(pr, pg, pb, ls, m, oa, org, ovy),
        [_v4x(cfg(avx512)), _v3, _neon, _wasm128, _scalar]
    );
}

/// sRGB packed-u8 (RGBRGB…) → DKL planar (A, RG, VY).
///
/// Strided-friendly: source slice is contiguous `RGB` triples,
/// destination planes are row-major contiguous f32 with stride ==
/// width. Caller-owned destination Vecs are sized + filled.
///
/// Branches on `(display.eotf, display.primaries)`:
///
/// - `(Srgb, Bt709)` → fast LUT path (bit-identical to v0.0.1).
/// - Any other combination → per-pixel
///   [`display_byte_to_dkl_scalar`] dispatch.
///
/// `Eotf::Srgb + Primaries::Bt709` — the LUT fast-path gate.
fn srgb_bt709_fast(display: &DisplayModel) -> bool {
    matches!(display.eotf, Eotf::Srgb) && matches!(display.primaries, Primaries::Bt709)
}

pub(crate) fn srgb_to_dkl_planar(
    src: &[u8],
    width: usize,
    height: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let n = width * height;
    debug_assert_eq!(src.len(), n * 3);
    if srgb_bt709_fast(&display) {
        let m = display.primaries.linear_rgb_to_dkl();
        let s = display.y_peak - display.y_black;
        let bias = display.y_black + display.y_refl;
        let ls = scaled_srgb_lut(s, bias);
        out_a.resize(n, 0.0);
        out_rg.resize(n, 0.0);
        out_vy.resize(n, 0.0);
        crate::par::map3_base(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            |base, oa, org, ovy| {
                let len = oa.len();
                srgb8_dkl_lut_packed(&src[3 * base..3 * base + 3 * len], &ls, &m, oa, org, ovy)
            },
        );
        return;
    }
    srgb8_to_dkl_planar_inner(
        n,
        display,
        |i| (src[i * 3], src[i * 3 + 1], src[i * 3 + 2]),
        out_a,
        out_rg,
        out_vy,
    );
}

/// Planar-source variant: `src` is the R plane followed by G then B,
/// each `width × height` bytes (pycvvdp `dim_order="…CHW"` analog).
/// Produces bit-identical DKL planes to [`srgb_to_dkl_planar`] on the
/// equivalent interleaved input — same LUTs, same op order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn srgb_planar_to_dkl_planar(
    src: &[u8],
    width: usize,
    height: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let n = width * height;
    debug_assert_eq!(src.len(), n * 3);
    if srgb_bt709_fast(&display) {
        let m = display.primaries.linear_rgb_to_dkl();
        let s = display.y_peak - display.y_black;
        let bias = display.y_black + display.y_refl;
        let ls = scaled_srgb_lut(s, bias);
        let (pr, rest) = src.split_at(n);
        let (pg, pb) = rest.split_at(n);
        out_a.resize(n, 0.0);
        out_rg.resize(n, 0.0);
        out_vy.resize(n, 0.0);
        crate::par::map3_base(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            |base, oa, org, ovy| {
                let len = oa.len();
                srgb8_dkl_lut_planes(
                    &pr[base..base + len],
                    &pg[base..base + len],
                    &pb[base..base + len],
                    &ls,
                    &m,
                    oa,
                    org,
                    ovy,
                )
            },
        );
        return;
    }
    srgb8_to_dkl_planar_inner(
        n,
        display,
        |i| (src[i], src[n + i], src[2 * n + i]),
        out_a,
        out_rg,
        out_vy,
    );
}

/// Shared sRGB-8 → DKL planar conversion for the non-fast display
/// models (the `Srgb + Bt709` case is handled by the SIMD LUT kernels
/// before this is ever called). `fetch(i)` returns the `(r, g, b)`
/// bytes for output pixel `i`.
fn srgb8_to_dkl_planar_inner(
    n: usize,
    display: DisplayModel,
    fetch: impl Fn(usize) -> (u8, u8, u8) + Sync,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    out_a.resize(n, 0.0);
    out_rg.resize(n, 0.0);
    out_vy.resize(n, 0.0);

    // Dispatch path — honors arbitrary EOTF + primaries. HLG
    // needs per-RGB-triple OOTF, hence the per-pixel call.
    crate::par::map3_base(
        &mut out_a[..n],
        &mut out_rg[..n],
        &mut out_vy[..n],
        |base, oa, org, ovy| {
            for i in 0..oa.len() {
                let (r, g, b) = fetch(base + i);
                let (a, rg, vy) = display_byte_to_dkl_scalar(r, g, b, display);
                oa[i] = a;
                org[i] = rg;
                ovy[i] = vy;
            }
        },
    );
}

/// Display-encoded u16 packed (`RGBRGB…`, `v/65535` normalized) →
/// DKL planar (A, RG, VY). The >8-bit input analog of
/// [`srgb_to_dkl_planar`]; matches pycvvdp `video_source_array`
/// uint16 handling.
pub(crate) fn u16_to_dkl_planar(
    src: &[u16],
    width: usize,
    height: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let n = width * height;
    debug_assert_eq!(src.len(), n * 3);
    display_encoded_to_dkl_planar_inner(
        n,
        display,
        |i| {
            (
                src[i * 3] as f32 / 65535.0,
                src[i * 3 + 1] as f32 / 65535.0,
                src[i * 3 + 2] as f32 / 65535.0,
            )
        },
        out_a,
        out_rg,
        out_vy,
    );
}

/// Planar-u16 variant (`R…G…B…` planes of `width × height` u16).
/// Produces the same DKL planes as [`u16_to_dkl_planar`] on the
/// equivalent interleaved input.
pub(crate) fn u16_planar_to_dkl_planar(
    src: &[u16],
    width: usize,
    height: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let n = width * height;
    debug_assert_eq!(src.len(), n * 3);
    display_encoded_to_dkl_planar_inner(
        n,
        display,
        |i| {
            (
                src[i] as f32 / 65535.0,
                src[n + i] as f32 / 65535.0,
                src[2 * n + i] as f32 / 65535.0,
            )
        },
        out_a,
        out_rg,
        out_vy,
    );
}

/// Display-encoded f32 packed (`RGBRGB…`, values already in the
/// display-encoded domain — `[0,1]` for relative EOTFs, cd/m² for
/// `Eotf::Linear`) → DKL planar. Matches pycvvdp
/// `video_source_array` float32 handling.
pub(crate) fn f32_to_dkl_planar(
    src: &[f32],
    width: usize,
    height: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let n = width * height;
    debug_assert_eq!(src.len(), n * 3);
    display_encoded_to_dkl_planar_inner(
        n,
        display,
        |i| (src[i * 3], src[i * 3 + 1], src[i * 3 + 2]),
        out_a,
        out_rg,
        out_vy,
    );
}

/// Planar-f32 variant (`R…G…B…` planes of `width × height` f32).
pub(crate) fn f32_planar_to_dkl_planar(
    src: &[f32],
    width: usize,
    height: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let n = width * height;
    debug_assert_eq!(src.len(), n * 3);
    display_encoded_to_dkl_planar_inner(
        n,
        display,
        |i| (src[i], src[n + i], src[2 * n + i]),
        out_a,
        out_rg,
        out_vy,
    );
}

/// Shared display-encoded → DKL planar conversion. `fetch(i)` returns
/// the `(r, g, b)` display-encoded values for output pixel `i`. Every
/// pixel routes through [`display_encoded_to_dkl_scalar`] — the HLG
/// OOTF needs the whole triple, so there is no LUT fast path.
fn display_encoded_to_dkl_planar_inner(
    n: usize,
    display: DisplayModel,
    fetch: impl Fn(usize) -> (f32, f32, f32) + Sync,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    out_a.resize(n, 0.0);
    out_rg.resize(n, 0.0);
    out_vy.resize(n, 0.0);

    crate::par::map3_base(
        &mut out_a[..n],
        &mut out_rg[..n],
        &mut out_vy[..n],
        |base, oa, org, ovy| {
            for i in 0..oa.len() {
                let (r, g, b) = fetch(base + i);
                let (a, rg, vy) = display_encoded_to_dkl_scalar(r, g, b, display);
                oa[i] = a;
                org[i] = rg;
                ovy[i] = vy;
            }
        },
    );
}

/// Linear-f32 RGB planes (display-relative `[0, 1]`) → DKL planar
/// (A, RG, VY).
///
/// Each plane has the form `[row0_pixel0, row0_pixel1, ..., row1_pixel0, ...]`
/// where each row is `width` floats and the stride between rows is
/// `padded_width` floats (`padded_width >= width`). When `padded_width
/// == width`, the plane is row-tight; the function handles both.
///
/// Output planes are row-tight (`width × height`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_planes_to_dkl_planar(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    padded_width: usize,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    debug_assert!(padded_width >= width);
    let min_len = if height == 0 {
        0
    } else {
        (height - 1) * padded_width + width
    };
    debug_assert!(r.len() >= min_len);
    debug_assert!(g.len() >= min_len);
    debug_assert!(b.len() >= min_len);
    let n = width * height;
    out_a.resize(n, 0.0);
    out_rg.resize(n, 0.0);
    out_vy.resize(n, 0.0);

    // Linear-planes entry does NOT run an inverse-EOTF (the input is
    // already linear-light). It only applies the display-scaling step
    // and the per-primaries DKL matrix — equivalent to the
    // [`Eotf::Linear`] branch of `display_byte_to_dkl_scalar`. Per
    // upstream `display_model.py:348-349` the `linear` EOTF clips to
    // `[max(0.005, y_black), y_peak]` and then adds `y_refl`. The cvvdp
    // historical contract is "input in display-relative [0, 1] OR in
    // cd/m² when EOTF=Linear" — we preserve both shapes by routing
    // through `display_linear_rgb_to_dkl_scalar`, which itself
    // assumes [0, 1] display-relative (multiplies by `y_peak - y_black`
    // and adds `y_black + y_refl`). Callers passing cd/m² directly are
    // already running in the `Eotf::Linear + y_peak = 1.0` regime and
    // get the same numerics.
    //
    // BT.709 + Srgb-EOTF-implied call stays bit-identical to v0.0.1
    // via the fast-path branch — same matrix, same scalar arithmetic.
    if matches!(display.primaries, Primaries::Bt709) {
        let m = display.primaries.linear_rgb_to_dkl();
        let s = display.y_peak - display.y_black;
        let bias = display.y_black + display.y_refl;
        crate::par::map3_rows(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            width,
            |y0, oa, org, ovy| {
                let rows = oa.len() / width;
                for yl in 0..rows {
                    let src_row = (y0 + yl) * padded_width;
                    let dst_row = yl * width;
                    for x in 0..width {
                        let lin_r = r[src_row + x];
                        let lin_g = g[src_row + x];
                        let lin_b = b[src_row + x];
                        let lr = s * lin_r + bias;
                        let lg = s * lin_g + bias;
                        let lb = s * lin_b + bias;
                        let i = dst_row + x;
                        oa[i] = m[0][0] * lr + m[0][1] * lg + m[0][2] * lb;
                        org[i] = m[1][0] * lr + m[1][1] * lg + m[1][2] * lb;
                        ovy[i] = m[2][0] * lr + m[2][1] * lg + m[2][2] * lb;
                    }
                }
            },
        );
    } else {
        crate::par::map3_rows(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            width,
            |y0, oa, org, ovy| {
                let rows = oa.len() / width;
                for yl in 0..rows {
                    let src_row = (y0 + yl) * padded_width;
                    let dst_row = yl * width;
                    for x in 0..width {
                        let lin_r = r[src_row + x];
                        let lin_g = g[src_row + x];
                        let lin_b = b[src_row + x];
                        let (a, rg, vy) =
                            display_linear_rgb_to_dkl_scalar(lin_r, lin_g, lin_b, display);
                        let i = dst_row + x;
                        oa[i] = a;
                        org[i] = rg;
                        ovy[i] = vy;
                    }
                }
            },
        );
    }
}

/// Convert independently-strided planar linear-RGB (`[R, G, B]`) into
/// contiguous DKL planes without copying source planes.
#[cfg(feature = "zenpsy")]
pub(crate) fn strided_planes_to_dkl_planar(
    planes: crate::incremental::StridedPlanes<'_>,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let width = planes.width();
    let height = planes.height();
    let n = width * height;
    out_a.resize(n, 0.0);
    out_rg.resize(n, 0.0);
    out_vy.resize(n, 0.0);
    if matches!(display.primaries, Primaries::Bt709) {
        let m = display.primaries.linear_rgb_to_dkl();
        let s = display.y_peak - display.y_black;
        let bias = display.y_black + display.y_refl;
        crate::par::map3_rows(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            width,
            |y0, oa, org, ovy| {
                let rows = oa.len() / width;
                for yl in 0..rows {
                    let y = y0 + yl;
                    let r = planes.row(0, y);
                    let g = planes.row(1, y);
                    let b = planes.row(2, y);
                    let dst_row = yl * width;
                    for x in 0..width {
                        let lr = s * r[x] + bias;
                        let lg = s * g[x] + bias;
                        let lb = s * b[x] + bias;
                        let i = dst_row + x;
                        oa[i] = m[0][0] * lr + m[0][1] * lg + m[0][2] * lb;
                        org[i] = m[1][0] * lr + m[1][1] * lg + m[1][2] * lb;
                        ovy[i] = m[2][0] * lr + m[2][1] * lg + m[2][2] * lb;
                    }
                }
            },
        );
    } else {
        crate::par::map3_rows(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            width,
            |y0, oa, org, ovy| {
                let rows = oa.len() / width;
                for yl in 0..rows {
                    let y = y0 + yl;
                    let r = planes.row(0, y);
                    let g = planes.row(1, y);
                    let b = planes.row(2, y);
                    let dst_row = yl * width;
                    for x in 0..width {
                        let (a, rg, vy) =
                            display_linear_rgb_to_dkl_scalar(r[x], g[x], b[x], display);
                        let i = dst_row + x;
                        oa[i] = a;
                        org[i] = rg;
                        ovy[i] = vy;
                    }
                }
            },
        );
    }
}

/// Zero-copy row-wise conversion from an `RGB8_SRGB` `zenpixels::PixelView`
/// (packed, strided, or banded) directly into contiguous DKL planes.
/// Bit-identical to [`srgb_to_dkl_planar`].
#[cfg(feature = "pixels")]
pub(crate) fn srgb_view_to_dkl_planar(
    view: &zenpixels::PixelView<'_>,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) {
    let width = view.width() as usize;
    let height = view.height() as usize;
    let n = width * height;
    out_a.resize(n, 0.0);
    out_rg.resize(n, 0.0);
    out_vy.resize(n, 0.0);
    if srgb_bt709_fast(&display) {
        let m = display.primaries.linear_rgb_to_dkl();
        let s = display.y_peak - display.y_black;
        let bias = display.y_black + display.y_refl;
        let ls = scaled_srgb_lut(s, bias);
        crate::par::map3_rows(
            &mut out_a[..n],
            &mut out_rg[..n],
            &mut out_vy[..n],
            width,
            |y0, oa, org, ovy| {
                let rows = oa.len() / width;
                for yl in 0..rows {
                    let src = view.row((y0 + yl) as u32);
                    let dst = yl * width;
                    srgb8_dkl_lut_packed(
                        &src[..width * 3],
                        &ls,
                        &m,
                        &mut oa[dst..dst + width],
                        &mut org[dst..dst + width],
                        &mut ovy[dst..dst + width],
                    );
                }
            },
        );
        return;
    }
    crate::par::map3_rows(
        &mut out_a[..n],
        &mut out_rg[..n],
        &mut out_vy[..n],
        width,
        |y0, oa, org, ovy| {
            let rows = oa.len() / width;
            for yl in 0..rows {
                let src = view.row((y0 + yl) as u32);
                let dst = yl * width;
                for x in 0..width {
                    let (a, rg, vy) = display_byte_to_dkl_scalar(
                        src[x * 3],
                        src[x * 3 + 1],
                        src[x * 3 + 2],
                        display,
                    );
                    oa[dst + x] = a;
                    org[dst + x] = rg;
                    ovy[dst + x] = vy;
                }
            }
        },
    );
}

/// Convert any `zenpixels::PixelView` row-by-row via `RowPlan` into a single
/// reusable `width * 3` scratch row and immediately transform to DKL planes.
#[cfg(feature = "pixels")]
pub(crate) fn converted_view_to_dkl_planar(
    view: &zenpixels::PixelView<'_>,
    plan: &zenpixels_convert::RowPlan,
    row_buf: &mut Vec<u8>,
    display: DisplayModel,
    out_a: &mut Vec<f32>,
    out_rg: &mut Vec<f32>,
    out_vy: &mut Vec<f32>,
) -> core::result::Result<(), zenpixels_convert::ConvertError> {
    let width = view.width() as usize;
    let height = view.height() as usize;
    let n = width * height;
    let row_bytes = width * 3;
    row_buf.resize(row_bytes, 0);
    out_a.resize(n, 0.0);
    out_rg.resize(n, 0.0);
    out_vy.resize(n, 0.0);
    let fast = srgb_bt709_fast(&display);
    let m = display.primaries.linear_rgb_to_dkl();
    let ls = if fast {
        scaled_srgb_lut(
            display.y_peak - display.y_black,
            display.y_black + display.y_refl,
        )
    } else {
        [0.0; 256]
    };
    for y in 0..height {
        let src_row = view.row(y as u32);
        plan.convert_row(src_row, &mut row_buf[..row_bytes], width as u32)
            .map_err(|e| e.decompose().0)?;
        let dst = y * width;
        if fast {
            srgb8_dkl_lut_packed(
                &row_buf[..row_bytes],
                &ls,
                &m,
                &mut out_a[dst..dst + width],
                &mut out_rg[dst..dst + width],
                &mut out_vy[dst..dst + width],
            );
        } else {
            for x in 0..width {
                let (a, rg, vy) = display_byte_to_dkl_scalar(
                    row_buf[x * 3],
                    row_buf[x * 3 + 1],
                    row_buf[x * 3 + 2],
                    display,
                );
                out_a[dst + x] = a;
                out_rg[dst + x] = rg;
                out_vy[dst + x] = vy;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::{DisplayModel, Eotf, Primaries};

    /// W44 test naming: each test pins ONE upstream parity claim.

    #[test]
    fn srgb_byte_matches_scalar_reference() {
        // Identical pixel data feeding our planar fn should match
        // cvvdp-gpu's host scalar (which is the goldens contract).
        use crate::kernels::color::srgb_byte_to_dkl_scalar;
        let display = DisplayModel::STANDARD_4K;
        let w = 4;
        let h = 4;
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = (i * 7) as u8;
            src[i * 3 + 1] = (i * 11) as u8;
            src[i * 3 + 2] = (i * 13) as u8;
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        srgb_to_dkl_planar(&src, w, h, display, &mut a, &mut rg, &mut vy);
        for i in 0..w * h {
            let (ea, erg, evy) = srgb_byte_to_dkl_scalar(
                src[i * 3],
                src[i * 3 + 1],
                src[i * 3 + 2],
                display.y_peak,
                display.y_black,
                display.y_refl,
            );
            assert!((a[i] - ea).abs() < 1e-6);
            assert!((rg[i] - erg).abs() < 1e-6);
            assert!((vy[i] - evy).abs() < 1e-6);
        }
    }

    #[test]
    fn linear_planes_strided_equals_tight() {
        // padded_width > width path must produce same output as
        // tight planes when only the in-bounds pixels are the same.
        let display = DisplayModel::STANDARD_4K;
        let w = 5;
        let h = 3;
        let stride = 8;
        let mut r_tight = vec![0.0f32; w * h];
        let mut g_tight = vec![0.0f32; w * h];
        let mut b_tight = vec![0.0f32; w * h];
        for i in 0..w * h {
            r_tight[i] = (i as f32) * 0.01;
            g_tight[i] = (i as f32) * 0.02;
            b_tight[i] = (i as f32) * 0.005;
        }
        let mut r_pad = vec![999.0f32; stride * h];
        let mut g_pad = vec![999.0f32; stride * h];
        let mut b_pad = vec![999.0f32; stride * h];
        for y in 0..h {
            for x in 0..w {
                r_pad[y * stride + x] = r_tight[y * w + x];
                g_pad[y * stride + x] = g_tight[y * w + x];
                b_pad[y * stride + x] = b_tight[y * w + x];
            }
        }
        let mut a_t = vec![];
        let mut rg_t = vec![];
        let mut vy_t = vec![];
        linear_planes_to_dkl_planar(
            &r_tight, &g_tight, &b_tight, w, h, w, display, &mut a_t, &mut rg_t, &mut vy_t,
        );
        let mut a_p = vec![];
        let mut rg_p = vec![];
        let mut vy_p = vec![];
        linear_planes_to_dkl_planar(
            &r_pad, &g_pad, &b_pad, w, h, stride, display, &mut a_p, &mut rg_p, &mut vy_p,
        );
        for i in 0..w * h {
            assert!((a_t[i] - a_p[i]).abs() < 1e-6);
            assert!((rg_t[i] - rg_p[i]).abs() < 1e-6);
            assert!((vy_t[i] - vy_p[i]).abs() < 1e-6);
        }
    }

    /// Fast-path BT.709+Srgb must produce BIT-IDENTICAL output to
    /// the per-pixel `display_byte_to_dkl_scalar` dispatch path on
    /// the STANDARD_4K display. This pins our v0.0.1 numerical
    /// contract against any future re-routing through the dispatch
    /// helper.
    #[test]
    fn fast_path_matches_dispatch_on_standard_4k() {
        use crate::kernels::color::display_byte_to_dkl_scalar;
        let display = DisplayModel::STANDARD_4K;
        let w = 8;
        let h = 8;
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = (i * 31).wrapping_mul(7) as u8;
            src[i * 3 + 1] = (i * 37).wrapping_mul(11) as u8;
            src[i * 3 + 2] = (i * 41).wrapping_mul(13) as u8;
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        srgb_to_dkl_planar(&src, w, h, display, &mut a, &mut rg, &mut vy);
        for i in 0..w * h {
            let (ea, erg, evy) =
                display_byte_to_dkl_scalar(src[i * 3], src[i * 3 + 1], src[i * 3 + 2], display);
            // Bit-identical: the fast path uses the exact same
            // matrix Primaries::Bt709 returns.
            assert_eq!(a[i].to_bits(), ea.to_bits(), "A mismatch at i={i}");
            assert_eq!(rg[i].to_bits(), erg.to_bits(), "RG mismatch at i={i}");
            assert_eq!(vy[i].to_bits(), evy.to_bits(), "VY mismatch at i={i}");
        }
    }

    /// PQ EOTF + BT.2020 primaries (e.g. `standard_hdr_pq` preset)
    /// must use the dispatch path. Verifies the dispatch produces
    /// per-pixel output that matches `display_byte_to_dkl_scalar`.
    #[test]
    fn dispatch_path_matches_scalar_for_pq_bt2020() {
        use crate::kernels::color::display_byte_to_dkl_scalar;
        let display = DisplayModel {
            y_peak: 1500.0,
            y_black: 0.0015,
            y_refl: 10.0_f32 / core::f32::consts::PI * 0.005,
            eotf: Eotf::Pq,
            primaries: Primaries::Bt2020,
            e_ambient_lux: 10.0,
            k_refl: 0.005,
        };
        let w = 4;
        let h = 4;
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = (i * 17) as u8;
            src[i * 3 + 1] = (i * 23) as u8;
            src[i * 3 + 2] = (i * 29) as u8;
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        srgb_to_dkl_planar(&src, w, h, display, &mut a, &mut rg, &mut vy);
        for i in 0..w * h {
            let (ea, erg, evy) =
                display_byte_to_dkl_scalar(src[i * 3], src[i * 3 + 1], src[i * 3 + 2], display);
            assert!(
                (a[i] - ea).abs() < 1e-4,
                "A mismatch at i={i}: {} vs {}",
                a[i],
                ea
            );
            assert!((rg[i] - erg).abs() < 1e-4, "RG mismatch at i={i}");
            assert!((vy[i] - evy).abs() < 1e-4, "VY mismatch at i={i}");
        }
    }

    /// HLG EOTF + BT.2020 primaries (e.g. `standard_hdr_hlg` preset).
    /// HLG needs the per-RGB-triple OOTF so this exercises that
    /// branch end-to-end through the planar entry point.
    #[test]
    fn dispatch_path_matches_scalar_for_hlg_bt2020() {
        use crate::kernels::color::display_byte_to_dkl_scalar;
        let display = DisplayModel {
            y_peak: 1500.0,
            y_black: 0.0015,
            y_refl: 10.0_f32 / core::f32::consts::PI * 0.005,
            eotf: Eotf::Hlg,
            primaries: Primaries::Bt2020,
            e_ambient_lux: 10.0,
            k_refl: 0.005,
        };
        let w = 4;
        let h = 4;
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = (i * 17) as u8;
            src[i * 3 + 1] = (i * 23) as u8;
            src[i * 3 + 2] = (i * 29) as u8;
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        srgb_to_dkl_planar(&src, w, h, display, &mut a, &mut rg, &mut vy);
        for i in 0..w * h {
            let (ea, erg, evy) =
                display_byte_to_dkl_scalar(src[i * 3], src[i * 3 + 1], src[i * 3 + 2], display);
            assert!((a[i] - ea).abs() < 1e-3, "A mismatch at i={i}");
            assert!((rg[i] - erg).abs() < 1e-3, "RG mismatch at i={i}");
            assert!((vy[i] - evy).abs() < 1e-3, "VY mismatch at i={i}");
        }
    }

    /// BT.709 + non-Srgb EOTF (e.g. Gamma(2.2) for Adobe RGB) must
    /// take the dispatch path because the fast path is sRGB-only.
    /// Verifies dispatch correctness for the non-LUT EOTF.
    #[test]
    fn dispatch_path_matches_scalar_for_gamma_bt709() {
        use crate::kernels::color::display_byte_to_dkl_scalar;
        let display = DisplayModel {
            y_peak: 200.0,
            y_black: 0.2,
            y_refl: 0.397_887_36,
            eotf: Eotf::Gamma(2.2),
            primaries: Primaries::Bt709,
            e_ambient_lux: 250.0,
            k_refl: 0.005,
        };
        let w = 4;
        let h = 4;
        let mut src = vec![0u8; w * h * 3];
        for i in 0..w * h {
            src[i * 3] = (i * 17) as u8;
            src[i * 3 + 1] = (i * 23) as u8;
            src[i * 3 + 2] = (i * 29) as u8;
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        srgb_to_dkl_planar(&src, w, h, display, &mut a, &mut rg, &mut vy);
        for i in 0..w * h {
            let (ea, erg, evy) =
                display_byte_to_dkl_scalar(src[i * 3], src[i * 3 + 1], src[i * 3 + 2], display);
            assert!((a[i] - ea).abs() < 1e-5, "A mismatch at i={i}");
            assert!((rg[i] - erg).abs() < 1e-5, "RG mismatch at i={i}");
            assert!((vy[i] - evy).abs() < 1e-5, "VY mismatch at i={i}");
        }
    }

    /// Linear planes with BT.2020 primaries (e.g. HDR EXR input).
    /// `linear_planes_to_dkl_planar` must route through the
    /// non-Bt709 branch and apply the BT.2020 matrix.
    #[test]
    fn linear_planes_dispatch_for_bt2020() {
        let display = DisplayModel {
            y_peak: 1500.0,
            y_black: 0.0015,
            y_refl: 10.0_f32 / core::f32::consts::PI * 0.005,
            eotf: Eotf::Linear,
            primaries: Primaries::Bt2020,
            e_ambient_lux: 10.0,
            k_refl: 0.005,
        };
        let w = 4;
        let h = 4;
        let mut r = vec![0.0f32; w * h];
        let mut g = vec![0.0f32; w * h];
        let mut b = vec![0.0f32; w * h];
        for i in 0..w * h {
            r[i] = ((i as f32) * 0.03).min(0.95);
            g[i] = ((i as f32) * 0.05).min(0.95);
            b[i] = ((i as f32) * 0.07).min(0.95);
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        linear_planes_to_dkl_planar(&r, &g, &b, w, h, w, display, &mut a, &mut rg, &mut vy);
        // BT.2020 matrix produces NOTICEABLY different chroma values
        // than BT.709 for the same primary-saturated input.
        use crate::kernels::color::display_linear_rgb_to_dkl_scalar;
        for i in 0..w * h {
            let (ea, erg, evy) = display_linear_rgb_to_dkl_scalar(r[i], g[i], b[i], display);
            assert!((a[i] - ea).abs() < 1e-4, "A mismatch at i={i}");
            assert!((rg[i] - erg).abs() < 1e-4, "RG mismatch at i={i}");
            assert!((vy[i] - evy).abs() < 1e-4, "VY mismatch at i={i}");
        }
    }

    /// BT.709 STANDARD_4K linear-planes path: bit-identical to the
    /// historical fast-path numerics. Pinned via to_bits() so any
    /// future refactor of the BT.709 branch must preserve f32.
    #[test]
    fn linear_planes_fast_path_bit_identical_for_standard_4k() {
        let display = DisplayModel::STANDARD_4K;
        let w = 6;
        let h = 4;
        let mut r = vec![0.0f32; w * h];
        let mut g = vec![0.0f32; w * h];
        let mut b = vec![0.0f32; w * h];
        for i in 0..w * h {
            r[i] = (i as f32) * 0.013;
            g[i] = (i as f32) * 0.017;
            b[i] = (i as f32) * 0.019;
        }
        let mut a = vec![];
        let mut rg = vec![];
        let mut vy = vec![];
        linear_planes_to_dkl_planar(&r, &g, &b, w, h, w, display, &mut a, &mut rg, &mut vy);
        // Recompute via the historical inline arithmetic.
        use crate::params::SRGB_LINEAR_TO_DKL as M;
        let s = display.y_peak - display.y_black;
        let bias = display.y_black + display.y_refl;
        for i in 0..w * h {
            let lr = s * r[i] + bias;
            let lg = s * g[i] + bias;
            let lb = s * b[i] + bias;
            let ea = M[0][0] * lr + M[0][1] * lg + M[0][2] * lb;
            let erg = M[1][0] * lr + M[1][1] * lg + M[1][2] * lb;
            let evy = M[2][0] * lr + M[2][1] * lg + M[2][2] * lb;
            assert_eq!(a[i].to_bits(), ea.to_bits(), "A at {i}");
            assert_eq!(rg[i].to_bits(), erg.to_bits(), "RG at {i}");
            assert_eq!(vy[i].to_bits(), evy.to_bits(), "VY at {i}");
        }
    }
}
