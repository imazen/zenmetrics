//! Public `Cvvdp` scorer + the end-to-end pipeline orchestration.
//!
//! Mirrors `crate::host_scalar::predict_jod_still_3ch_capped`
//! algorithmically — the host-scalar path IS the f32-precision
//! reference the GPU pipeline is validated against. We re-use cvvdp-gpu's
//! constants and per-pixel masking/CSF helpers verbatim. The CPU-port
//! contribution is structural: persistent scratch + diffmap output +
//! optional rayon outer parallelism.

use alloc::vec::Vec;

use crate::color::{
    f32_to_dkl_planar, linear_planes_to_dkl_planar, srgb_to_dkl_planar, u16_to_dkl_planar,
};
use crate::diffmap::{DiffmapAccum, accumulate_band_diffmap, finalize_diffmap};
use crate::pool::{
    BASEBAND_W, BETA_BAND, BETA_CH, BETA_SPATIAL, IMAGE_INT, PER_CH_W,
    do_pooling_and_jod_still_3ch, lp_norm_mean3,
};
use crate::pyramid::{WeberPyramid, WeberPyramidCache, band_frequencies};
// BandWorkspace is used by the strip-walk closures below (pipeline.rs ~1849,
// ~1989) which are compiled under some feature configs but not others, so the
// import is conditionally unused — keep it and allow the per-config dead import.
#[allow(unused_imports)]
use crate::scratch::{BandWorkspace, Scratch, StripBandWorkspace};
use crate::strip::{LpNormAccumulator, mode_b_halo_at_level};
use crate::{CvvdpParams, DisplayGeometry, Error, Result};

use crate::kernels::csf::{
    CSF_BASEBAND_RHO, CsfChannel, LOG_L_BKG_AXIS, N_L_BKG, SENSITIVITY_CORRECTION_DB,
    precompute_logs_row,
};
use crate::kernels::masking::{CH_GAIN, D_MAX, MASK_C, MASK_P, MASK_Q, PU_PADSIZE, XCM_3X3};
use crate::simd_pyramid::gaussian_blur_sigma3_simd;
use zenmetrics_math::safe_pow_with_offset_into;

use crate::masking::mult_mutual_band_into;

/// Sensitivity correction in log10 space, premultiplied so we can
/// add to `log_s` before the `10^x` step (matches the GPU 3ch fused
/// kernel's `log_correction` constant).
const LOG_SENSITIVITY_CORRECTION: f32 = SENSITIVITY_CORRECTION_DB / 20.0;
/// `1.0 / (LOG_L_BKG_AXIS[N-1] - LOG_L_BKG_AXIS[0]) * (N - 1)` = 31 /
/// 6.30103 ≈ 4.919830570... The CSF L_bkg axis is uniform in log10
/// space.
const CSF_L_BKG_INV_STEP: f32 = 4.919_830_6;
const CSF_L_BKG_AXIS_MIN: f32 = -2.301_03;
const CSF_L_BKG_MAX_IDX: f32 = 30.999_999;

/// Per-pixel CSF apply via a precomputed `logs_row[N_L_BKG]`.
///
/// Replicates `csf_apply_3ch_kernel`'s per-pixel arithmetic
/// (uniform-axis bracket index from `(log_l - min) / step`, linear
/// interp into the row, add the constant correction in log space,
/// then `exp(log_s · ln 10)`). The rho-axis interp has already been
/// folded into `logs_row` by `precompute_logs_row`, so the inner
/// loop here has NO binary searches and the whole CSF evaluation
/// reduces to 2 indexed reads + a linear combine + a single
/// `f32::exp` per pixel per channel.
#[cfg(test)]
#[inline]
fn apply_csf_row_per_pixel(log_l: f32, logs_row: &[f32; N_L_BKG]) -> f32 {
    let off_raw = (log_l - CSF_L_BKG_AXIS_MIN) * CSF_L_BKG_INV_STEP;
    let off_lo = off_raw.clamp(0.0, CSF_L_BKG_MAX_IDX);
    let lo_idx_f = off_lo.floor();
    let frac = off_lo - lo_idx_f;
    let lo_idx = lo_idx_f as usize;
    let hi_idx = lo_idx + 1;
    let lo = logs_row[lo_idx];
    let hi = logs_row[hi_idx];
    let log_s_raw = lo + frac * (hi - lo);
    let log_s = log_s_raw + LOG_SENSITIVITY_CORRECTION;
    // exp(log_s * ln 10) == 10^log_s
    (log_s * core::f32::consts::LN_10).exp()
}

/// Tile-local sensitivity evaluation; no band-sized scratch or extra allocation.
/// The multiply order is the scalar pipeline's `sample * (band_mul*s) * gain`.
/// Fused kernel: all 3 channels share `log_l`'s bracket computation and the
/// `(v * bm) * gain` apply runs in the same pass — bit-identical output.
fn apply_csf_pairs(
    log_l: &[f32],
    rows: [&[f32; N_L_BKG]; 3],
    reference: [&[f32]; 3],
    distorted: [&[f32]; 3],
    r_out: [&mut [f32]; 3],
    t_out: [&mut [f32]; 3],
    band_mul: f32,
) {
    zenmetrics_math::gather_lerp_exp3_apply_into(
        log_l,
        rows.map(|r| &r[..]),
        CSF_L_BKG_AXIS_MIN,
        CSF_L_BKG_INV_STEP,
        CSF_L_BKG_MAX_IDX,
        LOG_SENSITIVITY_CORRECTION,
        core::f32::consts::LN_10,
        band_mul,
        CH_GAIN,
        reference,
        distorted,
        r_out,
        t_out,
    );
}

/// Baseband differences consume sensitivities immediately in the stack tile.
fn apply_csf_diffs(
    log_l: &[f32],
    rows: [&[f32; N_L_BKG]; 3],
    reference: [&[f32]; 3],
    distorted: [&[f32]; 3],
    out: [&mut [f32]; 3],
) {
    const TILE: usize = 256;
    let mut sensitivity = [0.0_f32; TILE];
    for (((row, r), t), o) in rows.into_iter().zip(reference).zip(distorted).zip(out) {
        assert_eq!(o.len(), log_l.len());
        for start in (0..log_l.len()).step_by(TILE) {
            let end = (start + TILE).min(log_l.len());
            zenmetrics_math::gather_lerp_exp_into(
                &log_l[start..end],
                row,
                CSF_L_BKG_AXIS_MIN,
                CSF_L_BKG_INV_STEP,
                CSF_L_BKG_MAX_IDX,
                LOG_SENSITIVITY_CORRECTION,
                core::f32::consts::LN_10,
                &mut sensitivity[..end - start],
            );
            for (j, &sens) in sensitivity[..end - start].iter().enumerate() {
                let i = start + j;
                o[i] = (t[i] - r[i]).abs() * sens;
            }
        }
    }
}

/// CPU scorer for cvvdp still-image JOD.
///
/// Construct once for a given `(width, height)`, then call `score`
/// (or `warm_reference` + `score_with_warm_ref` for buttloop reuse).
///
/// Internally holds:
///
/// - Persistent scratch buffers sized to the image so per-call
///   allocations are minimal.
/// - The cached warm-reference state when `warm_reference()` was
///   invoked.
///
/// All API functions are `&mut self` because the scratch is mutated;
/// concurrent scoring of different images requires one `Cvvdp` per
/// thread. Rayon-style outer parallelism wraps `Cvvdp::new` per
/// thread, not per call.
pub struct Cvvdp {
    width: usize,
    height: usize,
    params: CvvdpParams,
    ppd: f32,
    scratch: Scratch,
    /// `true` after a successful `warm_reference` call until the next
    /// cold `score*` call clears the cache. The cached DKL planes
    /// live in `scratch.ref_a/ref_rg/ref_vy` and the cached weber
    /// pyramid in `scratch.weber_ref` — the boolean just gates
    /// `score_with_warm_ref*` against using stale or never-populated
    /// scratch slots. Phase 9.YA: replaces the prior
    /// `warm: Option<ReferenceState>` which double-allocated 480 MB
    /// of DKL planes at 40 MP per `warm_reference` call.
    warm_active: bool,
    /// Phase 9.Z.B (#124): when `Some(h_body)`, the band-fold's spatial
    /// Minkowski pool partitions each band's `d` array into row-strips
    /// of `(h_body >> k).max(1)` rows and accumulates `Σ safe_pow_lp`
    /// across strips. Bit-identical to single-pass `lp_norm_mean`
    /// because spatial Minkowski is associative under row-order
    /// dispatch (see `crate::strip::LpNormAccumulator` doc). Mirrors
    /// the GPU's shipped pool-stage K_SPLIT walker (Phase 3 Approach B
    /// incremental landing, see `cvvdp-gpu/docs/STRIP_PROCESSING.md`).
    ///
    /// Memory impact in this incremental landing: ZERO. Like the GPU
    /// today, only the pool stage iterates in strips; the full
    /// weber pyramid + d_scratch + bands_ref + bands_dis remain
    /// full-image-sized. The pool stage is a tiny fraction of the
    /// working set. This landing proves the walker is correct
    /// end-to-end (strip accumulator associativity + per-strip
    /// iteration + counter visibility). The per-strip pyramid kernels
    /// are gated on a future chunk — same status as the GPU.
    strip_h_body: core::cell::Cell<Option<u32>>,
    /// Counts the number of strip iterations dispatched in the most
    /// recent strip-mode `score*` call. Visible via
    /// [`Self::strip_dispatch_counter`]. Tests assert N >= 2 strip
    /// iterations at sizes large enough to actually partition. Reset
    /// to 0 at the start of each strip-mode call.
    strip_dispatch_counter: core::sync::atomic::AtomicU32,
    /// When set, indicates `self.scratch` was allocated via
    /// [`Scratch::new_strip`] at this `h_body`. Subsequent strip calls
    /// at the same h_body reuse the existing strip-shape scratch; calls
    /// at a different h_body force a re-allocation (rare in practice —
    /// h_body is typically fixed per Cvvdp instance lifetime).
    ///
    /// `None` means `self.scratch` is the full-image `Scratch::new`
    /// allocation (the default for Full-mode `score()` callers).
    /// Phase 9.Z.F Path A.
    strip_scratch_h_body: Option<u32>,
    /// The display geometry `ppd` was derived from (recorded for the
    /// generic surface's identity and re-planning).
    geometry: DisplayGeometry,
}

impl Cvvdp {
    /// Create a new scorer for `width × height` images using the
    /// given parameter bundle. PPD is derived from the parameter
    /// bundle's display geometry (defaults to `STANDARD_4K`).
    pub fn new(width: u32, height: u32, params: CvvdpParams) -> Result<Self> {
        Self::with_geometry(width, height, params, DisplayGeometry::STANDARD_4K)
    }

    /// Same as `new` but with an explicit display geometry. Use this
    /// to score images that have a known on-screen size + viewing
    /// distance different from the cvvdp default.
    pub fn with_geometry(
        width: u32,
        height: u32,
        params: CvvdpParams,
        geometry: DisplayGeometry,
    ) -> Result<Self> {
        if width < 8 || height < 8 {
            return Err(Error::InvalidImageSize { width, height });
        }
        let w = width as usize;
        let h = height as usize;
        let ppd = geometry.pixels_per_degree();
        // Pre-compute n_levels so Scratch can pre-allocate every
        // per-level weber pyramid Vec<f32>. Phase 9.YA Part 2.
        let n_levels = band_frequencies(ppd, w, h).len();
        Ok(Self {
            width: w,
            height: h,
            params,
            ppd,
            scratch: Scratch::new(w, h, n_levels),
            warm_active: false,
            strip_h_body: core::cell::Cell::new(None),
            strip_dispatch_counter: core::sync::atomic::AtomicU32::new(0),
            strip_scratch_h_body: None,
            geometry,
        })
    }

    /// Create a streaming video scorer — `width × height` sRGB-8
    /// frames at `frames_per_second` Hz under `params` + `geometry`.
    /// Equivalent to [`crate::VideoScorer::new`]; see `docs/VIDEO.md`.
    ///
    /// # Errors
    ///
    /// As [`crate::VideoScorer::new`].
    pub fn video(
        width: u32,
        height: u32,
        frames_per_second: f32,
        params: CvvdpParams,
        geometry: DisplayGeometry,
    ) -> Result<crate::VideoScorer> {
        crate::VideoScorer::new(width, height, frames_per_second, params, geometry)
    }

    /// [`video`](Self::video) with an explicit frame
    /// [`crate::FrameLayout`] — the analog of pycvvdp's `dim_order`.
    ///
    /// # Errors
    ///
    /// As [`crate::VideoScorer::new`].
    pub fn video_with_layout(
        width: u32,
        height: u32,
        frames_per_second: f32,
        params: CvvdpParams,
        geometry: DisplayGeometry,
        layout: crate::FrameLayout,
    ) -> Result<crate::VideoScorer> {
        crate::VideoScorer::with_layout(width, height, frames_per_second, params, geometry, layout)
    }

    /// [`video`](Self::video) with the full
    /// [`crate::VideoScorerOptions`] bundle (layout, temporal
    /// padding, transient `temp_filter` variant, `low_memory` u8
    /// window).
    ///
    /// # Errors
    ///
    /// As [`crate::VideoScorer::new`].
    pub fn video_with_options(
        width: u32,
        height: u32,
        frames_per_second: f32,
        params: CvvdpParams,
        geometry: DisplayGeometry,
        options: crate::VideoScorerOptions,
    ) -> Result<crate::VideoScorer> {
        crate::VideoScorer::with_options(
            width,
            height,
            frames_per_second,
            params,
            geometry,
            options,
        )
    }

    /// Construct a scorer configured for strip mode at a given
    /// `h_body`. Pre-allocates the scratch in strip shape (saving
    /// ~80% of the persistent weber pyramid + cache footprint at
    /// shallow levels), so callers that exclusively use `score_strip`
    /// avoid the peak heap of an intermediate `Scratch::new` allocation.
    ///
    /// Use this constructor when `score_strip` is the only entry point
    /// you intend to call. Calling `score()` Full-mode is still permitted
    /// but will be slower at shallow levels (full-image weber bands will
    /// need to be built into strip-shape buffers, triggering capacity
    /// growth back to full image — at which point Full-mode score()
    /// behaves like the standard `new()`-allocated path).
    ///
    /// **Phase 9.Z.F Path A.** Wires `Scratch::new_strip` directly into
    /// the constructor so peak heap during `score_strip` is bounded by
    /// the strip-shape allocator's footprint (~1.7 GB target at 16 MP,
    /// down from 3.66 GB).
    pub fn new_strip(width: u32, height: u32, params: CvvdpParams, h_body: u32) -> Result<Self> {
        if !crate::strip::is_valid_strip_h_body(h_body) {
            return Err(Error::InvalidImageSize {
                width: h_body,
                height: 0,
            });
        }
        if width < 8 || height < 8 {
            return Err(Error::InvalidImageSize { width, height });
        }
        let w = width as usize;
        let h = height as usize;
        let geometry = DisplayGeometry::STANDARD_4K;
        let ppd = geometry.pixels_per_degree();
        let n_levels = band_frequencies(ppd, w, h).len();
        Ok(Self {
            width: w,
            height: h,
            params,
            ppd,
            scratch: Scratch::new_strip(w, h, n_levels, h_body),
            warm_active: false,
            strip_h_body: core::cell::Cell::new(None),
            strip_dispatch_counter: core::sync::atomic::AtomicU32::new(0),
            strip_scratch_h_body: Some(h_body),
            geometry,
        })
    }

    /// Image width.
    pub fn width(&self) -> u32 {
        self.width as u32
    }

    /// Image height.
    pub fn height(&self) -> u32 {
        self.height as u32
    }

    /// Configured pixels-per-degree.
    pub fn pixels_per_degree(&self) -> f32 {
        self.ppd
    }

    /// One-shot score: sRGB-byte REF + DIST, returns JOD ∈ `[0, 10]`.
    pub fn score(&mut self, ref_srgb: &[u8], dist_srgb: &[u8]) -> Result<f32> {
        self.check_srgb(ref_srgb)?;
        self.check_srgb(dist_srgb)?;
        self.warm_active = false;
        // Byte-identical inputs are definitionally zero-difference —
        // short-circuit before the pipeline so no floating-point path
        // (however deep) can turn "no difference" into a non-finite
        // score. See docs/NAN_ON_IDENTICAL_INPUT.md.
        if ref_srgb == dist_srgb {
            return Ok(10.0);
        }
        // Convert both sides to DKL planar.
        let display = self.params.display;
        // SAFETY: split-borrow Scratch fields via separate &mut. Done
        // by passing field refs through helpers so we don't alias.
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        srgb_to_dkl_planar(ref_srgb, self.width, self.height, display, ra, rrg, rvy);
        srgb_to_dkl_planar(dist_srgb, self.width, self.height, display, da, drg, dvy);
        let (jod, _) = self.score_internal(false)?;
        Ok(jod)
    }

    /// One-shot score with per-pixel diffmap. `diffmap_out` is
    /// resized to `width × height` (row-major). See [`crate::diffmap`].
    pub fn score_with_diffmap(
        &mut self,
        ref_srgb: &[u8],
        dist_srgb: &[u8],
        diffmap_out: &mut Vec<f32>,
    ) -> Result<f32> {
        self.check_srgb(ref_srgb)?;
        self.check_srgb(dist_srgb)?;
        self.warm_active = false;
        // Byte-identical inputs are definitionally zero-difference —
        // short-circuit before the pipeline. See "score" above and
        // docs/NAN_ON_IDENTICAL_INPUT.md.
        if ref_srgb == dist_srgb {
            diffmap_out.clear();
            diffmap_out.resize(self.width * self.height, 0.0);
            return Ok(10.0);
        }
        let display = self.params.display;
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        srgb_to_dkl_planar(ref_srgb, self.width, self.height, display, ra, rrg, rvy);
        srgb_to_dkl_planar(dist_srgb, self.width, self.height, display, da, drg, dvy);
        let (jod, diff) = self.score_internal(true)?;
        let dmap = diff.expect("with_diffmap=true returns Some");
        *diffmap_out = dmap;
        Ok(jod)
    }

    /// One-shot score returning the diffmap as an owned
    /// [`crate::diffmap::CvvdpDiffmap`] (a
    /// [`zenmetrics_abstractions::Evaluation`]). Prefer this over
    /// [`Self::score_with_diffmap`] when the caller wants the
    /// polymorphic map type.
    pub fn score_and_diffmap(
        &mut self,
        ref_srgb: &[u8],
        dist_srgb: &[u8],
    ) -> Result<(f32, crate::diffmap::CvvdpDiffmap)> {
        let mut map = Vec::new();
        let jod = self.score_with_diffmap(ref_srgb, dist_srgb, &mut map)?;
        Ok((jod, self.za_diffmap(map, jod)))
    }

    /// One-shot score: display-encoded u16 REF + DIST (interleaved
    /// `RGBRGB…`, `v/65535` normalized), returns JOD ∈ `[0, 10]`.
    ///
    /// The >8-bit input analog of [`Cvvdp::score`] — for 10/12-bit
    /// content left-justified in u16 (e.g. PQ10 = `code << 6`) the
    /// low bits contribute real precision; matches pycvvdp
    /// `video_source_array` uint16 handling. Interpreted under the
    /// configured display's EOTF + primaries (e.g.
    /// `standard_hdr_pq` for HDR10 content).
    pub fn score_u16(&mut self, ref_u16: &[u16], dist_u16: &[u16]) -> Result<f32> {
        self.check_buf_len(ref_u16)?;
        self.check_buf_len(dist_u16)?;
        self.warm_active = false;
        if ref_u16 == dist_u16 {
            return Ok(10.0);
        }
        let display = self.params.display;
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        u16_to_dkl_planar(ref_u16, self.width, self.height, display, ra, rrg, rvy);
        u16_to_dkl_planar(dist_u16, self.width, self.height, display, da, drg, dvy);
        let (jod, _) = self.score_internal(false)?;
        Ok(jod)
    }

    /// One-shot score: display-encoded f32 REF + DIST (interleaved
    /// `RGBRGB…`), returns JOD ∈ `[0, 10]`.
    ///
    /// Values are display-encoded code values — `[0,1]` for relative
    /// EOTFs (sRGB, PQ, HLG, gamma, BT.1886), cd/m² for
    /// `Eotf::Linear` — matching pycvvdp `video_source_array`
    /// float32 handling. For already-linear-light planes use
    /// [`Cvvdp::score_from_linear_planes`].
    pub fn score_f32(&mut self, ref_f32: &[f32], dist_f32: &[f32]) -> Result<f32> {
        self.check_buf_len(ref_f32)?;
        self.check_buf_len(dist_f32)?;
        self.warm_active = false;
        if ref_f32 == dist_f32 {
            return Ok(10.0);
        }
        let display = self.params.display;
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        f32_to_dkl_planar(ref_f32, self.width, self.height, display, ra, rrg, rvy);
        f32_to_dkl_planar(dist_f32, self.width, self.height, display, da, drg, dvy);
        let (jod, _) = self.score_internal(false)?;
        Ok(jod)
    }

    /// Cache the reference's DKL planes + Weber pyramid so subsequent
    /// `score_with_warm_ref` calls skip the half of the pipeline that
    /// only depends on the reference.
    ///
    /// Phase 9.YA: reuses persistent `scratch.ref_*` planes (allocated
    /// once in `Cvvdp::new`) and `scratch.weber_ref` slots (capacity
    /// persists across calls) so this is now allocation-free after the
    /// first warm_reference call. Saves 480 MB / call at 40 MP.
    ///
    /// **Phase 9.Z.F Path A**: when the scorer was constructed via
    /// `Cvvdp::new_strip` (i.e., `strip_scratch_h_body.is_some()`),
    /// this caches the ref gauss pyramid (full-image, ~85 MB per
    /// channel at 16 MP) instead of the weber pyramid (300+ MB per
    /// channel at shallow levels). The cached ref gauss is then read
    /// by `score_with_warm_ref_strip` for per-strip weber computation.
    /// In strip mode, this saves ~600 MB at 16 MP vs the weber-cache
    /// path. The DKL planes are also dropped post-build (~384 MB win).
    pub fn warm_reference(&mut self, ref_srgb: &[u8]) -> Result<()> {
        self.check_srgb(ref_srgb)?;
        let display = self.params.display;
        let w = self.width;
        let h = self.height;
        let n_levels = band_frequencies(self.ppd, w, h).len();

        if self.strip_scratch_h_body.is_some() {
            // Strip-mode warm: cache only the gauss pyramids (not weber).
            // The strip dispatcher in `score_with_warm_ref_strip` will
            // compute per-strip weber bands on-the-fly from the cached
            // gauss + dist's freshly built gauss.

            // 1. Fill scratch.ref_a/ref_rg/ref_vy.
            let (ra, rrg, rvy, _, _, _) = scratch_dkl_planes(&mut self.scratch);
            srgb_to_dkl_planar(ref_srgb, w, h, display, ra, rrg, rvy);

            // 2. Build ref-side gauss pyramids (img + l_bkg for cache[0],
            //    img only for cache[1] and cache[2]). Share one
            //    PyramidScratch to avoid per-cache vscratch bloat.
            let mut shared_pyr_scratch = crate::pyramid::PyramidScratch::default();
            let Scratch {
                ref_a,
                ref_rg,
                ref_vy,
                weber_cache_ref,
                ..
            } = &mut self.scratch;
            build_gauss_pyramid_into(
                ref_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[0].gauss_img,
            );
            build_gauss_pyramid_into(
                ref_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[0].gauss_l,
            );
            ref_a.clear();
            ref_a.shrink_to_fit();
            build_gauss_pyramid_into(
                ref_rg,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[1].gauss_img,
            );
            ref_rg.clear();
            ref_rg.shrink_to_fit();
            build_gauss_pyramid_into(
                ref_vy,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[2].gauss_img,
            );
            ref_vy.clear();
            ref_vy.shrink_to_fit();
            // shared_pyr_scratch drops here, freeing the vscratch (32 MB at 16 MP).
            drop(shared_pyr_scratch);

            // 3. DKL planes already dropped inline above.

            // 4. Drop unused gauss_l buffers (cache[1/2] and cache[0]'s level 0).
            for c in 1..3 {
                for level in self.scratch.weber_cache_ref[c].gauss_l.iter_mut() {
                    level.data.clear();
                    level.data.shrink_to_fit();
                }
            }
            if !self.scratch.weber_cache_ref[0].gauss_l.is_empty() {
                let level = &mut self.scratch.weber_cache_ref[0].gauss_l[0];
                level.data.clear();
                level.data.shrink_to_fit();
            }

            // 5. Drop the gauss-reduce scratches.
            for c in 0..3 {
                self.scratch.weber_cache_ref[c].scratch.vscratch.clear();
                self.scratch.weber_cache_ref[c]
                    .scratch
                    .vscratch
                    .shrink_to_fit();
            }

            // 6. Build deep weber bands for ref (needed for fold_bands_deep_only).
            //    These persist across score_with_warm_ref_strip calls.
            //    `strip_scratch_h_body` is Some by the if-guard above.
            let h_body_strip = match self.strip_scratch_h_body {
                Some(hb) => hb,
                None => unreachable!("checked in outer if-guard"),
            };
            let k_split = mode_b_k_split(h_body_strip, n_levels as u32) as usize;
            {
                let Scratch {
                    weber_ref,
                    weber_cache_ref,
                    ..
                } = &mut self.scratch;
                for k in k_split..n_levels {
                    for c in 0..3 {
                        if c == 0 {
                            let cache = &mut weber_cache_ref[0];
                            build_full_weber_band_at_k_same_cache(
                                cache,
                                k,
                                n_levels,
                                &mut weber_ref[0].bands[k],
                                &mut weber_ref[0].log_l_bkg[k],
                            );
                        } else {
                            let (head, tail) = weber_cache_ref.split_at_mut(1);
                            let l_cache = &head[0];
                            let img_cache = &mut tail[c - 1];
                            build_full_weber_band_at_k(
                                img_cache,
                                l_cache,
                                k,
                                n_levels,
                                &mut weber_ref[c].bands[k],
                                &mut weber_ref[c].log_l_bkg[k],
                            );
                        }
                    }
                }
            }

            self.warm_active = true;
            return Ok(());
        }

        // Non-strip-mode warm: cache full weber pyramid (legacy path).
        // 1. Fill scratch.ref_a/ref_rg/ref_vy directly — these are
        //    pre-allocated W*H f32 buffers from Scratch::new and reused
        //    across calls.
        let (ra, rrg, rvy, _, _, _) = scratch_dkl_planes(&mut self.scratch);
        srgb_to_dkl_planar(ref_srgb, w, h, display, ra, rrg, rvy);
        self.cache_full_warm_reference(w, h, n_levels);
        Ok(())
    }

    fn cache_full_warm_reference(&mut self, w: usize, h: usize, n_levels: usize) {
        // 2. Build the per-channel weber pyramid into scratch.weber_ref.
        //    Uses local pyramid caches that are freed at function exit
        //    so the warm cache footprint after warm_reference returns
        //    is just the DKL planes (480 MB) + weber output (~240 MB),
        //    NOT the gauss_img/gauss_l intermediates (~700 MB).
        let Scratch {
            ref_a,
            ref_rg,
            ref_vy,
            weber_ref,
            ..
        } = &mut self.scratch;
        build_one_side_warm_ref_into(ref_a, ref_rg, ref_vy, w, h, n_levels, weber_ref);
        // 3. Mark warm cached. The cache lives entirely in scratch:
        //    DKL planes in scratch.ref_*, weber pyramid in scratch.weber_ref.
        self.warm_active = true;
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn warm_linear_reference(&mut self, planes: crate::incremental::LinearPlanes<'_>) {
        let (w, h) = (self.width, self.height);
        let n_levels = band_frequencies(self.ppd, w, h).len();
        let (a, rg, vy, _, _, _) = scratch_dkl_planes(&mut self.scratch);
        let [r, g, b] = planes.planes;
        linear_planes_to_dkl_planar(r, g, b, w, h, planes.stride, self.params.display, a, rg, vy);
        self.cache_full_warm_reference(w, h, n_levels);
    }

    #[cfg(feature = "zenpsy")]
    pub(crate) fn score_warm_linear_reference(
        &mut self,
        planes: crate::incremental::LinearPlanes<'_>,
        want_map: bool,
    ) -> Result<(f32, Option<Vec<f32>>)> {
        if !self.warm_active {
            return Err(Error::NoWarmReference);
        }
        let (w, h) = (self.width, self.height);
        if (planes.width, planes.height) != (w, h) {
            return Err(Error::DimensionMismatch {
                expected: w * h,
                got: planes.width * planes.height,
            });
        }
        let (_, _, _, a, rg, vy) = scratch_dkl_planes(&mut self.scratch);
        let [r, g, b] = planes.planes;
        linear_planes_to_dkl_planar(r, g, b, w, h, planes.stride, self.params.display, a, rg, vy);
        self.score_internal_with_warm(want_map)
    }

    /// Score against the warm reference.
    pub fn score_with_warm_ref(&mut self, dist_srgb: &[u8]) -> Result<f32> {
        if !self.warm_active {
            return Err(Error::NoWarmReference);
        }
        self.check_srgb(dist_srgb)?;
        let display = self.params.display;
        let (_, _, _, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        srgb_to_dkl_planar(dist_srgb, self.width, self.height, display, da, drg, dvy);
        let (jod, _) = self.score_internal_with_warm(false)?;
        Ok(jod)
    }

    /// Score against the warm reference + emit a diffmap.
    pub fn score_with_warm_ref_diffmap(
        &mut self,
        dist_srgb: &[u8],
        diffmap_out: &mut Vec<f32>,
    ) -> Result<f32> {
        if !self.warm_active {
            return Err(Error::NoWarmReference);
        }
        self.check_srgb(dist_srgb)?;
        let display = self.params.display;
        let (_, _, _, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        srgb_to_dkl_planar(dist_srgb, self.width, self.height, display, da, drg, dvy);
        let (jod, diff) = self.score_internal_with_warm(true)?;
        *diffmap_out = diff.expect("with_diffmap=true returns Some");
        Ok(jod)
    }

    /// One-shot score from linear-f32 RGB planes (display-relative
    /// `[0, 1]`). Bypasses the sRGB byte → linear LUT — useful for
    /// JPEG XL encoder paths that already hold linear-f32 planes.
    #[allow(clippy::too_many_arguments)]
    pub fn score_from_linear_planes(
        &mut self,
        ref_r: &[f32],
        ref_g: &[f32],
        ref_b: &[f32],
        dist_r: &[f32],
        dist_g: &[f32],
        dist_b: &[f32],
        padded_width: usize,
    ) -> Result<f32> {
        self.check_linear_planes(ref_r, padded_width)?;
        self.check_linear_planes(ref_g, padded_width)?;
        self.check_linear_planes(ref_b, padded_width)?;
        self.check_linear_planes(dist_r, padded_width)?;
        self.check_linear_planes(dist_g, padded_width)?;
        self.check_linear_planes(dist_b, padded_width)?;
        self.warm_active = false;
        let display = self.params.display;
        let w = self.width;
        let h = self.height;
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        linear_planes_to_dkl_planar(
            ref_r,
            ref_g,
            ref_b,
            w,
            h,
            padded_width,
            display,
            ra,
            rrg,
            rvy,
        );
        linear_planes_to_dkl_planar(
            dist_r,
            dist_g,
            dist_b,
            w,
            h,
            padded_width,
            display,
            da,
            drg,
            dvy,
        );
        let (jod, _) = self.score_internal(false)?;
        Ok(jod)
    }

    /// As `score_from_linear_planes` but also returns the per-pixel
    /// diffmap.
    #[allow(clippy::too_many_arguments)]
    pub fn score_from_linear_planes_with_diffmap(
        &mut self,
        ref_r: &[f32],
        ref_g: &[f32],
        ref_b: &[f32],
        dist_r: &[f32],
        dist_g: &[f32],
        dist_b: &[f32],
        padded_width: usize,
        diffmap_out: &mut Vec<f32>,
    ) -> Result<f32> {
        self.check_linear_planes(ref_r, padded_width)?;
        self.check_linear_planes(ref_g, padded_width)?;
        self.check_linear_planes(ref_b, padded_width)?;
        self.check_linear_planes(dist_r, padded_width)?;
        self.check_linear_planes(dist_g, padded_width)?;
        self.check_linear_planes(dist_b, padded_width)?;
        self.warm_active = false;
        let display = self.params.display;
        let w = self.width;
        let h = self.height;
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        linear_planes_to_dkl_planar(
            ref_r,
            ref_g,
            ref_b,
            w,
            h,
            padded_width,
            display,
            ra,
            rrg,
            rvy,
        );
        linear_planes_to_dkl_planar(
            dist_r,
            dist_g,
            dist_b,
            w,
            h,
            padded_width,
            display,
            da,
            drg,
            dvy,
        );
        let (jod, diff) = self.score_internal(true)?;
        *diffmap_out = diff.expect("with_diffmap=true returns Some");
        Ok(jod)
    }

    // --- internal helpers ---

    fn check_srgb(&self, buf: &[u8]) -> Result<()> {
        self.check_buf_len(buf)
    }

    /// Interleaved-RGB element count (`w*h*3`) for any sample type.
    fn check_buf_len<T>(&self, buf: &[T]) -> Result<()> {
        let need = self.width * self.height * 3;
        if buf.len() == need {
            Ok(())
        } else {
            Err(Error::DimensionMismatch {
                expected: need,
                got: buf.len(),
            })
        }
    }

    fn check_linear_planes(&self, buf: &[f32], padded_width: usize) -> Result<()> {
        let need = padded_width * self.height;
        if buf.len() == need {
            Ok(())
        } else {
            Err(Error::PlaneShapeMismatch {
                expected: need,
                got: buf.len(),
            })
        }
    }

    /// Core: REF planes in `scratch.ref_*`, DIST planes in
    /// `scratch.dist_*`. Builds per-channel Weber pyramids, runs
    /// CSF/masking/pool. Returns `(jod, diffmap_or_none)`.
    fn score_internal(&mut self, want_diffmap: bool) -> Result<(f32, Option<Vec<f32>>)> {
        let w = self.width;
        let h = self.height;
        let n_levels = band_frequencies(self.ppd, w, h).len();

        // The 6 weber pyramid builds are fully independent. With rayon
        // each runs in parallel. Each pyramid build writes into a
        // persistent WeberPyramid slot owned by `self.scratch`, so the
        // band Vec<f32> capacity is reused across calls — no fresh
        // per-band allocation.
        build_both_sides_into(&mut self.scratch, w, h, n_levels);

        // The weber caches (`gauss_img`, `gauss_l`, vscratch, expanded,
        // gauss_tmp) are only needed during the weber pyramid build —
        // the fold stage reads `weber_dist` / `weber_ref`, never the
        // caches. They are left fully intact: a former
        // shrink_to_fit pass traded ~14% of per-call wall time at
        // 8.4 MP (perf: munmap + page-fault zeroing) for peak heap,
        // while `gauss_img`/`gauss_l` kept their capacity anyway. The
        // whole `scratch` struct is persistent by design; peak-heap
        // concerns belong at the `Cvvdp` drop boundary.
        //
        // `Vec<Band>::clear()` would DROP each band's `data` Vec (the
        // intended capacity retention requires leaving the `Vec<Band>`
        // intact) — that was ~270 MB of free+remmap churn per call at
        // 8.4 MP. Retained bands reuse cleanly: `build_gauss_pyramid_into`
        // truncates to `n` and each kernel fully rewrites the `w*h`
        // prefix before any read. Even a plain `.clear()` on the flat
        // scratch Vecs costs a full-buffer `resize(.., 0.0)` memset on
        // the next call's regrow (~600 MB zeroed per call at 8.4 MP,
        // ~5–6% of score time) — the kernels overwrite every entry, so
        // stale contents are never observable.
        //
        // **Bit-identical safety:** stale scratch data is never read —
        // only the band-loop reads weber_*, which are unaffected.

        // Now consume the scratch slots immutably to fold bands. We
        // temporarily move the WeberPyramids out so we can pass them
        // by &[WeberPyramid; 3] reference while holding &mut self.
        let ref_weber = core::mem::replace(
            &mut self.scratch.weber_ref,
            [
                WeberPyramid::empty(),
                WeberPyramid::empty(),
                WeberPyramid::empty(),
            ],
        );
        let dist_weber = core::mem::replace(
            &mut self.scratch.weber_dist,
            [
                WeberPyramid::empty(),
                WeberPyramid::empty(),
                WeberPyramid::empty(),
            ],
        );
        let (jod, diffmap) = self.fold_bands(&ref_weber, &dist_weber, n_levels, w, h, want_diffmap);
        // Stash back so the band buffer memory persists.
        self.scratch.weber_ref = ref_weber;
        self.scratch.weber_dist = dist_weber;
        Ok((jod, diffmap))
    }

    /// Strip-major dispatcher for `score_strip`. Bypasses
    /// `build_both_sides_into` (which would resize the strip-shape
    /// weber slots back to full-image) and `fold_bands` (which iterates
    /// band-major). Instead:
    ///
    /// 1. Builds full-image gauss pyramids for ref + dist into
    ///    `weber_cache_*` (these are 32 B/px per side, smaller than
    ///    the eliminated 96 B/px weber band footprint).
    /// 2. Builds full-image weber bands for DEEP levels (k >= k_split)
    ///    only, writing into the deep weber slots of `weber_*[c].bands[k]`.
    /// 3. Calls `dispatch_strip_major_shallow` for the shallow levels.
    ///    Each (s, k) iteration builds one strip's worth of weber band
    ///    data on-the-fly and immediately runs CSF + masking + pool.
    /// 4. Combines per-level q values via the existing JOD pooling step.
    ///
    /// Bit-identical to `score_internal` because:
    ///  - The per-strip CSF + masking math is identical (proved by
    ///    `process_strip_step_at_s_k` matching the inner loop body of
    ///    `process_shallow_strip_band`).
    ///  - The strip kernels (`upscale_v_strip_into`,
    ///    `upscale_h_strip_into`, `subtract_weber_3ch_strip_into`)
    ///    produce strip-local outputs bit-identical to the full-image
    ///    builds sliced to the same window (proved by
    ///    `strip_kernels.rs`'s 12 parity tests).
    ///  - The `LpNormAccumulator` sees the same `acc += x_i` sequence
    ///    in row-order across strips, matching single-pass
    ///    `lp_norm_mean`.
    fn score_internal_strip(
        &mut self,
        want_diffmap: bool,
        h_body: u32,
    ) -> Result<(f32, Option<Vec<f32>>)> {
        let w = self.width;
        let h = self.height;
        let n_levels = crate::pyramid::band_frequencies(self.ppd, w, h).len();
        let k_split = mode_b_k_split(h_body, n_levels as u32) as usize;

        // Step 1: build full-image gauss pyramids for both sides into
        // weber_cache_ref / weber_cache_dist. Interleave gauss build
        // + DKL drop so each plane's 64 MB persists only as long as
        // needed (it's consumed by the gauss reduce + then can be
        // dropped — the gauss pyramid contains all downstream-required
        // info).
        //
        // We build:
        //   - cache_*[0].gauss_img: pyramid of achromatic plane
        //   - cache_*[1].gauss_img: pyramid of RG plane
        //   - cache_*[2].gauss_img: pyramid of VY plane
        //   - cache_*[0].gauss_l:  pyramid of achromatic plane (the
        //     L_bkg reference shared across all 3 channels)
        // The redundant gauss_l in cache_*[1/2] is NOT built.
        //
        // Share a single PyramidScratch across all gauss builds (we
        // run sequentially in strip mode) — saves ~32 MB × 5 = 160 MB
        // vs the 6 per-cache scratches.
        let mut shared_pyr_scratch = crate::pyramid::PyramidScratch::default();
        {
            let Scratch {
                ref_a,
                ref_rg,
                ref_vy,
                dist_a,
                dist_rg,
                dist_vy,
                weber_cache_ref,
                weber_cache_dist,
                ..
            } = &mut self.scratch;
            // Ref side: build ref_a's gauss_img + gauss_l simultaneously
            // (both read ref_a), then drop ref_a. Then ref_rg gauss → drop
            // ref_rg. Then ref_vy gauss → drop ref_vy.
            build_gauss_pyramid_into(
                ref_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[0].gauss_img,
            );
            build_gauss_pyramid_into(
                ref_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[0].gauss_l,
            );
            ref_a.clear();
            ref_a.shrink_to_fit();
            build_gauss_pyramid_into(
                ref_rg,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[1].gauss_img,
            );
            ref_rg.clear();
            ref_rg.shrink_to_fit();
            build_gauss_pyramid_into(
                ref_vy,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_ref[2].gauss_img,
            );
            ref_vy.clear();
            ref_vy.shrink_to_fit();
            // Dist side: same pattern.
            build_gauss_pyramid_into(
                dist_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[0].gauss_img,
            );
            build_gauss_pyramid_into(
                dist_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[0].gauss_l,
            );
            dist_a.clear();
            dist_a.shrink_to_fit();
            build_gauss_pyramid_into(
                dist_rg,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[1].gauss_img,
            );
            dist_rg.clear();
            dist_rg.shrink_to_fit();
            build_gauss_pyramid_into(
                dist_vy,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[2].gauss_img,
            );
            dist_vy.clear();
            dist_vy.shrink_to_fit();
        }
        // shared_pyr_scratch drops here, freeing the vscratch.

        // Step 1b: release the gauss-build vscratch + z_v/z_h scratches
        // from each cache. These were used by `build_gauss_pyramid_into`'s
        // internal `gausspyr_reduce` but won't be read by the strip
        // dispatcher (which uses the chunk-5 strip kernels — those have
        // their own caller-provided scratch in `StripDispatcherState`).
        // The expand-side scratches (`expanded`, `gauss_tmp`) are still
        // needed by the deep-level `build_full_weber_band_at_k` calls.
        for c in 0..3 {
            self.scratch.weber_cache_ref[c].scratch.vscratch.clear();
            self.scratch.weber_cache_ref[c]
                .scratch
                .vscratch
                .shrink_to_fit();
            self.scratch.weber_cache_dist[c].scratch.vscratch.clear();
            self.scratch.weber_cache_dist[c]
                .scratch
                .vscratch
                .shrink_to_fit();
        }

        // Step 1c: release the unused gauss_l buffers from cache_*[1..3].
        // `Scratch::new_strip` pre-allocated strip-shape gauss_l for every
        // channel cache, but the dispatcher reads gauss_l only from
        // cache_*[0] (the achromatic cache). Free the 4 wasted gauss_l
        // pyramids — saves ~200 MB at 16 MP.
        for c in 1..3 {
            for level in self.scratch.weber_cache_ref[c].gauss_l.iter_mut() {
                level.data.clear();
                level.data.shrink_to_fit();
            }
            for level in self.scratch.weber_cache_dist[c].gauss_l.iter_mut() {
                level.data.clear();
                level.data.shrink_to_fit();
            }
        }

        // Step 1d: DKL planes were already dropped inline above as each
        // channel's gauss pyramid completed.

        // Step 1e: release gauss_l[0] for cache_*[0]. The strip-major
        // loop reads gauss_l[k+1] for k=0..k_split-1 (= gauss_l[1..k_split])
        // and the deep loop reads gauss_l[k] / gauss_l[k+1] for
        // k=k_split..n_levels. gauss_l[0] is NEVER read after the
        // gauss build. At 16 MP this saves 2 × 64 MB = 128 MB.
        if !self.scratch.weber_cache_ref[0].gauss_l.is_empty() {
            let level = &mut self.scratch.weber_cache_ref[0].gauss_l[0];
            level.data.clear();
            level.data.shrink_to_fit();
        }
        if !self.scratch.weber_cache_dist[0].gauss_l.is_empty() {
            let level = &mut self.scratch.weber_cache_dist[0].gauss_l[0];
            level.data.clear();
            level.data.shrink_to_fit();
        }

        // Step 2: build full-image weber bands for DEEP levels only.
        // Shallow weber slots remain unwritten in their strip-shape capacity.
        // gauss_l is shared from cache_*[0] across all 3 channels (matches
        // the original `build_one_side_recycle` shape where weber_contrast_pyr_into
        // is called with l_bkg_plane = achromatic for all 3 channels).
        {
            let Scratch {
                weber_ref,
                weber_dist,
                weber_cache_ref,
                weber_cache_dist,
                ..
            } = &mut self.scratch;
            for k in k_split..n_levels {
                // Process channels with split-borrow on the 3 caches so we
                // can borrow cache[0] immutably (as l_cache) while borrowing
                // cache[c] mutably for c != 0.
                // c = 0 case: img_cache and l_cache are the same — call with
                // a separate `dummy_l` borrow shape isn't possible without
                // reborrow tricks; instead duplicate the gauss_l reference
                // through a fresh non-mutable view.
                for c in 0..3 {
                    // For ref side, gauss_l is in cache_ref[0]; gauss_img
                    // is in cache_ref[c].
                    // Take a snapshot of cache_ref[0].gauss_l[k] and [k+1] as
                    // Vec<f32> (cloning the relevant band data is the easy
                    // way around the borrow checker when c == 0). We avoid
                    // unnecessary clones for c != 0 by using a different
                    // path.
                    if c == 0 {
                        // img_cache and l_cache are the same — `build_full_weber_band_at_k`
                        // expects them separately; pass a manual call that
                        // uses the cache for both roles.
                        let cache = &mut weber_cache_ref[0];
                        build_full_weber_band_at_k_same_cache(
                            cache,
                            k,
                            n_levels,
                            &mut weber_ref[0].bands[k],
                            &mut weber_ref[0].log_l_bkg[k],
                        );
                    } else {
                        let (head, tail) = weber_cache_ref.split_at_mut(1);
                        let l_cache = &head[0];
                        let img_cache = &mut tail[c - 1];
                        build_full_weber_band_at_k(
                            img_cache,
                            l_cache,
                            k,
                            n_levels,
                            &mut weber_ref[c].bands[k],
                            &mut weber_ref[c].log_l_bkg[k],
                        );
                    }
                    // DIST side: same pattern.
                    if c == 0 {
                        let cache = &mut weber_cache_dist[0];
                        build_full_weber_band_at_k_same_cache(
                            cache,
                            k,
                            n_levels,
                            &mut weber_dist[0].bands[k],
                            &mut weber_dist[0].log_l_bkg[k],
                        );
                    } else {
                        let (head, tail) = weber_cache_dist.split_at_mut(1);
                        let l_cache = &head[0];
                        let img_cache = &mut tail[c - 1];
                        build_full_weber_band_at_k(
                            img_cache,
                            l_cache,
                            k,
                            n_levels,
                            &mut weber_dist[c].bands[k],
                            &mut weber_dist[c].log_l_bkg[k],
                        );
                    }
                }
            }
        }

        // Step 3: dispatch strip-major shallow processing.
        // The dispatcher writes per-shallow-level finalized q values into
        // q_shallow.
        let mut dispatcher_state = StripDispatcherState::default();
        self.scratch.ensure_strip_band_ws(k_split.max(1));
        let mut sws_taken = if k_split > 0 {
            core::mem::take(
                &mut self
                    .scratch
                    .strip_band_ws
                    .as_mut()
                    .expect("ensure_strip_band_ws populated this slot")[0],
            )
        } else {
            StripBandWorkspace::default()
        };
        // Diffmap not yet supported in strip mode (would require
        // tracking full-band d_* for each shallow level). Fall through
        // to no diffmap for now.
        let _ = want_diffmap;

        let q_shallow = {
            let Scratch {
                weber_cache_ref,
                weber_cache_dist,
                ..
            } = &mut self.scratch;
            dispatch_strip_major_shallow(
                &mut dispatcher_state,
                &mut sws_taken,
                weber_cache_ref,
                weber_cache_dist,
                h,
                n_levels,
                self.ppd,
                h_body,
                k_split,
                &self.strip_dispatch_counter,
                None,
            )
        };
        // Stash sws back.
        if k_split > 0 {
            self.scratch.strip_band_ws.as_mut().unwrap()[0] = sws_taken;
        }

        // Step 4: process deep levels via the existing fold path.
        // We replicate the band-loop's deep-level body for k in k_split..n_levels.
        let q_deep = {
            let ref_weber = core::mem::replace(
                &mut self.scratch.weber_ref,
                [
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                ],
            );
            let dist_weber = core::mem::replace(
                &mut self.scratch.weber_dist,
                [
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                ],
            );
            let q_deep =
                self.fold_bands_deep_only(&ref_weber, &dist_weber, n_levels, w, h, k_split);
            // Stash back.
            self.scratch.weber_ref = ref_weber;
            self.scratch.weber_dist = dist_weber;
            q_deep
        };

        // Step 5: combine shallow + deep q values → JOD.
        let mut q_per_ch: Vec<[f32; 3]> = Vec::with_capacity(n_levels);
        q_per_ch.extend(q_shallow);
        q_per_ch.extend(q_deep);
        debug_assert_eq!(q_per_ch.len(), n_levels);
        let jod = do_pooling_and_jod_still_3ch(&q_per_ch);
        Ok((jod, None))
    }

    /// Warm-ref variant of `score_internal_strip`. Reads the ref gauss
    /// pyramid from `weber_cache_ref` (populated by `warm_reference`
    /// when strip_scratch_h_body is set), builds dist gauss + deep
    /// dist weber + strip-major dispatch.
    ///
    /// Deep weber bands for REF are also already populated (built by
    /// `warm_reference` in strip mode). This function builds only the
    /// DIST deep weber bands fresh.
    fn score_internal_strip_with_warm(
        &mut self,
        want_diffmap: bool,
        h_body: u32,
    ) -> Result<(f32, Option<Vec<f32>>)> {
        let w = self.width;
        let h = self.height;
        let n_levels = crate::pyramid::band_frequencies(self.ppd, w, h).len();
        let k_split = mode_b_k_split(h_body, n_levels as u32) as usize;

        // Step 1: build DIST gauss pyramids (3 gauss_img + 1 gauss_l on cache[0]).
        // Drop DKL planes inline per channel for minimal peak.
        // Share one PyramidScratch across all gauss builds.
        let mut shared_pyr_scratch = crate::pyramid::PyramidScratch::default();
        {
            let Scratch {
                dist_a,
                dist_rg,
                dist_vy,
                weber_cache_dist,
                ..
            } = &mut self.scratch;
            build_gauss_pyramid_into(
                dist_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[0].gauss_img,
            );
            build_gauss_pyramid_into(
                dist_a,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[0].gauss_l,
            );
            dist_a.clear();
            dist_a.shrink_to_fit();
            build_gauss_pyramid_into(
                dist_rg,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[1].gauss_img,
            );
            dist_rg.clear();
            dist_rg.shrink_to_fit();
            build_gauss_pyramid_into(
                dist_vy,
                w,
                h,
                n_levels,
                &mut shared_pyr_scratch,
                &mut weber_cache_dist[2].gauss_img,
            );
            dist_vy.clear();
            dist_vy.shrink_to_fit();
        }
        drop(shared_pyr_scratch);

        // Drop dist cache scratch buffers post-build (gauss-reduce vscratch
        // is no longer needed; expand buffers stay since deep weber will use them).
        for c in 0..3 {
            self.scratch.weber_cache_dist[c].scratch.vscratch.clear();
            self.scratch.weber_cache_dist[c]
                .scratch
                .vscratch
                .shrink_to_fit();
        }
        // Drop unused gauss_l buffers from cache_dist[1..3] and cache_dist[0]'s level 0.
        for c in 1..3 {
            for level in self.scratch.weber_cache_dist[c].gauss_l.iter_mut() {
                level.data.clear();
                level.data.shrink_to_fit();
            }
        }
        if !self.scratch.weber_cache_dist[0].gauss_l.is_empty() {
            let level = &mut self.scratch.weber_cache_dist[0].gauss_l[0];
            level.data.clear();
            level.data.shrink_to_fit();
        }

        // Step 2: build DIST deep weber bands (REF deep bands were built
        // by warm_reference in strip mode).
        {
            let Scratch {
                weber_dist,
                weber_cache_dist,
                ..
            } = &mut self.scratch;
            for k in k_split..n_levels {
                for c in 0..3 {
                    if c == 0 {
                        let cache = &mut weber_cache_dist[0];
                        build_full_weber_band_at_k_same_cache(
                            cache,
                            k,
                            n_levels,
                            &mut weber_dist[0].bands[k],
                            &mut weber_dist[0].log_l_bkg[k],
                        );
                    } else {
                        let (head, tail) = weber_cache_dist.split_at_mut(1);
                        let l_cache = &head[0];
                        let img_cache = &mut tail[c - 1];
                        build_full_weber_band_at_k(
                            img_cache,
                            l_cache,
                            k,
                            n_levels,
                            &mut weber_dist[c].bands[k],
                            &mut weber_dist[c].log_l_bkg[k],
                        );
                    }
                }
            }
        }

        // Step 3: strip-major dispatcher for shallow levels.
        let mut dispatcher_state = StripDispatcherState::default();
        self.scratch.ensure_strip_band_ws(k_split.max(1));
        let mut sws_taken = if k_split > 0 {
            core::mem::take(
                &mut self
                    .scratch
                    .strip_band_ws
                    .as_mut()
                    .expect("ensure_strip_band_ws populated this slot")[0],
            )
        } else {
            StripBandWorkspace::default()
        };
        let _ = want_diffmap;

        let q_shallow = {
            let Scratch {
                weber_cache_ref,
                weber_cache_dist,
                ..
            } = &mut self.scratch;
            dispatch_strip_major_shallow(
                &mut dispatcher_state,
                &mut sws_taken,
                weber_cache_ref,
                weber_cache_dist,
                h,
                n_levels,
                self.ppd,
                h_body,
                k_split,
                &self.strip_dispatch_counter,
                None,
            )
        };
        if k_split > 0 {
            self.scratch.strip_band_ws.as_mut().unwrap()[0] = sws_taken;
        }

        // Step 4: process deep levels via fold_bands_deep_only.
        let q_deep = {
            let ref_weber = core::mem::replace(
                &mut self.scratch.weber_ref,
                [
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                ],
            );
            let dist_weber = core::mem::replace(
                &mut self.scratch.weber_dist,
                [
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                    WeberPyramid::empty(),
                ],
            );
            let q_deep =
                self.fold_bands_deep_only(&ref_weber, &dist_weber, n_levels, w, h, k_split);
            self.scratch.weber_ref = ref_weber;
            self.scratch.weber_dist = dist_weber;
            q_deep
        };

        // Step 5: combine + JOD.
        let mut q_per_ch: Vec<[f32; 3]> = Vec::with_capacity(n_levels);
        q_per_ch.extend(q_shallow);
        q_per_ch.extend(q_deep);
        debug_assert_eq!(q_per_ch.len(), n_levels);
        let jod = do_pooling_and_jod_still_3ch(&q_per_ch);
        Ok((jod, None))
    }

    /// Fold deep bands only (k in `[k_split, n_levels)`) — used by the
    /// strip dispatcher to process the small full-image deep bands.
    ///
    /// Mirrors `fold_bands_sequential` / `fold_bands_parallel`'s deep
    /// band processing, but only for the deep range. Returns q values
    /// per deep level (in order: k_split, k_split+1, ..., n_levels-1).
    fn fold_bands_deep_only(
        &mut self,
        ref_weber: &[WeberPyramid; 3],
        dist_weber: &[WeberPyramid; 3],
        n_levels: usize,
        w: usize,
        h: usize,
        k_split: usize,
    ) -> Vec<[f32; 3]> {
        let _ = (w, h);
        let freqs = crate::pyramid::band_frequencies(self.ppd, self.width, self.height);
        let mut q_deep: Vec<[f32; 3]> = Vec::with_capacity(n_levels - k_split);
        self.scratch.ensure_band_ws(1);
        for k in k_split..n_levels {
            let is_first = k == 0;
            let is_baseband = k == n_levels - 1;
            let band_mul: f32 = if is_first || is_baseband { 1.0 } else { 2.0 };
            let bw = ref_weber[0].bands[k].w;
            let bh = ref_weber[0].bands[k].h;
            let n_px = bw * bh;
            let rho = if is_baseband {
                CSF_BASEBAND_RHO
            } else {
                freqs[k]
            };
            let logs_row_a = precompute_logs_row(rho, CsfChannel::A);
            let logs_row_rg = precompute_logs_row(rho, CsfChannel::Rg);
            let logs_row_vy = precompute_logs_row(rho, CsfChannel::Vy);

            let ref_a_band = &ref_weber[0].bands[k].data;
            let ref_rg_band = &ref_weber[1].bands[k].data;
            let ref_vy_band = &ref_weber[2].bands[k].data;
            let dis_a_band = &dist_weber[0].bands[k].data;
            let dis_rg_band = &dist_weber[1].bands[k].data;
            let dis_vy_band = &dist_weber[2].bands[k].data;
            let log_l_bkg_band = &ref_weber[0].log_l_bkg[k];

            let ws = &mut self.scratch.band_ws[0];

            // Grow-only sizing: keep the high-water length across
            // levels so plain `resize` can't truncate on the smaller
            // levels then memset on every regrow — the apply_csf_* /
            // mult_mutual kernels overwrite `[..n_px]` fully.
            for v in [
                &mut ws.t_p_a,
                &mut ws.t_p_rg,
                &mut ws.t_p_vy,
                &mut ws.r_p_a,
                &mut ws.r_p_rg,
                &mut ws.r_p_vy,
            ] {
                if v.len() < n_px {
                    v.resize(n_px, 0.0);
                }
            }

            if is_baseband {
                for v in [&mut ws.d_a, &mut ws.d_rg, &mut ws.d_vy] {
                    if v.len() < n_px {
                        v.resize(n_px, 0.0);
                    }
                }
                apply_csf_diffs(
                    log_l_bkg_band,
                    [&logs_row_a, &logs_row_rg, &logs_row_vy],
                    [ref_a_band, ref_rg_band, ref_vy_band],
                    [dis_a_band, dis_rg_band, dis_vy_band],
                    [
                        &mut ws.d_a[..n_px],
                        &mut ws.d_rg[..n_px],
                        &mut ws.d_vy[..n_px],
                    ],
                );
            } else {
                apply_csf_pairs(
                    log_l_bkg_band,
                    [&logs_row_a, &logs_row_rg, &logs_row_vy],
                    [ref_a_band, ref_rg_band, ref_vy_band],
                    [dis_a_band, dis_rg_band, dis_vy_band],
                    [
                        &mut ws.r_p_a[..n_px],
                        &mut ws.r_p_rg[..n_px],
                        &mut ws.r_p_vy[..n_px],
                    ],
                    [
                        &mut ws.t_p_a[..n_px],
                        &mut ws.t_p_rg[..n_px],
                        &mut ws.t_p_vy[..n_px],
                    ],
                    band_mul,
                );
                let t_p_taken: [Vec<f32>; 3] = [
                    core::mem::take(&mut ws.t_p_a),
                    core::mem::take(&mut ws.t_p_rg),
                    core::mem::take(&mut ws.t_p_vy),
                ];
                let r_p_taken: [Vec<f32>; 3] = [
                    core::mem::take(&mut ws.r_p_a),
                    core::mem::take(&mut ws.r_p_rg),
                    core::mem::take(&mut ws.r_p_vy),
                ];
                mult_mutual_band_into(
                    &t_p_taken,
                    &r_p_taken,
                    bw,
                    bh,
                    &mut ws.d_a,
                    &mut ws.d_rg,
                    &mut ws.d_vy,
                    &mut ws.m_mm_a,
                    &mut ws.m_mm_rg,
                    &mut ws.m_mm_vy,
                    &mut ws.term_a,
                    &mut ws.term_rg,
                    &mut ws.term_vy,
                    &mut ws.pu_h,
                );
                let [t_a, t_rg, t_vy] = t_p_taken;
                let [r_a, r_rg, r_vy] = r_p_taken;
                ws.t_p_a = t_a;
                ws.t_p_rg = t_rg;
                ws.t_p_vy = t_vy;
                ws.r_p_a = r_a;
                ws.r_p_rg = r_rg;
                ws.r_p_vy = r_vy;
            }

            // Pool — strip mode at deep levels still partitions in
            // strips to match the existing chunk 4 behavior, but at
            // deep levels each "strip" is (h_body >> k).max(1) which is
            // often 1 row. The pool is associative so the result is
            // bit-identical to the single-pass `lp_norm_mean`.
            let h_body_now = self.strip_h_body.get();
            let q_band = pool_band_3ch(
                &ws.d_a[..n_px],
                &ws.d_rg[..n_px],
                &ws.d_vy[..n_px],
                bw,
                bh,
                k,
                h_body_now,
                &self.strip_dispatch_counter,
            );
            q_deep.push(q_band);
        }
        q_deep
    }

    fn score_internal_with_warm(&mut self, want_diffmap: bool) -> Result<(f32, Option<Vec<f32>>)> {
        // Build dist pyramids in parallel; REF pyramids come from
        // warm cache (scratch.weber_ref, populated by warm_reference).
        let w = self.width;
        let h = self.height;
        let n_levels = band_frequencies(self.ppd, w, h).len();
        build_one_side_dist_into(&mut self.scratch, w, h, n_levels);

        // weber_cache_dist is pre-allocated at `Scratch::new`, so its
        // band Vecs are committed heap whether or not they are freed
        // here — releasing them only forces re-mmap + page-fault
        // zeroing on the next call (~135 MB at 8.4 MP). Retained bands
        // reuse cleanly: the build truncates to `n` and each kernel
        // fully rewrites the `w*h` prefix before any read.

        // Pull weber slots out of scratch via mem::replace so we can
        // pass them as `&[WeberPyramid; 3]` reference while holding
        // `&mut self` for the band loop. Same pattern as score_internal
        // for the cold path. Stashed back before return so the warm
        // cache persists.
        let ref_weber = core::mem::replace(
            &mut self.scratch.weber_ref,
            [
                WeberPyramid::empty(),
                WeberPyramid::empty(),
                WeberPyramid::empty(),
            ],
        );
        let dist_weber = core::mem::replace(
            &mut self.scratch.weber_dist,
            [
                WeberPyramid::empty(),
                WeberPyramid::empty(),
                WeberPyramid::empty(),
            ],
        );
        let (jod, diffmap) = self.fold_bands(&ref_weber, &dist_weber, n_levels, w, h, want_diffmap);
        self.scratch.weber_ref = ref_weber;
        self.scratch.weber_dist = dist_weber;
        Ok((jod, diffmap))
    }

    /// The band-loop: applies CSF → masking → spatial pool per band
    /// per channel, accumulates the per-pixel diffmap if requested,
    /// then folds to scalar JOD. Mirrors host_scalar exactly.
    fn fold_bands(
        &mut self,
        ref_weber: &[WeberPyramid; 3],
        dist_weber: &[WeberPyramid; 3],
        n_levels: usize,
        w: usize,
        h: usize,
        want_diffmap: bool,
    ) -> (f32, Option<Vec<f32>>) {
        #[cfg(feature = "parallel")]
        {
            // A 1-thread pool gets the sequential path — the par bridge
            // and per-band workspaces buy nothing single-threaded.
            if rayon::current_num_threads() > 1 {
                self.fold_bands_parallel(ref_weber, dist_weber, n_levels, w, h, want_diffmap)
            } else {
                self.fold_bands_sequential(ref_weber, dist_weber, n_levels, w, h, want_diffmap)
            }
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.fold_bands_sequential(ref_weber, dist_weber, n_levels, w, h, want_diffmap)
        }
    }

    /// Sequential band loop. Used when `parallel` feature is off and
    /// as the inner-loop body for the parallel path. Reuses
    /// `self.scratch.band_ws[0]` for all bands (sequential — no need
    /// for per-band slots).
    #[cfg_attr(feature = "parallel", allow(dead_code))]
    fn fold_bands_sequential(
        &mut self,
        ref_weber: &[WeberPyramid; 3],
        dist_weber: &[WeberPyramid; 3],
        n_levels: usize,
        w: usize,
        h: usize,
        want_diffmap: bool,
    ) -> (f32, Option<Vec<f32>>) {
        let freqs = band_frequencies(self.ppd, w, h);
        let channels = [CsfChannel::A, CsfChannel::Rg, CsfChannel::Vy];
        // Phase 9.Z.B: strip pool config (None outside strip mode →
        // single-pass lp_norm_mean; Some(h_body) → row-strip walk).
        let strip_h_body = self.strip_h_body.get();

        // Phase 9.Z.F chunk 4 wiring: shallow levels (k < k_split)
        // dispatch through the strip-major helper using
        // [`StripBandWorkspace`].
        let k_split = if let Some(h_body) = strip_h_body {
            crate::strip::mode_b_k_split(h_body, n_levels as u32) as usize
        } else {
            0
        };

        let mut q_per_ch: Vec<[f32; 3]> = Vec::with_capacity(n_levels);
        let mut accum = if want_diffmap {
            Some(DiffmapAccum::new(w, h))
        } else {
            None
        };

        // Reuse band_ws[0] as the single sequential scratch slot for
        // deep + baseband bands. For shallow bands (k < k_split), the
        // strip-major helper writes into strip_band_ws[0] (we use a
        // single shared slot since we're sequential).
        self.scratch.ensure_band_ws(1);
        if k_split > 0 {
            self.scratch.ensure_strip_band_ws(1);
        }

        for k in 0..n_levels {
            let is_first = k == 0;
            let is_baseband = k == n_levels - 1;
            let band_mul: f32 = if is_first || is_baseband { 1.0 } else { 2.0 };

            let bw = ref_weber[0].bands[k].w;
            let bh = ref_weber[0].bands[k].h;
            let n_px = bw * bh;
            let rho = if is_baseband {
                CSF_BASEBAND_RHO
            } else {
                freqs[k]
            };
            let log_l_bkg_band = &ref_weber[0].log_l_bkg[k];
            debug_assert_eq!(log_l_bkg_band.len(), n_px);

            let logs_row_a = precompute_logs_row(rho, channels[0]);
            let logs_row_rg = precompute_logs_row(rho, channels[1]);
            let logs_row_vy = precompute_logs_row(rho, channels[2]);
            debug_assert_eq!(logs_row_a.len(), N_L_BKG);
            debug_assert_eq!(LOG_L_BKG_AXIS.len(), N_L_BKG);

            let ref_a_band = &ref_weber[0].bands[k].data;
            let ref_rg_band = &ref_weber[1].bands[k].data;
            let ref_vy_band = &ref_weber[2].bands[k].data;
            let dis_a_band = &dist_weber[0].bands[k].data;
            let dis_rg_band = &dist_weber[1].bands[k].data;
            let dis_vy_band = &dist_weber[2].bands[k].data;

            // Shallow strip-major branch: dispatch through the helper.
            if k < k_split && !is_baseband {
                let h_body = strip_h_body.expect("strip mode active");
                let ws = &mut self.scratch.band_ws[0];
                let diffmap_d_out: Option<(&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>)> =
                    if want_diffmap {
                        Some((&mut ws.d_a, &mut ws.d_rg, &mut ws.d_vy))
                    } else {
                        None
                    };
                let sws = &mut self.scratch.strip_band_ws.as_mut().unwrap()[0];
                let q_band = process_shallow_strip_band(
                    sws,
                    ref_a_band,
                    ref_rg_band,
                    ref_vy_band,
                    dis_a_band,
                    dis_rg_band,
                    dis_vy_band,
                    log_l_bkg_band,
                    bw,
                    bh,
                    k,
                    is_first,
                    rho,
                    h_body,
                    k_split as u32,
                    &self.strip_dispatch_counter,
                    diffmap_d_out,
                );
                q_per_ch.push(q_band);
                if let Some(acc) = accum.as_mut() {
                    let ws = &mut self.scratch.band_ws[0];
                    let d_per_ch: [Vec<f32>; 3] = [
                        core::mem::take(&mut ws.d_a),
                        core::mem::take(&mut ws.d_rg),
                        core::mem::take(&mut ws.d_vy),
                    ];
                    accumulate_band_diffmap(acc, &d_per_ch, bw, bh, false, n_levels);
                    let [da, drg, dvy] = d_per_ch;
                    ws.d_a = da;
                    ws.d_rg = drg;
                    ws.d_vy = dvy;
                }
                continue;
            }

            // Full-image deep / baseband path (also the full-mode path
            // when k_split == 0).
            let ws = &mut self.scratch.band_ws[0];

            // Compute T_p + R_p per channel into recycled workspace.
            // Grow-only sizing: keep the high-water length across
            // levels so `resize` can't truncate on smaller levels then
            // memset on every regrow — the kernels overwrite `[..n_px]`
            // fully.
            for v in [
                &mut ws.t_p_a,
                &mut ws.t_p_rg,
                &mut ws.t_p_vy,
                &mut ws.r_p_a,
                &mut ws.r_p_rg,
                &mut ws.r_p_vy,
            ] {
                if v.len() < n_px {
                    v.resize(n_px, 0.0);
                }
            }

            apply_csf_pairs(
                log_l_bkg_band,
                [&logs_row_a, &logs_row_rg, &logs_row_vy],
                [ref_a_band, ref_rg_band, ref_vy_band],
                [dis_a_band, dis_rg_band, dis_vy_band],
                [
                    &mut ws.r_p_a[..n_px],
                    &mut ws.r_p_rg[..n_px],
                    &mut ws.r_p_vy[..n_px],
                ],
                [
                    &mut ws.t_p_a[..n_px],
                    &mut ws.t_p_rg[..n_px],
                    &mut ws.t_p_vy[..n_px],
                ],
                band_mul,
            );

            if is_baseband {
                for v in [&mut ws.d_a, &mut ws.d_rg, &mut ws.d_vy] {
                    if v.len() < n_px {
                        v.resize(n_px, 0.0);
                    }
                }
                apply_csf_diffs(
                    log_l_bkg_band,
                    [&logs_row_a, &logs_row_rg, &logs_row_vy],
                    [ref_a_band, ref_rg_band, ref_vy_band],
                    [dis_a_band, dis_rg_band, dis_vy_band],
                    [
                        &mut ws.d_a[..n_px],
                        &mut ws.d_rg[..n_px],
                        &mut ws.d_vy[..n_px],
                    ],
                );
            } else {
                // mult_mutual_band_into wants `&[Vec<f32>; 3]`. Move
                // t_p / r_p slots out, call, move back.
                let t_p_taken: [Vec<f32>; 3] = [
                    core::mem::take(&mut ws.t_p_a),
                    core::mem::take(&mut ws.t_p_rg),
                    core::mem::take(&mut ws.t_p_vy),
                ];
                let r_p_taken: [Vec<f32>; 3] = [
                    core::mem::take(&mut ws.r_p_a),
                    core::mem::take(&mut ws.r_p_rg),
                    core::mem::take(&mut ws.r_p_vy),
                ];
                mult_mutual_band_into(
                    &t_p_taken,
                    &r_p_taken,
                    bw,
                    bh,
                    &mut ws.d_a,
                    &mut ws.d_rg,
                    &mut ws.d_vy,
                    &mut ws.m_mm_a,
                    &mut ws.m_mm_rg,
                    &mut ws.m_mm_vy,
                    &mut ws.term_a,
                    &mut ws.term_rg,
                    &mut ws.term_vy,
                    &mut ws.pu_h,
                );
                let [t_a, t_rg, t_vy] = t_p_taken;
                let [r_a, r_rg, r_vy] = r_p_taken;
                ws.t_p_a = t_a;
                ws.t_p_rg = t_rg;
                ws.t_p_vy = t_vy;
                ws.r_p_a = r_a;
                ws.r_p_rg = r_rg;
                ws.r_p_vy = r_vy;
            };

            // Spatial pool per channel using the workspace d_*.
            // In strip mode the per-band d arrays are partitioned into
            // row-strips and Σ safe_pow_lp accumulates across strips;
            // bit-identical to lp_norm_mean(..) because the spatial
            // pool is associative under row-order dispatch.
            let q_band = pool_band_3ch(
                &ws.d_a[..n_px],
                &ws.d_rg[..n_px],
                &ws.d_vy[..n_px],
                bw,
                bh,
                k,
                strip_h_body,
                &self.strip_dispatch_counter,
            );
            q_per_ch.push(q_band);

            // Accumulate diffmap. accumulate_band_diffmap takes
            // `&[Vec<f32>; 3]` — move the workspace planes out and back
            // (no clone; capacities persist across calls). `upsample_add`
            // reads only the `[..bw*bh]` band window, so the grow-only
            // tail is never observed.
            if let Some(acc) = accum.as_mut() {
                let d_per_ch: [Vec<f32>; 3] = [
                    core::mem::take(&mut ws.d_a),
                    core::mem::take(&mut ws.d_rg),
                    core::mem::take(&mut ws.d_vy),
                ];
                accumulate_band_diffmap(acc, &d_per_ch, bw, bh, is_baseband, n_levels);
                let [da, drg, dvy] = d_per_ch;
                ws.d_a = da;
                ws.d_rg = drg;
                ws.d_vy = dvy;
            }
        }

        let jod = do_pooling_and_jod_still_3ch(&q_per_ch);
        let diffmap = accum.map(finalize_diffmap);
        (jod, diffmap)
    }

    /// Parallel band loop. Each band runs independently on a rayon
    /// thread; results merge via reduce at the end. Each band gets
    /// its own `BandWorkspace` slot from `self.scratch.band_ws`,
    /// indexed by band id. The Vec<f32> capacities in each slot
    /// persist across calls — no fresh per-band allocation.
    ///
    /// **Chunk 4 wiring (Phase 9.Z.F)**: in strip mode, shallow levels
    /// (`k < k_split`) dispatch to [`process_shallow_strip_band`]
    /// which routes work through strip-shaped
    /// [`StripBandWorkspace`] slots (sized `R_k × bw`, not `bh ×
    /// bw`). Deep levels (`k >= k_split`) and Full mode use the
    /// existing full-image [`BandWorkspace`] path unchanged.
    #[cfg(feature = "parallel")]
    fn fold_bands_parallel(
        &mut self,
        ref_weber: &[WeberPyramid; 3],
        dist_weber: &[WeberPyramid; 3],
        n_levels: usize,
        w: usize,
        h: usize,
        want_diffmap: bool,
    ) -> (f32, Option<Vec<f32>>) {
        use rayon::prelude::*;

        let freqs = band_frequencies(self.ppd, w, h);
        let ppd_freqs: Vec<f32> = freqs.to_vec();
        // Phase 9.Z.B: strip pool config snapshotted before the
        // par_iter_mut borrow takes effect. Each band closure captures
        // these by value (`Option<u32>` is `Copy`) / by reference
        // (`&AtomicU32` is `Sync`).
        let strip_h_body = self.strip_h_body.get();
        let strip_counter = &self.strip_dispatch_counter;

        // Phase 9.Z.F chunk 4 wiring: pick K_SPLIT once for the whole
        // band loop. Shallow levels (k < k_split) dispatch through the
        // strip-major helper; deep levels use the legacy full-image
        // path. In full mode k_split == 0 (no shallow levels).
        let k_split = if let Some(h_body) = strip_h_body {
            crate::strip::mode_b_k_split(h_body, n_levels as u32) as usize
        } else {
            0
        };

        // Grow the per-band workspace vec to at least n_levels and
        // borrow it mutably so each band closure gets its own slot.
        self.scratch.ensure_band_ws(n_levels);
        if k_split > 0 {
            self.scratch.ensure_strip_band_ws(k_split);
        }
        // Split-borrow: shallow indices [0, k_split) use strip_band_ws
        // slots; deep indices [k_split, n_levels) use band_ws slots.
        // Diffmap (if requested) at shallow levels also writes into
        // band_ws[k].d_* for the full-band per-pixel storage that
        // accumulate_band_diffmap expects.
        let (shallow_band_ws, deep_band_ws) =
            self.scratch.band_ws[..n_levels].split_at_mut(k_split);
        let shallow_strip_ws: Option<&mut [StripBandWorkspace]> = if k_split > 0 {
            Some(
                &mut self
                    .scratch
                    .strip_band_ws
                    .as_mut()
                    .expect("ensure_strip_band_ws was called above")[..k_split],
            )
        } else {
            None
        };

        // Each band's result: (q_per_ch, optional accumulated diffmap).
        // Run shallow + deep in parallel via rayon::join so both pools
        // make progress; within each, par_iter_mut over its band slots.
        let n_deep = n_levels - k_split;

        let process_deep_band =
            |k_deep_local: usize, ws: &mut BandWorkspace| -> ([f32; 3], Option<DiffmapAccum>) {
                let k = k_split + k_deep_local;
                let is_first = k == 0;
                let is_baseband = k == n_levels - 1;
                let band_mul: f32 = if is_first || is_baseband { 1.0 } else { 2.0 };
                let rho = if is_baseband {
                    CSF_BASEBAND_RHO
                } else {
                    ppd_freqs[k]
                };
                let bw = ref_weber[0].bands[k].w;
                let bh = ref_weber[0].bands[k].h;
                let n_px = bw * bh;
                let log_l_bkg_band = &ref_weber[0].log_l_bkg[k];
                debug_assert_eq!(log_l_bkg_band.len(), n_px);

                let logs_row_a = precompute_logs_row(rho, CsfChannel::A);
                let logs_row_rg = precompute_logs_row(rho, CsfChannel::Rg);
                let logs_row_vy = precompute_logs_row(rho, CsfChannel::Vy);
                debug_assert_eq!(logs_row_a.len(), N_L_BKG);

                let ref_a_band = &ref_weber[0].bands[k].data;
                let ref_rg_band = &ref_weber[1].bands[k].data;
                let ref_vy_band = &ref_weber[2].bands[k].data;
                let dis_a_band = &dist_weber[0].bands[k].data;
                let dis_rg_band = &dist_weber[1].bands[k].data;
                let dis_vy_band = &dist_weber[2].bands[k].data;

                // Grow-only sizing: keep the high-water length across
                // bands so `resize` can't truncate then memset on
                // every regrow — the kernels overwrite `[..n_px]`.
                if is_baseband {
                    for v in [&mut ws.d_a, &mut ws.d_rg, &mut ws.d_vy] {
                        if v.len() < n_px {
                            v.resize(n_px, 0.0);
                        }
                    }
                    apply_csf_diffs(
                        log_l_bkg_band,
                        [&logs_row_a, &logs_row_rg, &logs_row_vy],
                        [ref_a_band, ref_rg_band, ref_vy_band],
                        [dis_a_band, dis_rg_band, dis_vy_band],
                        [
                            &mut ws.d_a[..n_px],
                            &mut ws.d_rg[..n_px],
                            &mut ws.d_vy[..n_px],
                        ],
                    );
                } else {
                    for v in [
                        &mut ws.t_p_a,
                        &mut ws.t_p_rg,
                        &mut ws.t_p_vy,
                        &mut ws.r_p_a,
                        &mut ws.r_p_rg,
                        &mut ws.r_p_vy,
                    ] {
                        if v.len() < n_px {
                            v.resize(n_px, 0.0);
                        }
                    }
                    apply_csf_pairs(
                        log_l_bkg_band,
                        [&logs_row_a, &logs_row_rg, &logs_row_vy],
                        [ref_a_band, ref_rg_band, ref_vy_band],
                        [dis_a_band, dis_rg_band, dis_vy_band],
                        [
                            &mut ws.r_p_a[..n_px],
                            &mut ws.r_p_rg[..n_px],
                            &mut ws.r_p_vy[..n_px],
                        ],
                        [
                            &mut ws.t_p_a[..n_px],
                            &mut ws.t_p_rg[..n_px],
                            &mut ws.t_p_vy[..n_px],
                        ],
                        band_mul,
                    );
                    let t_p_taken: [Vec<f32>; 3] = [
                        core::mem::take(&mut ws.t_p_a),
                        core::mem::take(&mut ws.t_p_rg),
                        core::mem::take(&mut ws.t_p_vy),
                    ];
                    let r_p_taken: [Vec<f32>; 3] = [
                        core::mem::take(&mut ws.r_p_a),
                        core::mem::take(&mut ws.r_p_rg),
                        core::mem::take(&mut ws.r_p_vy),
                    ];
                    mult_mutual_band_into(
                        &t_p_taken,
                        &r_p_taken,
                        bw,
                        bh,
                        &mut ws.d_a,
                        &mut ws.d_rg,
                        &mut ws.d_vy,
                        &mut ws.m_mm_a,
                        &mut ws.m_mm_rg,
                        &mut ws.m_mm_vy,
                        &mut ws.term_a,
                        &mut ws.term_rg,
                        &mut ws.term_vy,
                        &mut ws.pu_h,
                    );
                    let [t_a, t_rg, t_vy] = t_p_taken;
                    let [r_a, r_rg, r_vy] = r_p_taken;
                    ws.t_p_a = t_a;
                    ws.t_p_rg = t_rg;
                    ws.t_p_vy = t_vy;
                    ws.r_p_a = r_a;
                    ws.r_p_rg = r_rg;
                    ws.r_p_vy = r_vy;
                }

                let q_band = pool_band_3ch(
                    &ws.d_a[..n_px],
                    &ws.d_rg[..n_px],
                    &ws.d_vy[..n_px],
                    bw,
                    bh,
                    k,
                    strip_h_body,
                    strip_counter,
                );

                let band_accum = if want_diffmap {
                    let mut acc = DiffmapAccum::new(w, h);
                    let d_per_ch: [Vec<f32>; 3] = [
                        core::mem::take(&mut ws.d_a),
                        core::mem::take(&mut ws.d_rg),
                        core::mem::take(&mut ws.d_vy),
                    ];
                    accumulate_band_diffmap(&mut acc, &d_per_ch, bw, bh, is_baseband, n_levels);
                    let [da, drg, dvy] = d_per_ch;
                    ws.d_a = da;
                    ws.d_rg = drg;
                    ws.d_vy = dvy;
                    Some(acc)
                } else {
                    None
                };

                (q_band, band_accum)
            };

        let process_shallow_band = |k: usize,
                                    sws: &mut StripBandWorkspace,
                                    bws_for_diff: &mut BandWorkspace|
         -> ([f32; 3], Option<DiffmapAccum>) {
            debug_assert!(k < k_split);
            // Shallow strip bands are never the baseband (k_split's
            // design table caps it at log2(h_body / 12) + 1, well
            // below n_levels - 1 for realistic h_body).
            debug_assert!(
                k != n_levels - 1,
                "k_split should never include the baseband"
            );
            let is_first = k == 0;
            let rho = ppd_freqs[k];
            let bw = ref_weber[0].bands[k].w;
            let bh = ref_weber[0].bands[k].h;

            let ref_a_band = &ref_weber[0].bands[k].data;
            let ref_rg_band = &ref_weber[1].bands[k].data;
            let ref_vy_band = &ref_weber[2].bands[k].data;
            let dis_a_band = &dist_weber[0].bands[k].data;
            let dis_rg_band = &dist_weber[1].bands[k].data;
            let dis_vy_band = &dist_weber[2].bands[k].data;
            let log_l_bkg_band = &ref_weber[0].log_l_bkg[k];

            let h_body = strip_h_body.expect("strip mode active when processing shallow band");

            // For diffmap, allocate the full-band d_* in the BandWorkspace
            // so accumulate_band_diffmap can read them. Pass references
            // to process_shallow_strip_band, which writes per-strip body
            // rows into them.
            let diffmap_d_out: Option<(&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>)> =
                if want_diffmap {
                    Some((
                        &mut bws_for_diff.d_a,
                        &mut bws_for_diff.d_rg,
                        &mut bws_for_diff.d_vy,
                    ))
                } else {
                    None
                };

            let q_band = process_shallow_strip_band(
                sws,
                ref_a_band,
                ref_rg_band,
                ref_vy_band,
                dis_a_band,
                dis_rg_band,
                dis_vy_band,
                log_l_bkg_band,
                bw,
                bh,
                k,
                is_first,
                rho,
                h_body,
                k_split as u32,
                strip_counter,
                diffmap_d_out,
            );

            let band_accum = if want_diffmap {
                let mut acc = DiffmapAccum::new(w, h);
                let d_per_ch: [Vec<f32>; 3] = [
                    core::mem::take(&mut bws_for_diff.d_a),
                    core::mem::take(&mut bws_for_diff.d_rg),
                    core::mem::take(&mut bws_for_diff.d_vy),
                ];
                accumulate_band_diffmap(&mut acc, &d_per_ch, bw, bh, false, n_levels);
                let [da, drg, dvy] = d_per_ch;
                bws_for_diff.d_a = da;
                bws_for_diff.d_rg = drg;
                bws_for_diff.d_vy = dvy;
                Some(acc)
            } else {
                None
            };

            (q_band, band_accum)
        };

        // Run shallow + deep band-fold halves in parallel via rayon::join.
        // Each half does its own par_iter_mut over its band slot vector.
        type BandFold = ([f32; 3], Option<DiffmapAccum>);
        let (shallow_results, deep_results): (Vec<BandFold>, Vec<BandFold>) = rayon::join(
            || {
                if k_split == 0 {
                    return Vec::new();
                }
                // shallow_strip_ws is Some when k_split > 0
                let sws_slice = shallow_strip_ws.expect("shallow_strip_ws Some when k_split > 0");
                // Zip strip_band_ws[k] with shallow_band_ws[k] (the per-band
                // BandWorkspace slot, used only for full-band diffmap d_*
                // storage when diffmap is requested).
                sws_slice
                    .par_iter_mut()
                    .zip(shallow_band_ws.par_iter_mut())
                    .enumerate()
                    .map(|(k, (sws, bws))| process_shallow_band(k, sws, bws))
                    .collect()
            },
            || {
                if n_deep == 0 {
                    return Vec::new();
                }
                deep_band_ws
                    .par_iter_mut()
                    .enumerate()
                    .map(|(k_deep_local, ws)| process_deep_band(k_deep_local, ws))
                    .collect()
            },
        );

        let band_results: Vec<([f32; 3], Option<DiffmapAccum>)> =
            shallow_results.into_iter().chain(deep_results).collect();

        let q_per_ch: Vec<[f32; 3]> = band_results.iter().map(|(q, _)| *q).collect();

        let merged_accum = if want_diffmap {
            // Reduce the per-band per-pixel-per-channel accumulators by
            // summing each channel plane.
            let mut merged = DiffmapAccum::new(w, h);
            for (_, opt_acc) in &band_results {
                if let Some(acc) = opt_acc {
                    for c in 0..3 {
                        for i in 0..w * h {
                            merged.channels[c][i] += acc.channels[c][i];
                        }
                    }
                }
            }
            Some(merged)
        } else {
            None
        };

        let jod = do_pooling_and_jod_still_3ch(&q_per_ch);
        let diffmap = merged_accum.map(finalize_diffmap);
        (jod, diffmap)
    }

    /// Drop the warm reference cache. The scratch buffers themselves
    /// are NOT freed — only the `warm_active` flag is cleared so the
    /// next `score_with_warm_ref` call returns `NoWarmReference`.
    pub fn drop_warm_reference(&mut self) {
        self.warm_active = false;
    }

    /// Whether a warm reference is currently cached.
    pub fn has_reference(&self) -> bool {
        self.warm_active
    }

    /// Strip-mode score: walks the band-fold's spatial Minkowski pool
    /// in horizontal slabs of `(strip_h_body >> k).max(1)` rows per
    /// band. Returns the same JOD as [`Self::score`] **bit-identically
    /// in row-order f32 add sequence** — the spatial pool is
    /// associative across strips, and the walker dispatches strips
    /// top-down so the accumulator sees the same `acc += x_i`
    /// sequence as the single-pass `lp_norm_mean` call.
    ///
    /// # Status (Phase 9.Z.B / task #124)
    ///
    /// This method ports the GPU's shipped strip pool walker — the
    /// "Phase 3 Approach B incremental landing" documented at
    /// `crates/cvvdp-gpu/docs/STRIP_PROCESSING.md:281-320`. **Like the
    /// GPU today, only the pool stage iterates in strips; the rest of
    /// the pipeline (weber pyramid build, CSF, masking, mult-mutual)
    /// stays full-image-sized.** Memory impact: zero. The walker is
    /// load-bearing for the parity invariant — once the per-strip
    /// pyramid kernels ship (multi-day kernel work, see GPU notes),
    /// the same outer-walker geometry holds.
    ///
    /// The `mode_b_k_split` / `mode_b_strip_h_at_level`
    /// helpers are wired but unused at the pool stage (the pool walker
    /// uses the simpler `body_at_k = (h_body >> k).max(1)` rule because
    /// the pool stage doesn't reflect-across-rows; it's a pure
    /// elementwise sum). They become load-bearing when the per-strip
    /// pyramid kernels land — which is when the K_SPLIT decision
    /// gates allocation of strip-vs-full-image buffers per level.
    ///
    /// # Parameters
    ///
    /// * `strip_h_body` — strip body height at scale 0. Must be a
    ///   positive power of two.
    ///   Use the default of 512 when unsure.
    pub fn score_strip(
        &mut self,
        ref_srgb: &[u8],
        dist_srgb: &[u8],
        strip_h_body: u32,
    ) -> Result<f32> {
        if !crate::strip::is_valid_strip_h_body(strip_h_body) {
            return Err(Error::InvalidImageSize {
                width: strip_h_body,
                height: 0,
            });
        }
        self.check_srgb(ref_srgb)?;
        self.check_srgb(dist_srgb)?;

        // Phase 9.Z.F Path A: swap to strip-shape Scratch on first strip
        // call (or re-config if h_body changes). The strip-major
        // dispatcher writes per-strip weber data on-the-fly and never
        // resizes the strip-shape buffers back to full-image, so the
        // persistent weber slot footprint drops from ~96 B/px to a few
        // B/px (deep levels only).
        self.ensure_strip_scratch(strip_h_body);
        self.strip_h_body.set(Some(strip_h_body));
        self.warm_active = false;
        let display = self.params.display;
        let (ra, rrg, rvy, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
        srgb_to_dkl_planar(ref_srgb, self.width, self.height, display, ra, rrg, rvy);
        srgb_to_dkl_planar(dist_srgb, self.width, self.height, display, da, drg, dvy);
        let result = self
            .score_internal_strip(false, strip_h_body)
            .map(|(j, _)| j);
        self.strip_h_body.set(None);
        result
    }

    /// Strip-mode score against the warm reference. See
    /// [`Self::score_strip`] for the walker contract.
    ///
    /// Phase 9.Z.B: walks the spatial pool in row-strips. Bit-identical
    /// to [`Self::score_with_warm_ref`] under row-order dispatch.
    ///
    /// **Phase 9.Z.F Path A**: when the scorer was constructed via
    /// `Cvvdp::new_strip` AND `warm_reference` was called on this strip
    /// scorer, the warm cache holds the ref gauss pyramid (not the
    /// full weber pyramid). This method routes through a strip-major
    /// dispatcher that reads from the cached ref gauss + builds dist
    /// gauss + per-strip weber bands on-the-fly. Saves ~600 MB at 16 MP
    /// vs the legacy warm-weber path.
    pub fn score_with_warm_ref_strip(
        &mut self,
        dist_srgb: &[u8],
        strip_h_body: u32,
    ) -> Result<f32> {
        if !crate::strip::is_valid_strip_h_body(strip_h_body) {
            return Err(Error::InvalidImageSize {
                width: strip_h_body,
                height: 0,
            });
        }
        if !self.warm_active {
            return Err(Error::NoWarmReference);
        }

        if self.strip_scratch_h_body == Some(strip_h_body) {
            // Strip-mode warm path: cached ref gauss + fresh dist gauss + strip dispatch.
            self.check_srgb(dist_srgb)?;
            let display = self.params.display;
            // Re-allocate DKL planes (they were dropped by warm_reference).
            self.scratch.dist_a.resize(self.width * self.height, 0.0);
            self.scratch.dist_rg.resize(self.width * self.height, 0.0);
            self.scratch.dist_vy.resize(self.width * self.height, 0.0);
            let (_, _, _, da, drg, dvy) = scratch_dkl_planes(&mut self.scratch);
            srgb_to_dkl_planar(dist_srgb, self.width, self.height, display, da, drg, dvy);
            self.strip_h_body.set(Some(strip_h_body));
            let result = self
                .score_internal_strip_with_warm(false, strip_h_body)
                .map(|(j, _)| j);
            self.strip_h_body.set(None);
            return result;
        }

        // Fallback to legacy path (warm_active set via the legacy code
        // path before strip-mode reconfig — or strip_scratch_h_body
        // doesn't match). Stays on the pool-walker-only strip approach.
        self.strip_h_body.set(Some(strip_h_body));
        let result = self.score_with_warm_ref(dist_srgb);
        self.strip_h_body.set(None);
        result
    }

    /// Swap `self.scratch` to `Scratch::new_strip` if not already in strip
    /// mode at this `h_body`. Tracks the configured h_body so subsequent
    /// calls at the same h_body reuse the existing allocator.
    fn ensure_strip_scratch(&mut self, h_body: u32) {
        // If we've already configured strip scratch at this h_body, no-op.
        if self.strip_scratch_h_body == Some(h_body) {
            return;
        }
        let n_levels = crate::pyramid::band_frequencies(self.ppd, self.width, self.height).len();
        self.scratch = Scratch::new_strip(self.width, self.height, n_levels, h_body);
        self.strip_scratch_h_body = Some(h_body);
        self.warm_active = false; // any cached warm-ref state is now stale (scratch was replaced)
    }

    /// Cumulative number of strip-iteration dispatches since this
    /// `Cvvdp` was constructed (or [`Self::reset_strip_dispatch_counter`]
    /// was last called). Each strip dispatched in `pool_band_3ch`
    /// increments by 3 (mirrors the GPU's single-launch-covers-3-
    /// channels dispatch).
    ///
    /// Not part of the stable public API — exposed via `#[doc(hidden)]`
    /// for tests asserting the walker partitions at large sizes.
    /// Mirrors `cvvdp_gpu::Cvvdp::strip_dispatch_counter`.
    #[doc(hidden)]
    pub fn strip_dispatch_counter(&self) -> u32 {
        self.strip_dispatch_counter
            .load(core::sync::atomic::Ordering::Relaxed)
    }

    /// Reset the strip-dispatch counter to 0. Use between sub-tests
    /// that want to assert partition counts independently. Mirrors
    /// `cvvdp_gpu::Cvvdp::reset_strip_dispatch_counter`.
    #[doc(hidden)]
    pub fn reset_strip_dispatch_counter(&self) {
        self.strip_dispatch_counter
            .store(0, core::sync::atomic::Ordering::Relaxed);
    }

    /// Score from `zenpixels::PixelView` references — converts the
    /// input to the `RGB8_SRGB` descriptor first via
    /// `zenpixels_convert`, then dispatches to [`Cvvdp::score`].
    ///
    /// Use this when the caller already holds a `PixelView` (e.g.
    /// from a decoder / processor that emits zenpixels-typed
    /// pixel data). For raw `&[u8]` callers, prefer `score` to
    /// skip the trivial copy.
    #[cfg(feature = "pixels")]
    pub fn score_pixels(
        &mut self,
        reference: zenpixels::PixelView<'_>,
        distorted: zenpixels::PixelView<'_>,
    ) -> Result<f32> {
        let ref_buf = to_srgb_rgb8(&reference, self.width as u32, self.height as u32)?;
        let dis_buf = to_srgb_rgb8(&distorted, self.width as u32, self.height as u32)?;
        self.score(&ref_buf, &dis_buf)
    }
}

#[cfg(feature = "pixels")]
fn to_srgb_rgb8(s: &zenpixels::PixelView<'_>, expected_w: u32, expected_h: u32) -> Result<Vec<u8>> {
    if s.width() != expected_w || s.height() != expected_h {
        let expected = (expected_w as usize) * (expected_h as usize) * 3;
        let got = (s.width() as usize) * (s.height() as usize) * 3;
        return Err(Error::DimensionMismatch { expected, got });
    }
    let target = &zenpixels::PixelFormat::RGB8_SRGB;
    if s.format() == target {
        return s
            .to_contiguous_bytes()
            .map(|c| c.into_owned())
            .map_err(|_| Error::DimensionMismatch {
                expected: (expected_w as usize) * (expected_h as usize) * 3,
                got: (s.width() as usize) * (s.height() as usize) * 3,
            });
    }
    convert_to_srgb_rgb8(s, target).map_err(|_| Error::DimensionMismatch {
        expected: (expected_w as usize) * (expected_h as usize) * 3,
        got: (s.width() as usize) * (s.height() as usize) * 3,
    })
}

#[cfg(feature = "pixels")]
fn convert_to_srgb_rgb8(
    s: &zenpixels::PixelView<'_>,
    target: &zenpixels::PixelFormat,
) -> core::result::Result<Vec<u8>, zenpixels_convert::ConvertError> {
    use zenpixels_convert::{ConvertPolicy, RowPlan};
    let policy = ConvertPolicy::permissive();
    let plan = RowPlan::build(s.format(), target, &policy, None).map_err(|e| e.decompose().0)?;
    let w = s.width();
    let h = s.height();
    let row_bytes = (w as usize) * target.layout().bytes_per_pixel();
    let mut out = alloc::vec![0u8; row_bytes * (h as usize)];
    for y in 0..h {
        let src_row = s.row(y);
        let start = (y as usize) * row_bytes;
        let dst_row = &mut out[start..start + row_bytes];
        plan.convert_row(src_row, dst_row, w)
            .map_err(|e| e.decompose().0)?;
    }
    Ok(out)
}

/// 6-tuple of `&mut Vec<f32>` over the per-side DKL plane scratch
/// slots in `Scratch` — returned by `scratch_dkl_planes` and only
/// used at the entry point of each scoring path.
type ScratchDklPlanesMut<'a> = (
    &'a mut Vec<f32>,
    &'a mut Vec<f32>,
    &'a mut Vec<f32>,
    &'a mut Vec<f32>,
    &'a mut Vec<f32>,
    &'a mut Vec<f32>,
);

/// Helper for `score()` to obtain the 6 plane scratches from
/// `Scratch` as separate `&mut Vec<f32>`. Required because Rust's
/// borrow checker rejects 6 simultaneous `&mut` of `self.scratch.*`
/// directly through field projection on a single line in some
/// configurations; this helper makes the split-borrow explicit.
fn scratch_dkl_planes(scratch: &mut Scratch) -> ScratchDklPlanesMut<'_> {
    (
        &mut scratch.ref_a,
        &mut scratch.ref_rg,
        &mut scratch.ref_vy,
        &mut scratch.dist_a,
        &mut scratch.dist_rg,
        &mut scratch.dist_vy,
    )
}

// Tiny shim — keep clippy quiet about unused.
#[allow(dead_code)]
const _: () = {
    let _ = BETA_BAND;
    let _ = BETA_CH;
    let _ = IMAGE_INT;
    let _ = PER_CH_W;
    let _ = BASEBAND_W;
};

/// Spatial Minkowski pool for one band, 3 channels.
///
/// In Full mode (`strip_h_body == None`) this is a direct three-call
/// `lp_norm_mean(&d, BETA_SPATIAL)` per channel — bit-identical to the
/// pre-Phase-9.Z.B behavior. In Strip mode (`strip_h_body == Some(hb)`)
/// the band's `d_*` arrays are partitioned into row-strips of
/// `(hb >> k).max(1)` rows where `k` is the band's pyramid level;
/// each strip's `Σ safe_pow_lp` accumulates into a per-channel
/// [`crate::strip::LpNormAccumulator`] which is finalized after the
/// last strip.
///
/// **Bit-identical to single-pass `lp_norm_mean`** because the
/// spatial pool is associative and the strips are dispatched in
/// row-order (the same `acc += x_i` sequence as the single-pass call).
/// See `crate::strip::LpNormAccumulator` doc for the proof.
///
/// `bw` is the band width (so a strip of `s` rows is `s * bw` pixels).
/// `bh` is the band height (so total pixels per channel = `bw * bh`).
/// `k` is the band's pyramid level (0 = finest); used as the right-
/// shift exponent for the scale-0 `h_body` so the band-local strip
/// body matches the GPU's `(strip_h_body >> k).max(1)` rule.
/// `strip_counter` is incremented by 3 per strip dispatched (one count
/// per channel, mirroring the GPU's `pool_band_3ch_offset_kernel`
/// dispatch where each launch covers all 3 channels of one slab).
fn pool_band_3ch(
    d_a: &[f32],
    d_rg: &[f32],
    d_vy: &[f32],
    bw: usize,
    bh: usize,
    k: usize,
    strip_h_body: Option<u32>,
    strip_counter: &core::sync::atomic::AtomicU32,
) -> [f32; 3] {
    let Some(h_body) = strip_h_body else {
        // Full mode: three interleaved sequential accumulators —
        // bit-identical to three `lp_norm_mean` calls (each chain's
        // add order is unchanged), ~3× the throughput on the
        // add-latency-bound pass.
        return lp_norm_mean3(d_a, d_rg, d_vy, BETA_SPATIAL);
    };

    // Strip mode: per-band strip body at this level.
    // Mirrors GPU pipeline.rs:7840:
    //   `let strip_h_at_band = (strip_h_body >> k).max(1);`
    let strip_h_at_band = crate::strip::strip_h_at_band(h_body, k as u32) as usize;
    let n_strips = if bh <= strip_h_at_band {
        1
    } else {
        bh.div_ceil(strip_h_at_band)
    };

    let mut acc_a = crate::strip::LpNormAccumulator::default();
    let mut acc_rg = crate::strip::LpNormAccumulator::default();
    let mut acc_vy = crate::strip::LpNormAccumulator::default();
    let mut strips_dispatched: u32 = 0;
    for s in 0..n_strips {
        let row_start = s * strip_h_at_band;
        let row_count = (bh - row_start).min(strip_h_at_band);
        let start = row_start * bw;
        let end = start + row_count * bw;
        acc_a.accumulate_slab(&d_a[start..end], BETA_SPATIAL);
        acc_rg.accumulate_slab(&d_rg[start..end], BETA_SPATIAL);
        acc_vy.accumulate_slab(&d_vy[start..end], BETA_SPATIAL);
        // Mirror the GPU's "one launch per (level, strip) covers all
        // 3 channels in a single kernel". Counter increment is 3 per
        // strip so tests can sanity-check both partitioning AND
        // channel-fold count.
        strips_dispatched = strips_dispatched.saturating_add(3);
    }
    strip_counter.fetch_add(strips_dispatched, core::sync::atomic::Ordering::Relaxed);
    [
        acc_a.finalize(BETA_SPATIAL),
        acc_rg.finalize(BETA_SPATIAL),
        acc_vy.finalize(BETA_SPATIAL),
    ]
}

/// Chunk 4 wiring (Phase 9.Z.F): process one shallow non-baseband band
/// in strip-major mode using a strip-shaped [`StripBandWorkspace`]
/// instead of the full-image-sized [`BandWorkspace`].
///
/// **Memory contract.** All per-band CSF + masking transients
/// (`t_p_*`, `r_p_*`, `m_mm_*`, `term_*`, `pu_h`, `d_*`) live in the
/// caller-owned [`StripBandWorkspace`], sized at `n_strip = strip_window_h
/// × bw` instead of `bh × bw`. For a 4096² source at level 0 with
/// h_body = 512, strip_window_h is `≤ 512 + 2·8 = 528` rows, ~7.7×
/// smaller than the full band's 4096 rows.
///
/// **Bit-identical to full-mode for body output.** The strip walker
/// dispatches strips in row-order (`s = 0, 1, 2, ...`), each strip
/// holding `[top_global, bot_global)` rows of the full-image
/// `ref_*_band` / `dis_*_band` / `log_l_bkg_band` (just sliced). The
/// per-pixel CSF + masking chain is run on the strip buffer, with the
/// key invariant that **`gaussian_blur_sigma3_simd` on the strip
/// buffer produces bit-identical body row output to the same SIMD
/// call on the full band** — because:
///
/// 1. All body rows in a strip with `halo_band ≥ 6` halo on both sides
///    land in the SIMD interior region `[6, strip_h - 6)`, where the
///    SIMD path uses direct reads (no reflection). The 13-tap window
///    around each body row reads strip-buffer rows that correspond
///    exactly to the same logical rows as the full-image SIMD would
///    read at the matching logical y.
/// 2. For edge strips (top or bottom of the band), the strip's clamped
///    halo (0 on the edge side) means some body rows fall in the
///    SIMD scalar boundary region (rows `[0, 6) ∪ [strip_h-6,
///    strip_h)`). The scalar boundary code uses `reflect_pu_idx(y +
///    t - 6, strip_h)`. For the top edge (`body_off = 0`,
///    `top_halo = 0`), negative indices reflect into positive indices
///    `0..6` — exactly the strip's top body rows = logical rows
///    `0..6` — same result as full-image reflection. For the bottom
///    edge (`bot_global = bh`, `bot_halo = 0`), out-of-range indices
///    reflect into rows `strip_h - 2..strip_h - 7` — corresponding to
///    logical rows `bh - 2..bh - 7` — same as full-image reflection.
///    The strip and full reflections commute with the
///    `top_global` offset translation.
///
/// **Per-strip pool accumulation.** Each strip's body rows feed a
/// per-channel [`LpNormAccumulator`]; after the last strip we finalize
/// to per-channel `q`. Bit-identical to single-pass `lp_norm_mean`
/// over the full-band d array because the spatial Minkowski pool is
/// associative under row-order dispatch (see [`LpNormAccumulator`]).
///
/// **Diffmap support.** When `diffmap_d_out` is `Some`, the function
/// also writes the per-strip body's d values back into the full-band
/// d_a/rg/vy buffers at the body row range, so the caller can run
/// [`accumulate_band_diffmap`] afterwards on the full-band data.
/// When `None`, no full-band d storage is needed — only the
/// strip-sized [`StripBandWorkspace::d_*`] is written.
///
/// **Caller invariants.**
/// - `sws.t_p_*` / `r_p_*` / `m_mm_*` / `term_*` / `d_*` are resized
///   internally to fit `n_strip`.
/// - `ref_*_band`, `dis_*_band`, `log_l_bkg_band` have length `bw * bh`.
/// - `k < k_split` (this function is for SHALLOW levels only).
/// - `h_body` is a positive power of 2.
#[allow(clippy::too_many_arguments)]
fn process_shallow_strip_band(
    sws: &mut StripBandWorkspace,
    ref_a_band: &[f32],
    ref_rg_band: &[f32],
    ref_vy_band: &[f32],
    dis_a_band: &[f32],
    dis_rg_band: &[f32],
    dis_vy_band: &[f32],
    log_l_bkg_band: &[f32],
    bw: usize,
    bh: usize,
    k: usize,
    is_first: bool,
    rho: f32,
    h_body: u32,
    k_split: u32,
    strip_counter: &core::sync::atomic::AtomicU32,
    diffmap_d_out: Option<(&mut Vec<f32>, &mut Vec<f32>, &mut Vec<f32>)>,
) -> [f32; 3] {
    debug_assert_eq!(ref_a_band.len(), bw * bh);
    debug_assert_eq!(log_l_bkg_band.len(), bw * bh);

    let halo_band = mode_b_halo_at_level(k as u32, k_split) as usize;
    let strip_h_at_band = crate::strip::strip_h_at_band(h_body, k as u32) as usize;
    let n_strips = if bh <= strip_h_at_band {
        1
    } else {
        bh.div_ceil(strip_h_at_band)
    };

    // Size the workspace to the max strip window any iteration will need.
    // For interior strips: strip_h_at_band + 2*halo_band rows.
    // For edge strips: less (clamped halo). Sizing to max keeps the
    // allocation stable across iterations.
    let max_window_h = strip_h_at_band + 2 * halo_band;
    let max_window_h = max_window_h.min(bh);
    let n_strip = bw * max_window_h;
    sws.ensure_strip_sized(n_strip);

    // Optionally clear the full-band diffmap d output. Caller provides
    // pre-sized full-band Vecs.
    let mut diffmap_d_out = diffmap_d_out;
    if let Some((d_a_full, d_rg_full, d_vy_full)) = diffmap_d_out.as_mut() {
        let n_full = bw * bh;
        d_a_full.clear();
        d_a_full.resize(n_full, 0.0);
        d_rg_full.clear();
        d_rg_full.resize(n_full, 0.0);
        d_vy_full.clear();
        d_vy_full.resize(n_full, 0.0);
    }

    // Per-band CSF row constants.
    let channels = [CsfChannel::A, CsfChannel::Rg, CsfChannel::Vy];
    let logs_row_a = precompute_logs_row(rho, channels[0]);
    let logs_row_rg = precompute_logs_row(rho, channels[1]);
    let logs_row_vy = precompute_logs_row(rho, channels[2]);
    let band_mul: f32 = if is_first { 1.0 } else { 2.0 };

    // Masking constants (hoisted from mult_mutual_band_into).
    const SAFE_EPS: f32 = 1e-5;
    let mask_c_lin: f32 = 10.0_f32.powf(MASK_C);
    let q_a = MASK_Q[0];
    let q_rg = MASK_Q[1];
    let q_vy = MASK_Q[2];
    let eps_qa = SAFE_EPS.powf(q_a);
    let eps_qrg = SAFE_EPS.powf(q_rg);
    let eps_qvy = SAFE_EPS.powf(q_vy);
    let xcm00 = XCM_3X3[0][0];
    let xcm10 = XCM_3X3[1][0];
    let xcm20 = XCM_3X3[2][0];
    let xcm01 = XCM_3X3[0][1];
    let xcm11 = XCM_3X3[1][1];
    let xcm21 = XCM_3X3[2][1];
    let xcm02 = XCM_3X3[0][2];
    let xcm12 = XCM_3X3[1][2];
    let xcm22 = XCM_3X3[2][2];
    let p = MASK_P;
    let eps_p = SAFE_EPS.powf(p);
    let d_max_lin: f32 = 10.0_f32.powf(D_MAX);

    let mut acc_a = LpNormAccumulator::default();
    let mut acc_rg = LpNormAccumulator::default();
    let mut acc_vy = LpNormAccumulator::default();
    let mut strips_dispatched: u32 = 0;

    for s in 0..n_strips {
        let body_off = s * strip_h_at_band;
        let body_h = (bh - body_off).min(strip_h_at_band);
        let top_global = body_off.saturating_sub(halo_band);
        let bot_global = (body_off + body_h + halo_band).min(bh);
        let strip_window_h = bot_global - top_global;
        let body_row_in_strip = body_off - top_global; // 0 at top edge, halo_band interior

        let n_strip_window = bw * strip_window_h;

        // Step 1: slice ref_*/dis_*/log_l_bkg into strip-shaped buffers.
        // Use sws.t_p_a as the temp slot for ref_a, sws.t_p_rg for ref_rg,
        // sws.t_p_vy for ref_vy, sws.r_p_a/rg/vy for dis_*. (Later we'll
        // overwrite these with CSF outputs.)
        //
        // Actually simpler: just copy. We need to compute T_p / R_p in
        // sws.t_p_*/r_p_* anyway, and we read from full-band slices for
        // CSF input. So no need to copy band data first — CSF reads from
        // ref_*_band[top_global*bw .. bot_global*bw] directly.

        // Step 2: CSF apply per-pixel over the strip window. Writes into
        // sws.t_p_*/r_p_* at indices [0, n_strip_window).
        apply_csf_pairs(
            &log_l_bkg_band[top_global * bw..bot_global * bw],
            [&logs_row_a, &logs_row_rg, &logs_row_vy],
            [
                &ref_a_band[top_global * bw..bot_global * bw],
                &ref_rg_band[top_global * bw..bot_global * bw],
                &ref_vy_band[top_global * bw..bot_global * bw],
            ],
            [
                &dis_a_band[top_global * bw..bot_global * bw],
                &dis_rg_band[top_global * bw..bot_global * bw],
                &dis_vy_band[top_global * bw..bot_global * bw],
            ],
            [
                &mut sws.r_p_a[..n_strip_window],
                &mut sws.r_p_rg[..n_strip_window],
                &mut sws.r_p_vy[..n_strip_window],
            ],
            [
                &mut sws.t_p_a[..n_strip_window],
                &mut sws.t_p_rg[..n_strip_window],
                &mut sws.t_p_vy[..n_strip_window],
            ],
            band_mul,
        );

        // Step 3: mult_mutual chain on strip buffers. The PU blur uses
        // gaussian_blur_sigma3_simd on the strip dim. For interior body
        // rows in SIMD-interior region [6, strip_window_h - 6), this is
        // bit-identical to the same SIMD on the full-band. For edge
        // strips with clamped halo, the SIMD scalar boundary's reflection
        // against strip_window_h commutes with the top_global offset
        // translation, producing the same per-row values as full-band
        // SIMD.

        // Step 3.1: M_mm_raw = min(|T|, |R|).
        for i in 0..n_strip_window {
            let ta = sws.t_p_a[i].abs();
            let ra = sws.r_p_a[i].abs();
            sws.m_mm_a[i] = ta.min(ra);
            let trg = sws.t_p_rg[i].abs();
            let rrg = sws.r_p_rg[i].abs();
            sws.m_mm_rg[i] = trg.min(rrg);
            let tvy = sws.t_p_vy[i].abs();
            let rvy = sws.r_p_vy[i].abs();
            sws.m_mm_vy[i] = tvy.min(rvy);
        }

        // Step 3.2: PU blur per channel using SIMD on the strip buffer.
        // gaussian_blur_sigma3_simd expects bw > PU_PADSIZE && bh >
        // PU_PADSIZE. For shallow levels we should always satisfy that
        // by the k_split design table. Use the no-blur fallback in
        // edge cases.
        if bw > PU_PADSIZE && strip_window_h > PU_PADSIZE {
            // SIMD H+V blur on the strip. h_pass = sws.pu_h.
            // term_a/rg/vy gets the blurred output.
            gaussian_blur_sigma3_simd(
                &sws.m_mm_a[..n_strip_window],
                bw,
                strip_window_h,
                &mut sws.pu_h,
                &mut sws.term_a,
            );
            for i in 0..n_strip_window {
                sws.m_mm_a[i] = sws.term_a[i] * mask_c_lin;
            }
            gaussian_blur_sigma3_simd(
                &sws.m_mm_rg[..n_strip_window],
                bw,
                strip_window_h,
                &mut sws.pu_h,
                &mut sws.term_rg,
            );
            for i in 0..n_strip_window {
                sws.m_mm_rg[i] = sws.term_rg[i] * mask_c_lin;
            }
            gaussian_blur_sigma3_simd(
                &sws.m_mm_vy[..n_strip_window],
                bw,
                strip_window_h,
                &mut sws.pu_h,
                &mut sws.term_vy,
            );
            for i in 0..n_strip_window {
                sws.m_mm_vy[i] = sws.term_vy[i] * mask_c_lin;
            }
        } else {
            for i in 0..n_strip_window {
                sws.m_mm_a[i] *= mask_c_lin;
                sws.m_mm_rg[i] *= mask_c_lin;
                sws.m_mm_vy[i] *= mask_c_lin;
            }
        }

        // Step 3.3: term[ch] = safe_pow(|M_mm[ch]|, q[ch]).
        safe_pow_with_offset_into(
            &sws.m_mm_a[..n_strip_window],
            &mut sws.term_a[..n_strip_window],
            SAFE_EPS,
            q_a,
            eps_qa,
        );
        safe_pow_with_offset_into(
            &sws.m_mm_rg[..n_strip_window],
            &mut sws.term_rg[..n_strip_window],
            SAFE_EPS,
            q_rg,
            eps_qrg,
        );
        safe_pow_with_offset_into(
            &sws.m_mm_vy[..n_strip_window],
            &mut sws.term_vy[..n_strip_window],
            SAFE_EPS,
            q_vy,
            eps_qvy,
        );

        // Step 3.4: Pass 1: diff[c] = |T - R| → m_mm_* (free scratch).
        for i in 0..n_strip_window {
            sws.m_mm_a[i] = (sws.t_p_a[i] - sws.r_p_a[i]).abs();
            sws.m_mm_rg[i] = (sws.t_p_rg[i] - sws.r_p_rg[i]).abs();
            sws.m_mm_vy[i] = (sws.t_p_vy[i] - sws.r_p_vy[i]).abs();
        }

        // Step 3.5: Pass 2: pow[c] = (diff[c] + eps)^p - eps^p → d_*.
        safe_pow_with_offset_into(
            &sws.m_mm_a[..n_strip_window],
            &mut sws.d_a[..n_strip_window],
            SAFE_EPS,
            p,
            eps_p,
        );
        safe_pow_with_offset_into(
            &sws.m_mm_rg[..n_strip_window],
            &mut sws.d_rg[..n_strip_window],
            SAFE_EPS,
            p,
            eps_p,
        );
        safe_pow_with_offset_into(
            &sws.m_mm_vy[..n_strip_window],
            &mut sws.d_vy[..n_strip_window],
            SAFE_EPS,
            p,
            eps_p,
        );

        // Step 3.6: Pass 3: cross-channel pool + soft clamp, scalar.
        for i in 0..n_strip_window {
            let t0 = sws.term_a[i];
            let t1 = sws.term_rg[i];
            let t2 = sws.term_vy[i];
            let m0 = xcm00 * t0 + xcm10 * t1 + xcm20 * t2;
            let m1 = xcm01 * t0 + xcm11 * t1 + xcm21 * t2;
            let m2 = xcm02 * t0 + xcm12 * t1 + xcm22 * t2;
            let pow0 = sws.d_a[i];
            let pow1 = sws.d_rg[i];
            let pow2 = sws.d_vy[i];
            let du0 = pow0 / (1.0 + m0);
            let du1 = pow1 / (1.0 + m1);
            let du2 = pow2 / (1.0 + m2);
            sws.d_a[i] = d_max_lin * du0 / (d_max_lin + du0);
            sws.d_rg[i] = d_max_lin * du1 / (d_max_lin + du1);
            sws.d_vy[i] = d_max_lin * du2 / (d_max_lin + du2);
        }

        // Step 4: pool body rows of d_* into per-band accumulator.
        // Body rows in strip are [body_row_in_strip, body_row_in_strip
        // + body_h). The pool sees them in row order — bit-identical to
        // lp_norm_mean over the full band's d (since strips dispatch
        // in row order).
        let body_start = body_row_in_strip * bw;
        let body_end = body_start + body_h * bw;
        acc_a.accumulate_slab(&sws.d_a[body_start..body_end], BETA_SPATIAL);
        acc_rg.accumulate_slab(&sws.d_rg[body_start..body_end], BETA_SPATIAL);
        acc_vy.accumulate_slab(&sws.d_vy[body_start..body_end], BETA_SPATIAL);
        strips_dispatched = strips_dispatched.saturating_add(3);

        // Step 5: optional: copy strip's body d_* back to full-band
        // d_* for diffmap accumulation later.
        if let Some((d_a_full, d_rg_full, d_vy_full)) = diffmap_d_out.as_mut() {
            let full_off = body_off * bw;
            d_a_full[full_off..full_off + body_h * bw]
                .copy_from_slice(&sws.d_a[body_start..body_end]);
            d_rg_full[full_off..full_off + body_h * bw]
                .copy_from_slice(&sws.d_rg[body_start..body_end]);
            d_vy_full[full_off..full_off + body_h * bw]
                .copy_from_slice(&sws.d_vy[body_start..body_end]);
        }
    }

    strip_counter.fetch_add(strips_dispatched, core::sync::atomic::Ordering::Relaxed);

    [
        acc_a.finalize(BETA_SPATIAL),
        acc_rg.finalize(BETA_SPATIAL),
        acc_vy.finalize(BETA_SPATIAL),
    ]
}

/// Build the 3-channel weber pyramid for one side, writing into
/// caller-supplied `out` slots + reusing caller-supplied `caches`.
/// Used by the hot path (score_internal / score_internal_with_warm)
/// so band Vec<f32> capacity persists across calls.
#[allow(clippy::too_many_arguments)]
fn build_one_side_recycle(
    plane_a: &mut Vec<f32>,
    plane_rg: &mut Vec<f32>,
    plane_vy: &mut Vec<f32>,
    w: usize,
    h: usize,
    n_levels: usize,
    caches: &mut [WeberPyramidCache; 3],
    out: &mut [WeberPyramid; 3],
    write_log_l_ch0: bool,
) {
    use crate::pyramid::build_gauss_pyramid_take;

    // Phase A — Gaussian pyramid builds. Every channel's l_bkg divides
    // by the same achromatic plane, so `gauss_l` is built ONCE into
    // `caches[0].gauss_l` (upstream built it 3× redundantly, plus a 4th
    // for ch0's identical img). `*_take` swaps each DKL plane's buffer
    // into band 0 — no `extend_from_slice` copy. Each plane is dead
    // after its single build.
    let (ca0, ca_rest) = caches.split_at_mut(1);
    let (ca1, ca2) = ca_rest.split_at_mut(1);
    let c0 = &mut ca0[0];
    let c1 = &mut ca1[0];
    let c2 = &mut ca2[0];
    let mut build_l = || {
        build_gauss_pyramid_take(
            &mut *plane_a,
            w,
            h,
            n_levels,
            &mut c0.scratch,
            &mut c0.gauss_l,
        );
    };
    let mut build_i1 = || {
        build_gauss_pyramid_take(
            &mut *plane_rg,
            w,
            h,
            n_levels,
            &mut c1.scratch,
            &mut c1.gauss_img,
        );
    };
    let mut build_i2 = || {
        build_gauss_pyramid_take(
            &mut *plane_vy,
            w,
            h,
            n_levels,
            &mut c2.scratch,
            &mut c2.gauss_img,
        );
    };
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        rayon::join(build_l, || rayon::join(build_i1, build_i2));
    } else {
        build_l();
        build_i1();
        build_i2();
    }
    #[cfg(not(feature = "parallel"))]
    {
        build_l();
        build_i1();
        build_i2();
    }
    finish_weber_from_shared_l(caches, out, write_log_l_ch0);
}

/// Phases B+C of the shared-luma weber build (the video path's
/// structure applied to stills): `caches[0].gauss_l` must already hold
/// the achromatic Gaussian pyramid and `caches[1]/[2].gauss_img` the
/// chroma pyramids.
///
/// Phase B fills `caches[0].l_exp[k]` with `expand(gauss_l[k+1])` at
/// level k's shape — the expands all three channels consume, replacing
/// 2×(n−1) redundant per-channel expands. Phase C emits each channel's
/// weber bands via [`weber_bands_from_gauss_lexp`]; channel 0 passes
/// the l pyramid as its own `gauss_img` (identical input → identical
/// pyramid, `same_img_l` elides its expand). `write_log_l_ch0` gates
/// `log_l_bkg` on the ref side's ch0, the sole consumer downstream.
fn finish_weber_from_shared_l(
    caches: &mut [WeberPyramidCache; 3],
    out: &mut [WeberPyramid; 3],
    write_log_l_ch0: bool,
) {
    use crate::pyramid::{fill_l_expands, weber_bands_from_gauss_lexp};

    let (ca0, ca_rest) = caches.split_at_mut(1);
    let (ca1, ca2) = ca_rest.split_at_mut(1);
    let (o0r, o_rest) = out.split_at_mut(1);
    let (o1r, o2r) = o_rest.split_at_mut(1);
    let c0 = &mut ca0[0];
    let c1 = &mut ca1[0];
    let c2 = &mut ca2[0];

    fill_l_expands(&c0.gauss_l, &mut c0.l_exp, &mut c0.scratch);

    let gl: &[crate::pyramid::Band] = &c0.gauss_l;
    let le: &[Vec<f32>] = &c0.l_exp;
    let c0_scratch = &mut c0.scratch;
    let mut w0 = move || {
        weber_bands_from_gauss_lexp(gl, gl, le, c0_scratch, &mut o0r[0], write_log_l_ch0);
    };
    let mut w1 = move || {
        weber_bands_from_gauss_lexp(&c1.gauss_img, gl, le, &mut c1.scratch, &mut o1r[0], false);
    };
    let mut w2 = move || {
        weber_bands_from_gauss_lexp(&c2.gauss_img, gl, le, &mut c2.scratch, &mut o2r[0], false);
    };
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        rayon::join(w0, || rayon::join(w1, w2));
        return;
    }
    w0();
    w1();
    w2();
}

/// Build REF + DIST weber pyramids into the persistent slots on
/// `Scratch`. Slot Vec<f32> capacities persist across calls.
fn build_both_sides_into(scratch: &mut Scratch, w: usize, h: usize, n_levels: usize) {
    // Need to split-borrow ref planes / dist planes (immutable) vs
    // weber_ref / weber_dist / caches (mutable). All live on
    // `scratch`, so do it by destructuring.
    let Scratch {
        dist_a,
        dist_rg,
        dist_vy,
        ref_a,
        ref_rg,
        ref_vy,
        weber_ref,
        weber_dist,
        weber_cache_ref,
        weber_cache_dist,
        ..
    } = scratch;

    #[cfg(feature = "parallel")]
    {
        if rayon::current_num_threads() > 1 {
            rayon::join(
                || {
                    build_one_side_recycle(
                        ref_a,
                        ref_rg,
                        ref_vy,
                        w,
                        h,
                        n_levels,
                        weber_cache_ref,
                        weber_ref,
                        true,
                    );
                },
                || {
                    build_one_side_recycle(
                        dist_a,
                        dist_rg,
                        dist_vy,
                        w,
                        h,
                        n_levels,
                        weber_cache_dist,
                        weber_dist,
                        false,
                    );
                },
            );
        } else {
            build_one_side_recycle(
                ref_a,
                ref_rg,
                ref_vy,
                w,
                h,
                n_levels,
                weber_cache_ref,
                weber_ref,
                true,
            );
            build_one_side_recycle(
                dist_a,
                dist_rg,
                dist_vy,
                w,
                h,
                n_levels,
                weber_cache_dist,
                weber_dist,
                false,
            );
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        build_one_side_recycle(
            ref_a,
            ref_rg,
            ref_vy,
            w,
            h,
            n_levels,
            weber_cache_ref,
            weber_ref,
            true,
        );
        build_one_side_recycle(
            dist_a,
            dist_rg,
            dist_vy,
            w,
            h,
            n_levels,
            weber_cache_dist,
            weber_dist,
            false,
        );
    }
}

/// Same as `build_both_sides_into` but only the DIST side (used by
/// `score_internal_with_warm`).
fn build_one_side_dist_into(scratch: &mut Scratch, w: usize, h: usize, n_levels: usize) {
    let Scratch {
        dist_a,
        dist_rg,
        dist_vy,
        weber_dist,
        weber_cache_dist,
        ..
    } = scratch;
    build_one_side_recycle(
        dist_a,
        dist_rg,
        dist_vy,
        w,
        h,
        n_levels,
        weber_cache_dist,
        weber_dist,
        false,
    );
}

/// Build the warm REF side using *local* `WeberPyramidCache` slots
/// that are dropped at function exit. Writes the resulting per-channel
/// `WeberPyramid`s into the persistent `scratch.weber_ref` slot so
/// `score_internal_with_warm` can use them without re-building.
///
/// Why local caches: the cache buffers (`gauss_img`/`gauss_l`) are
/// pyramid INTERMEDIATES only needed during the build itself, not
/// during subsequent `score_with_warm_ref` calls. Persisting them in
/// `scratch.weber_cache_ref` would hold ~700 MB of dead memory at
/// 40 MP between warm_reference and the next reuse — Phase 9.YA
/// measured this as a 2 GB peak-heap regression on the
/// cpu-profile-driver-shaped one-shot benchmark. The local-cache
/// variant frees those intermediates before `score_with_warm_ref`
/// runs while still saving the 480 MB DKL-plane allocation that was
/// the original Phase 9.YA Part 1 target.
///
/// On the cold path (`score()`), the persistent caches in
/// `scratch.weber_cache_*` ARE the right choice because the cold loop
/// re-builds both sides each call and benefits from reuse.
fn build_one_side_warm_ref_into(
    plane_a: &[f32],
    plane_rg: &[f32],
    plane_vy: &[f32],
    w: usize,
    h: usize,
    n_levels: usize,
    weber_ref_out: &mut [WeberPyramid; 3],
) {
    use crate::pyramid::build_gauss_pyramid_into;
    let mut caches = [
        WeberPyramidCache::default(),
        WeberPyramidCache::default(),
        WeberPyramidCache::default(),
    ];
    // Shared-l structure like `build_one_side_recycle`, but with the
    // copying variant: the caller keeps the DKL planes (they're the
    // `warm_reference()` inputs, still borrowed).
    let (ca0, ca_rest) = caches.split_at_mut(1);
    let (ca1, ca2) = ca_rest.split_at_mut(1);
    let c0 = &mut ca0[0];
    let c1 = &mut ca1[0];
    let c2 = &mut ca2[0];
    let mut build_l =
        || build_gauss_pyramid_into(plane_a, w, h, n_levels, &mut c0.scratch, &mut c0.gauss_l);
    let mut build_i1 =
        || build_gauss_pyramid_into(plane_rg, w, h, n_levels, &mut c1.scratch, &mut c1.gauss_img);
    let mut build_i2 =
        || build_gauss_pyramid_into(plane_vy, w, h, n_levels, &mut c2.scratch, &mut c2.gauss_img);
    #[cfg(feature = "parallel")]
    if rayon::current_num_threads() > 1 {
        rayon::join(build_l, || rayon::join(build_i1, build_i2));
    } else {
        build_l();
        build_i1();
        build_i2();
    }
    #[cfg(not(feature = "parallel"))]
    {
        build_l();
        build_i1();
        build_i2();
    }
    finish_weber_from_shared_l(&mut caches, weber_ref_out, true);
    // `caches` drop here — gauss_img / gauss_l intermediates are freed
    // (~700 MB at 40 MP).
}

// =====================================================================
// Path A: strip-major dispatcher (Phase 9.Z.F chunk 6 step 3).
//
// Lands the architectural change that drops 16 MP `score_strip` peak
// heap from 3.66 GB → ~1.7 GB and 40 MP from 8.68 GB → ~4 GB. The
// implementation:
//
// 1. Builds full-image gauss pyramids for ref + dist into the existing
//    `weber_cache_*` slots (these are ~32 B/px per side, smaller than
//    the weber bands they feed).
// 2. Builds full-image weber bands for DEEP levels (`k >= k_split`)
//    only. Shallow `weber_*[c].bands[k].data` slots remain unwritten
//    in their strip-shape capacity (sized at `bw * R_k` by
//    `Scratch::new_strip`).
// 3. Strip-major outer loop: for each strip `s` of scale 0, for each
//    shallow level `k < k_split`, computes one strip of weber band
//    data on-the-fly using the chunk-5 strip kernels
//    (`upscale_v_strip_into` + `upscale_h_strip_into` +
//    `subtract_weber_3ch_strip_into`), then runs CSF + masking + pool
//    on that strip and accumulates into per-level `LpNormAccumulator`s.
// 4. Combines per-level finalized q values via the existing JOD
//    pooling step.
//
// **Bit-identical guarantee.** The per-strip CSF + masking +
// `LpNormAccumulator` sequence is bit-identical to the band-major
// dispatcher's row-order strip processing, because:
//  - At each level `k`, strips dispatch in row order (s = 0, 1, 2, ...)
//    in both pipelines, so the `LpNormAccumulator`'s `acc += x_i` add
//    sequence is unchanged.
//  - The per-strip weber build kernels in `strip_kernels.rs` are
//    bit-identical to the full-image build over the strip's body rows
//    when invoked with the strip walker's halo + body convention
//    (proved by `strip_kernels.rs`'s 12 parity tests).
//
// =====================================================================

use crate::pyramid::{Band, build_gauss_pyramid_into, gausspyr_expand};
use crate::strip::{mode_b_k_split, strip_h_at_band};
use crate::strip_kernels::{
    subtract_weber_3ch_strip_into, upscale_h_strip_into, upscale_v_strip_into,
};

/// Same as `build_full_weber_band_at_k` but for the achromatic-channel
/// case where img_cache and l_cache are the same cache (cache_ref[0] /
/// cache_dist[0]). Avoids the borrow-checker issue of borrowing the
/// same cache as both mut + immut.
fn build_full_weber_band_at_k_same_cache(
    cache: &mut crate::pyramid::WeberPyramidCache,
    k: usize,
    n_levels: usize,
    out_band: &mut Band,
    out_log_l_bkg: &mut Vec<f32>,
) {
    let is_baseband = k == n_levels - 1;
    let fine_w = cache.gauss_img[k].w;
    let fine_h = cache.gauss_img[k].h;
    let n_px = fine_w * fine_h;
    out_band.w = fine_w;
    out_band.h = fine_h;
    // `resize` alone (no `clear()` first): a no-op once these buffers
    // hold `n_px` — both branches below fully overwrite `[..n_px]`.
    out_band.data.resize(n_px, 0.0);
    out_log_l_bkg.resize(n_px, 0.0);

    if is_baseband {
        let l_fine_data = &cache.gauss_l[k].data;
        let sum: f32 = l_fine_data.iter().map(|v| v.max(0.01)).sum();
        let l_bkg_mean = sum / l_fine_data.len() as f32;
        let log_l = l_bkg_mean.log10();
        let band_data = &mut out_band.data;
        let fine_data = &cache.gauss_img[k].data;
        for i in 0..n_px {
            band_data[i] = fine_data[i] / l_bkg_mean;
        }
        for v in out_log_l_bkg.iter_mut() {
            *v = log_l;
        }
    } else {
        // Disjoint field borrows: `gauss_*` planes are read while
        // `scratch` drives the expand intermediates — no clones.
        let crate::pyramid::WeberPyramidCache {
            gauss_l,
            gauss_img,
            scratch,
            ..
        } = &mut *cache;
        let coarse_l = &gauss_l[k + 1];
        let img_coarse = &gauss_img[k + 1];
        let mut expanded_l = core::mem::take(&mut scratch.expanded);
        gausspyr_expand(
            &coarse_l.data,
            coarse_l.w,
            coarse_l.h,
            fine_w,
            fine_h,
            scratch,
            &mut expanded_l,
        );
        let mut img_expanded = core::mem::take(&mut scratch.gauss_tmp);
        gausspyr_expand(
            &img_coarse.data,
            img_coarse.w,
            img_coarse.h,
            fine_w,
            fine_h,
            scratch,
            &mut img_expanded,
        );
        let fine_data = &gauss_img[k].data;
        let band_data = &mut out_band.data;
        let log_band = &mut *out_log_l_bkg;
        for i in 0..n_px {
            let l_bkg = expanded_l[i].max(0.01);
            let layer = fine_data[i] - img_expanded[i];
            let c = (layer / l_bkg).clamp(-1000.0, 1000.0);
            band_data[i] = c;
            log_band[i] = l_bkg.log10();
        }
        scratch.expanded = expanded_l;
        scratch.gauss_tmp = img_expanded;
    }
}

/// Build full-image weber bands at level `k` only (deep-level helper).
///
/// Reads from `img_cache.gauss_img[k]` (fine) and
/// `img_cache.gauss_img[k+1]` (coarse) + `l_cache.gauss_l[k]` /
/// `l_cache.gauss_l[k+1]` for l_bkg. `img_cache` and `l_cache` MAY be
/// the same cache (channel 0, achromatic) or different caches (channels
/// 1/2 where img_cache holds the chroma channel's gauss_img and
/// l_cache always holds the achromatic gauss_l). Writes the computed
/// weber contrast + log_l_bkg into `out_band.data` / `out_log_l_bkg`,
/// resizing them to full-image `bw*bh` size.
///
/// For the baseband (`k == n_levels - 1`), uses the upstream baseband
/// formula: `band = fine / mean(l_fine.max(0.01))`, `log_l_bkg = log10(mean)`.
fn build_full_weber_band_at_k(
    img_cache: &mut crate::pyramid::WeberPyramidCache,
    l_cache: &crate::pyramid::WeberPyramidCache,
    k: usize,
    n_levels: usize,
    out_band: &mut Band,
    out_log_l_bkg: &mut Vec<f32>,
) {
    let is_baseband = k == n_levels - 1;
    let fine_w = img_cache.gauss_img[k].w;
    let fine_h = img_cache.gauss_img[k].h;
    let n_px = fine_w * fine_h;
    out_band.w = fine_w;
    out_band.h = fine_h;
    // `resize` alone (no `clear()` first): a no-op once these buffers
    // hold `n_px` — both branches below fully overwrite `[..n_px]`.
    out_band.data.resize(n_px, 0.0);
    out_log_l_bkg.resize(n_px, 0.0);

    if is_baseband {
        let l_fine_data = &l_cache.gauss_l[k].data;
        let sum: f32 = l_fine_data.iter().map(|v| v.max(0.01)).sum();
        let l_bkg_mean = sum / l_fine_data.len() as f32;
        let log_l = l_bkg_mean.log10();
        let band_data = &mut out_band.data;
        let fine_data = &img_cache.gauss_img[k].data;
        for i in 0..n_px {
            band_data[i] = fine_data[i] / l_bkg_mean;
        }
        for v in out_log_l_bkg.iter_mut() {
            *v = log_l;
        }
    } else {
        // Non-baseband: expand coarse → fine, subtract, divide by l_bkg.
        // Disjoint field borrows — `img_cache.gauss_img` is read while
        // `img_cache.scratch` drives the expand intermediates, and the
        // l-bkg source lives in the separate `l_cache` — no clones.
        let crate::pyramid::WeberPyramidCache {
            gauss_img, scratch, ..
        } = &mut *img_cache;
        let coarse_l = &l_cache.gauss_l[k + 1];
        let img_coarse = &gauss_img[k + 1];
        let mut expanded_l = core::mem::take(&mut scratch.expanded);
        gausspyr_expand(
            &coarse_l.data,
            coarse_l.w,
            coarse_l.h,
            fine_w,
            fine_h,
            scratch,
            &mut expanded_l,
        );
        let mut img_expanded = core::mem::take(&mut scratch.gauss_tmp);
        gausspyr_expand(
            &img_coarse.data,
            img_coarse.w,
            img_coarse.h,
            fine_w,
            fine_h,
            scratch,
            &mut img_expanded,
        );
        let fine_data = &gauss_img[k].data;
        let band_data = &mut out_band.data;
        let log_band = &mut *out_log_l_bkg;
        for i in 0..n_px {
            let l_bkg = expanded_l[i].max(0.01);
            let layer = fine_data[i] - img_expanded[i];
            let c = (layer / l_bkg).clamp(-1000.0, 1000.0);
            band_data[i] = c;
            log_band[i] = l_bkg.log10();
        }
        scratch.expanded = expanded_l;
        scratch.gauss_tmp = img_expanded;
    }
}

/// Strip-aware build of weber band data for ONE strip at level `k`,
/// for 3 channels simultaneously. Reads from full-image gauss pyramids
/// in `cache_a / cache_rg / cache_vy` (3 caches, each holding gauss_img
/// for one channel). Reads `gauss_l` from `cache_a` only (the
/// achromatic cache); cache_rg/cache_vy gauss_l is unused (NOT built
/// by the dispatcher's gauss step). Writes per-strip output buffers
/// sized at `fine_w * strip_window_h` for the three contrast bands +
/// log_l_bkg.
///
/// The 3 buffers `band_a/rg/vy_strip` + `log_l_bkg_strip` are
/// strip-shape with row 0 at `top_global`. Strip window
/// `[top_global, bot_global)` covers `strip_window_h` rows.
///
/// `vscratch_v` / `upsc_*_buf` / `expanded_l_buf` are caller-provided
/// scratch resized internally — they hold the V-pass intermediates and
/// one strip's worth of expanded coarse data per channel.
#[allow(clippy::too_many_arguments)]
fn build_weber_strip_3ch_at_k(
    cache_a: &mut crate::pyramid::WeberPyramidCache,
    cache_rg: &crate::pyramid::WeberPyramidCache,
    cache_vy: &crate::pyramid::WeberPyramidCache,
    k: usize,
    top_global: usize,
    strip_window_h: usize,
    band_a_strip: &mut Vec<f32>,
    band_rg_strip: &mut Vec<f32>,
    band_vy_strip: &mut Vec<f32>,
    log_l_bkg_strip: &mut Vec<f32>,
    vscratch_buf: &mut Vec<f32>,
    upsc_a_buf: &mut Vec<f32>,
    upsc_rg_buf: &mut Vec<f32>,
    upsc_vy_buf: &mut Vec<f32>,
    expanded_l_buf: &mut Vec<f32>,
) {
    let fine_w = cache_a.gauss_img[k].w;
    let fine_h = cache_a.gauss_img[k].h;
    let coarse_w = cache_a.gauss_img[k + 1].w;
    let coarse_h = cache_a.gauss_img[k + 1].h;
    let n_strip = fine_w * strip_window_h;
    let n_strip_v = coarse_w * strip_window_h;

    band_a_strip.clear();
    band_a_strip.resize(n_strip, 0.0);
    band_rg_strip.clear();
    band_rg_strip.resize(n_strip, 0.0);
    band_vy_strip.clear();
    band_vy_strip.resize(n_strip, 0.0);
    log_l_bkg_strip.clear();
    log_l_bkg_strip.resize(n_strip, 0.0);
    upsc_a_buf.clear();
    upsc_a_buf.resize(n_strip, 0.0);
    upsc_rg_buf.clear();
    upsc_rg_buf.resize(n_strip, 0.0);
    upsc_vy_buf.clear();
    upsc_vy_buf.resize(n_strip, 0.0);
    expanded_l_buf.clear();
    expanded_l_buf.resize(n_strip, 0.0);
    vscratch_buf.clear();
    vscratch_buf.resize(n_strip_v, 0.0);

    // Build expanded L_bkg strip (from cache_a's gauss_l[k+1] coarse).
    // Stage 1a: V-pass into vscratch_buf, then Stage 1b: H-pass into expanded_l_buf.
    // Note: gauss pyramids store full-image, so src_strip_offset = 0 and
    // src_h_buf = coarse_h.
    {
        let coarse_l_data = &cache_a.gauss_l[k + 1].data;
        upscale_v_strip_into(
            coarse_l_data,
            coarse_w,
            coarse_h,
            &mut vscratch_buf[..n_strip_v],
            strip_window_h,
            top_global as u32,
            0,
            coarse_h as u32,
            fine_h as u32,
        );
        upscale_h_strip_into(
            &vscratch_buf[..n_strip_v],
            coarse_w,
            strip_window_h,
            &mut expanded_l_buf[..n_strip],
            fine_w,
            top_global as u32,
            fine_h as u32,
        );
    }

    // Build expanded image strip per channel (A, RG, VY).
    {
        let coarse_a_data = &cache_a.gauss_img[k + 1].data;
        upscale_v_strip_into(
            coarse_a_data,
            coarse_w,
            coarse_h,
            &mut vscratch_buf[..n_strip_v],
            strip_window_h,
            top_global as u32,
            0,
            coarse_h as u32,
            fine_h as u32,
        );
        upscale_h_strip_into(
            &vscratch_buf[..n_strip_v],
            coarse_w,
            strip_window_h,
            &mut upsc_a_buf[..n_strip],
            fine_w,
            top_global as u32,
            fine_h as u32,
        );
    }
    {
        let coarse_rg_data = &cache_rg.gauss_img[k + 1].data;
        upscale_v_strip_into(
            coarse_rg_data,
            coarse_w,
            coarse_h,
            &mut vscratch_buf[..n_strip_v],
            strip_window_h,
            top_global as u32,
            0,
            coarse_h as u32,
            fine_h as u32,
        );
        upscale_h_strip_into(
            &vscratch_buf[..n_strip_v],
            coarse_w,
            strip_window_h,
            &mut upsc_rg_buf[..n_strip],
            fine_w,
            top_global as u32,
            fine_h as u32,
        );
    }
    {
        let coarse_vy_data = &cache_vy.gauss_img[k + 1].data;
        upscale_v_strip_into(
            coarse_vy_data,
            coarse_w,
            coarse_h,
            &mut vscratch_buf[..n_strip_v],
            strip_window_h,
            top_global as u32,
            0,
            coarse_h as u32,
            fine_h as u32,
        );
        upscale_h_strip_into(
            &vscratch_buf[..n_strip_v],
            coarse_w,
            strip_window_h,
            &mut upsc_vy_buf[..n_strip],
            fine_w,
            top_global as u32,
            fine_h as u32,
        );
    }

    // Slice fine data at top_global..bot_global for the 3 channels.
    let fine_a_slice = {
        let data = &cache_a.gauss_img[k].data;
        &data[top_global * fine_w..top_global * fine_w + n_strip]
    };
    let fine_rg_slice = {
        let data = &cache_rg.gauss_img[k].data;
        &data[top_global * fine_w..top_global * fine_w + n_strip]
    };
    let fine_vy_slice = {
        let data = &cache_vy.gauss_img[k].data;
        &data[top_global * fine_w..top_global * fine_w + n_strip]
    };

    // subtract_weber_3ch_strip: compute (fine - upsc) / l_bkg, log10(l_bkg).
    // src_strip_offset = top_global, body_offset_y = top_global means delta=0
    // (i.e., the strip-local output rows are 0..strip_window_h, body_h ==
    // strip_window_h). We dispatch over the whole strip window (not just body)
    // because the masking V-blur needs halo rows.
    subtract_weber_3ch_strip_into(
        fine_a_slice,
        fine_rg_slice,
        fine_vy_slice,
        &upsc_a_buf[..n_strip],
        &upsc_rg_buf[..n_strip],
        &upsc_vy_buf[..n_strip],
        &expanded_l_buf[..n_strip],
        &mut band_a_strip[..n_strip],
        &mut band_rg_strip[..n_strip],
        &mut band_vy_strip[..n_strip],
        &mut log_l_bkg_strip[..n_strip],
        fine_w,
        strip_window_h,
        top_global as u32,
        top_global as u32,
    );
}

/// Process one (s, k) strip through CSF + masking + pool. Reads
/// already-built strip-local weber band data (row 0 at top_global,
/// `strip_window_h` rows total). Writes per-strip body rows into
/// the LpNormAccumulators.
///
/// This is the strip-local equivalent of `process_shallow_strip_band`'s
/// inner loop body (lines 1603-1810 in the original) — same per-pixel
/// math, just reading from strip-local buffers instead of slicing
/// full-image band data.
///
/// `body_off` is the body's first row in the band (logical, not strip-
/// local); used only by `diffmap_d_out` for full-image diffmap writes.
/// `body_h` is the number of body rows for this strip.
/// `body_row_in_strip` is the strip-local row index where body starts.
#[allow(clippy::too_many_arguments)]
fn process_strip_step_at_s_k(
    sws: &mut StripBandWorkspace,
    ref_a_strip: &[f32],
    ref_rg_strip: &[f32],
    ref_vy_strip: &[f32],
    dis_a_strip: &[f32],
    dis_rg_strip: &[f32],
    dis_vy_strip: &[f32],
    log_l_bkg_strip: &[f32],
    bw: usize,
    strip_window_h: usize,
    body_row_in_strip: usize,
    body_h: usize,
    body_off: usize,
    _k: usize,
    is_first: bool,
    rho: f32,
    _h_body: u32,
    _k_split: u32,
    acc_a: &mut LpNormAccumulator,
    acc_rg: &mut LpNormAccumulator,
    acc_vy: &mut LpNormAccumulator,
    strip_counter: &core::sync::atomic::AtomicU32,
    diffmap_d_out: Option<(&mut [f32], &mut [f32], &mut [f32])>,
) {
    let n_strip_window = bw * strip_window_h;
    sws.ensure_strip_sized(n_strip_window);

    // Per-band CSF row constants.
    let logs_row_a = precompute_logs_row(rho, CsfChannel::A);
    let logs_row_rg = precompute_logs_row(rho, CsfChannel::Rg);
    let logs_row_vy = precompute_logs_row(rho, CsfChannel::Vy);
    let band_mul: f32 = if is_first { 1.0 } else { 2.0 };

    // Masking constants.
    const SAFE_EPS: f32 = 1e-5;
    let mask_c_lin: f32 = 10.0_f32.powf(MASK_C);
    let q_a = MASK_Q[0];
    let q_rg = MASK_Q[1];
    let q_vy = MASK_Q[2];
    let eps_qa = SAFE_EPS.powf(q_a);
    let eps_qrg = SAFE_EPS.powf(q_rg);
    let eps_qvy = SAFE_EPS.powf(q_vy);
    let xcm00 = XCM_3X3[0][0];
    let xcm10 = XCM_3X3[1][0];
    let xcm20 = XCM_3X3[2][0];
    let xcm01 = XCM_3X3[0][1];
    let xcm11 = XCM_3X3[1][1];
    let xcm21 = XCM_3X3[2][1];
    let xcm02 = XCM_3X3[0][2];
    let xcm12 = XCM_3X3[1][2];
    let xcm22 = XCM_3X3[2][2];
    let p = MASK_P;
    let eps_p = SAFE_EPS.powf(p);
    let d_max_lin: f32 = 10.0_f32.powf(D_MAX);

    // Step 2: CSF apply per-pixel over strip window. Writes T_p/R_p in
    // sws.t_p_*/r_p_* at indices [0, n_strip_window).
    apply_csf_pairs(
        &log_l_bkg_strip[0..n_strip_window],
        [&logs_row_a, &logs_row_rg, &logs_row_vy],
        [
            &ref_a_strip[0..n_strip_window],
            &ref_rg_strip[0..n_strip_window],
            &ref_vy_strip[0..n_strip_window],
        ],
        [
            &dis_a_strip[0..n_strip_window],
            &dis_rg_strip[0..n_strip_window],
            &dis_vy_strip[0..n_strip_window],
        ],
        [
            &mut sws.r_p_a[..n_strip_window],
            &mut sws.r_p_rg[..n_strip_window],
            &mut sws.r_p_vy[..n_strip_window],
        ],
        [
            &mut sws.t_p_a[..n_strip_window],
            &mut sws.t_p_rg[..n_strip_window],
            &mut sws.t_p_vy[..n_strip_window],
        ],
        band_mul,
    );

    // Step 3.1: M_mm_raw = min(|T|, |R|).
    for i in 0..n_strip_window {
        let ta = sws.t_p_a[i].abs();
        let ra = sws.r_p_a[i].abs();
        sws.m_mm_a[i] = ta.min(ra);
        let trg = sws.t_p_rg[i].abs();
        let rrg = sws.r_p_rg[i].abs();
        sws.m_mm_rg[i] = trg.min(rrg);
        let tvy = sws.t_p_vy[i].abs();
        let rvy = sws.r_p_vy[i].abs();
        sws.m_mm_vy[i] = tvy.min(rvy);
    }

    // Step 3.2: PU blur per channel using SIMD on the strip buffer.
    if bw > PU_PADSIZE && strip_window_h > PU_PADSIZE {
        gaussian_blur_sigma3_simd(
            &sws.m_mm_a[..n_strip_window],
            bw,
            strip_window_h,
            &mut sws.pu_h,
            &mut sws.term_a,
        );
        for i in 0..n_strip_window {
            sws.m_mm_a[i] = sws.term_a[i] * mask_c_lin;
        }
        gaussian_blur_sigma3_simd(
            &sws.m_mm_rg[..n_strip_window],
            bw,
            strip_window_h,
            &mut sws.pu_h,
            &mut sws.term_rg,
        );
        for i in 0..n_strip_window {
            sws.m_mm_rg[i] = sws.term_rg[i] * mask_c_lin;
        }
        gaussian_blur_sigma3_simd(
            &sws.m_mm_vy[..n_strip_window],
            bw,
            strip_window_h,
            &mut sws.pu_h,
            &mut sws.term_vy,
        );
        for i in 0..n_strip_window {
            sws.m_mm_vy[i] = sws.term_vy[i] * mask_c_lin;
        }
    } else {
        for i in 0..n_strip_window {
            sws.m_mm_a[i] *= mask_c_lin;
            sws.m_mm_rg[i] *= mask_c_lin;
            sws.m_mm_vy[i] *= mask_c_lin;
        }
    }

    // Step 3.3: term[ch] = safe_pow(|M_mm[ch]|, q[ch]).
    safe_pow_with_offset_into(
        &sws.m_mm_a[..n_strip_window],
        &mut sws.term_a[..n_strip_window],
        SAFE_EPS,
        q_a,
        eps_qa,
    );
    safe_pow_with_offset_into(
        &sws.m_mm_rg[..n_strip_window],
        &mut sws.term_rg[..n_strip_window],
        SAFE_EPS,
        q_rg,
        eps_qrg,
    );
    safe_pow_with_offset_into(
        &sws.m_mm_vy[..n_strip_window],
        &mut sws.term_vy[..n_strip_window],
        SAFE_EPS,
        q_vy,
        eps_qvy,
    );

    // Step 3.4: Pass 1: diff[c] = |T - R| → m_mm_* (scratch).
    for i in 0..n_strip_window {
        sws.m_mm_a[i] = (sws.t_p_a[i] - sws.r_p_a[i]).abs();
        sws.m_mm_rg[i] = (sws.t_p_rg[i] - sws.r_p_rg[i]).abs();
        sws.m_mm_vy[i] = (sws.t_p_vy[i] - sws.r_p_vy[i]).abs();
    }

    // Step 3.5: Pass 2: pow[c] = (diff[c] + eps)^p - eps^p → d_*.
    safe_pow_with_offset_into(
        &sws.m_mm_a[..n_strip_window],
        &mut sws.d_a[..n_strip_window],
        SAFE_EPS,
        p,
        eps_p,
    );
    safe_pow_with_offset_into(
        &sws.m_mm_rg[..n_strip_window],
        &mut sws.d_rg[..n_strip_window],
        SAFE_EPS,
        p,
        eps_p,
    );
    safe_pow_with_offset_into(
        &sws.m_mm_vy[..n_strip_window],
        &mut sws.d_vy[..n_strip_window],
        SAFE_EPS,
        p,
        eps_p,
    );

    // Step 3.6: Pass 3: cross-channel pool + soft clamp, scalar.
    for i in 0..n_strip_window {
        let t0 = sws.term_a[i];
        let t1 = sws.term_rg[i];
        let t2 = sws.term_vy[i];
        let m0 = xcm00 * t0 + xcm10 * t1 + xcm20 * t2;
        let m1 = xcm01 * t0 + xcm11 * t1 + xcm21 * t2;
        let m2 = xcm02 * t0 + xcm12 * t1 + xcm22 * t2;
        let pow0 = sws.d_a[i];
        let pow1 = sws.d_rg[i];
        let pow2 = sws.d_vy[i];
        let du0 = pow0 / (1.0 + m0);
        let du1 = pow1 / (1.0 + m1);
        let du2 = pow2 / (1.0 + m2);
        sws.d_a[i] = d_max_lin * du0 / (d_max_lin + du0);
        sws.d_rg[i] = d_max_lin * du1 / (d_max_lin + du1);
        sws.d_vy[i] = d_max_lin * du2 / (d_max_lin + du2);
    }

    // Step 4: pool body rows of d_* into per-band accumulator.
    let body_start = body_row_in_strip * bw;
    let body_end = body_start + body_h * bw;
    acc_a.accumulate_slab(&sws.d_a[body_start..body_end], BETA_SPATIAL);
    acc_rg.accumulate_slab(&sws.d_rg[body_start..body_end], BETA_SPATIAL);
    acc_vy.accumulate_slab(&sws.d_vy[body_start..body_end], BETA_SPATIAL);
    strip_counter.fetch_add(3, core::sync::atomic::Ordering::Relaxed);

    // Step 5 (optional): copy strip body of d_* into full-band diffmap output.
    if let Some((d_a_full, d_rg_full, d_vy_full)) = diffmap_d_out {
        let full_off = body_off * bw;
        d_a_full[full_off..full_off + body_h * bw].copy_from_slice(&sws.d_a[body_start..body_end]);
        d_rg_full[full_off..full_off + body_h * bw]
            .copy_from_slice(&sws.d_rg[body_start..body_end]);
        d_vy_full[full_off..full_off + body_h * bw]
            .copy_from_slice(&sws.d_vy[body_start..body_end]);
    }
}

/// Strip-major dispatcher state — owns the per-shallow-level accumulators
/// + per-strip transient buffers used during the strip-major outer loop.
///
/// All Vec<f32> buffers are reused across (s, k) iterations; their
/// capacity grows monotonically to the largest strip window seen.
#[derive(Default)]
struct StripDispatcherState {
    /// Per-shallow-level Lp accumulators (one per (level, channel)).
    /// `level_accs[k] = (acc_a, acc_rg, acc_vy)` for shallow level k.
    level_accs: Vec<(LpNormAccumulator, LpNormAccumulator, LpNormAccumulator)>,
    /// Per-strip transient buffers used by `build_weber_strip_3ch_at_k`.
    /// These hold one strip's worth of expanded coarse gauss data per
    /// channel + the upscale V-pass intermediate.
    vscratch_v: Vec<f32>,
    upsc_a: Vec<f32>,
    upsc_rg: Vec<f32>,
    upsc_vy: Vec<f32>,
    expanded_l: Vec<f32>,
    /// Per-strip weber band data (the output of `build_weber_strip_3ch_at_k`).
    /// Sized at `fine_w * strip_window_h` per (s, k) iteration; reused.
    band_a_strip: Vec<f32>,
    band_rg_strip: Vec<f32>,
    band_vy_strip: Vec<f32>,
    log_l_bkg_strip: Vec<f32>,
    /// Per-strip ref-side weber band data (separate from dist's because
    /// they need to coexist when running CSF + masking).
    ref_band_a_strip: Vec<f32>,
    ref_band_rg_strip: Vec<f32>,
    ref_band_vy_strip: Vec<f32>,
    ref_log_l_bkg_strip: Vec<f32>,
    /// Ref-side transient buffers (separate so they don't conflict with
    /// dist-side mid-iteration).
    vscratch_v_ref: Vec<f32>,
    upsc_a_ref: Vec<f32>,
    upsc_rg_ref: Vec<f32>,
    upsc_vy_ref: Vec<f32>,
    expanded_l_ref: Vec<f32>,
}

/// The strip-major dispatcher entry point. Called from `score_internal_strip`
/// after gauss pyramids have been built (or are about to be built) into
/// `weber_cache_*` and weber bands for DEEP levels (k >= k_split) have been
/// populated into `weber_*[c].bands[k]`.
///
/// The dispatcher:
/// 1. Iterates strip-major over scale-0 strips: `for s in 0..n_strips`.
/// 2. For each strip, iterates shallow levels: `for k in 0..k_split`.
/// 3. Builds per-strip weber band data for ref + dist sides on-the-fly.
/// 4. Calls `process_strip_step_at_s_k` to run CSF + masking + pool on the
///    strip, accumulating into `state.level_accs[k]`.
/// 5. Finalizes per-level Lp accumulators after the loop and returns
///    `q_shallow[k] = [acc_a.finalize(), acc_rg.finalize(), acc_vy.finalize()]`
///    for k in 0..k_split.
///
/// Deep levels (k >= k_split) are processed by the standard band-loop after
/// this function returns (using the deep-only weber bands).
#[allow(clippy::too_many_arguments)]
fn dispatch_strip_major_shallow(
    state: &mut StripDispatcherState,
    sws: &mut StripBandWorkspace,
    weber_cache_ref: &mut [crate::pyramid::WeberPyramidCache; 3],
    weber_cache_dist: &mut [crate::pyramid::WeberPyramidCache; 3],
    h: usize,
    _n_levels: usize,
    ppd: f32,
    h_body: u32,
    k_split: usize,
    strip_counter: &core::sync::atomic::AtomicU32,
    mut diffmap_band_d_out: Option<&mut Vec<crate::scratch::BandWorkspace>>,
) -> Vec<[f32; 3]> {
    use crate::pyramid::band_frequencies;

    let freqs = band_frequencies(ppd, weber_cache_ref[0].gauss_img[0].w, h);
    state.level_accs.clear();
    for _ in 0..k_split {
        state.level_accs.push((
            LpNormAccumulator::default(),
            LpNormAccumulator::default(),
            LpNormAccumulator::default(),
        ));
    }

    // Number of strips at scale 0.
    let h_body_us = h_body as usize;
    let n_strips_at_0 = if h <= h_body_us {
        1
    } else {
        h.div_ceil(h_body_us)
    };

    // Pre-size the full-band diffmap d_* slots if diffmap is requested.
    // Each shallow band needs its own full-band d_a/d_rg/d_vy of size bw*bh
    // (band index k), populated body-by-body across strips.
    if let Some(d_band_ws) = diffmap_band_d_out.as_deref_mut() {
        // Ensure d_band_ws has at least k_split slots, each pre-sized to bw*bh.
        while d_band_ws.len() < k_split {
            d_band_ws.push(crate::scratch::BandWorkspace::default());
        }
        for k in 0..k_split {
            let bw = weber_cache_ref[0].gauss_img[k].w;
            let bh = weber_cache_ref[0].gauss_img[k].h;
            let n_full = bw * bh;
            d_band_ws[k].d_a.clear();
            d_band_ws[k].d_a.resize(n_full, 0.0);
            d_band_ws[k].d_rg.clear();
            d_band_ws[k].d_rg.resize(n_full, 0.0);
            d_band_ws[k].d_vy.clear();
            d_band_ws[k].d_vy.resize(n_full, 0.0);
        }
    }

    for s in 0..n_strips_at_0 {
        for k in 0..k_split {
            let bw = weber_cache_ref[0].gauss_img[k].w;
            let bh = weber_cache_ref[0].gauss_img[k].h;
            let strip_h_at_band_k = strip_h_at_band(h_body, k as u32) as usize;
            let halo_band = crate::strip::mode_b_halo_at_level(k as u32, k_split as u32) as usize;

            // Compute strip dimensions at this level.
            let body_off = s * strip_h_at_band_k;
            if body_off >= bh {
                // Strip beyond this level's band height — skip. Can
                // happen at deeper shallow levels for tall images
                // where scale-0 strip s extends past the level's
                // logical band.
                continue;
            }
            let body_h = (bh - body_off).min(strip_h_at_band_k);
            let top_global = body_off.saturating_sub(halo_band);
            let bot_global = (body_off + body_h + halo_band).min(bh);
            let strip_window_h = bot_global - top_global;
            let body_row_in_strip = body_off - top_global;

            let is_first = k == 0;
            let rho = freqs[k];

            // Split-borrow `weber_cache_ref` into 3 caches: index 0 needs
            // mutable access for its scratch, indices 1/2 are read-only
            // (their gauss_img is consumed but not modified).
            let (ref_ca, ref_rest) = weber_cache_ref.split_at_mut(1);
            build_weber_strip_3ch_at_k(
                &mut ref_ca[0],
                &ref_rest[0],
                &ref_rest[1],
                k,
                top_global,
                strip_window_h,
                &mut state.ref_band_a_strip,
                &mut state.ref_band_rg_strip,
                &mut state.ref_band_vy_strip,
                &mut state.ref_log_l_bkg_strip,
                &mut state.vscratch_v_ref,
                &mut state.upsc_a_ref,
                &mut state.upsc_rg_ref,
                &mut state.upsc_vy_ref,
                &mut state.expanded_l_ref,
            );

            let (dist_ca, dist_rest) = weber_cache_dist.split_at_mut(1);
            build_weber_strip_3ch_at_k(
                &mut dist_ca[0],
                &dist_rest[0],
                &dist_rest[1],
                k,
                top_global,
                strip_window_h,
                &mut state.band_a_strip,
                &mut state.band_rg_strip,
                &mut state.band_vy_strip,
                &mut state.log_l_bkg_strip,
                &mut state.vscratch_v,
                &mut state.upsc_a,
                &mut state.upsc_rg,
                &mut state.upsc_vy,
                &mut state.expanded_l,
            );

            // Both ref and dist use the same log_l_bkg (per upstream cvvdp,
            // L_bkg is the achromatic-channel gauss). We use ref's
            // log_l_bkg_strip as the canonical input — they should be
            // bit-identical since both caches built their gauss_l from
            // the same achromatic plane. But for parity with the existing
            // path, use the ref-side log_l_bkg (which is what
            // `weber_contrast_pyr_into` reads in the standard path).
            let n_strip = bw * strip_window_h;
            let log_l_bkg_use = &state.ref_log_l_bkg_strip[..n_strip];

            let (acc_a, acc_rg, acc_vy) = {
                let entry = &mut state.level_accs[k];
                (&mut entry.0, &mut entry.1, &mut entry.2)
            };

            let diffmap_d_out: Option<(&mut [f32], &mut [f32], &mut [f32])> =
                if let Some(d_band_ws) = diffmap_band_d_out.as_deref_mut() {
                    // Slice the per-level full-band d_*.
                    let ws_k = &mut d_band_ws[k];
                    // Need 3 separate &mut into ws_k — split-borrow.
                    let d_a_ptr: &mut [f32] = &mut ws_k.d_a;
                    // ws_k holds 3 different Vec<f32> fields, we need
                    // simultaneous &mut to all three. Use mem::take +
                    // restore pattern is awkward here; instead split via
                    // careful field projections in a block.
                    let _ = d_a_ptr;
                    // Workaround: use a small block that does the three
                    // separate &mut explicitly.
                    let ws_k_split: (&mut [f32], &mut [f32], &mut [f32]) = {
                        let ws = &mut d_band_ws[k];
                        // Three separate &mut Vec<f32> fields - safe.
                        // SAFETY: distinct field projections.
                        let a: *mut Vec<f32> = &mut ws.d_a;
                        let rg: *mut Vec<f32> = &mut ws.d_rg;
                        let vy: *mut Vec<f32> = &mut ws.d_vy;
                        // Compiler reject would be wrong here — they're
                        // distinct fields. But unsafe blocks are
                        // forbid'd. Use a helper.
                        let _ = (a, rg, vy);
                        // Bail to safe split_borrow via destructuring.
                        let crate::scratch::BandWorkspace {
                            d_a, d_rg, d_vy, ..
                        } = ws;
                        (&mut d_a[..], &mut d_rg[..], &mut d_vy[..])
                    };
                    Some(ws_k_split)
                } else {
                    None
                };

            process_strip_step_at_s_k(
                sws,
                &state.ref_band_a_strip[..n_strip],
                &state.ref_band_rg_strip[..n_strip],
                &state.ref_band_vy_strip[..n_strip],
                &state.band_a_strip[..n_strip],
                &state.band_rg_strip[..n_strip],
                &state.band_vy_strip[..n_strip],
                log_l_bkg_use,
                bw,
                strip_window_h,
                body_row_in_strip,
                body_h,
                body_off,
                k,
                is_first,
                rho,
                h_body,
                k_split as u32,
                acc_a,
                acc_rg,
                acc_vy,
                strip_counter,
                diffmap_d_out,
            );
        }
    }

    // Finalize per-level accumulators.
    let mut q_shallow: Vec<[f32; 3]> = Vec::with_capacity(k_split);
    for k in 0..k_split {
        // Take ownership to call finalize. Replace with default.
        let entry = core::mem::take(&mut state.level_accs[k]);
        q_shallow.push([
            entry.0.finalize(BETA_SPATIAL),
            entry.1.finalize(BETA_SPATIAL),
            entry.2.finalize(BETA_SPATIAL),
        ]);
    }

    q_shallow
}

#[cfg(test)]
mod csf_simd_tests {
    use super::*;
    #[test]
    fn gathered_sensitivities_match_scalar_reference() {
        let mut max_relative = 0.0_f32;
        for rho in [0.01, 0.1, 1.0, 4.0, 16.0, 64.0] {
            for ch in [CsfChannel::A, CsfChannel::Rg, CsfChannel::Vy] {
                let row = precompute_logs_row(rho, ch);
                for n in [1, 7, 8, 9, 15, 16, 17, 255, 256, 257, 1025] {
                    let xs: Vec<f32> = (0..n)
                        .map(|i| -3.0 + (i % 103) as f32 * 8.0 / 102.0)
                        .collect();
                    let mut out = vec![0.0; n];
                    zenmetrics_math::gather_lerp_exp_into(
                        &xs,
                        &row,
                        CSF_L_BKG_AXIS_MIN,
                        CSF_L_BKG_INV_STEP,
                        CSF_L_BKG_MAX_IDX,
                        LOG_SENSITIVITY_CORRECTION,
                        core::f32::consts::LN_10,
                        &mut out,
                    );
                    for (&x, &got) in xs.iter().zip(&out) {
                        let want = apply_csf_row_per_pixel(x, &row);
                        let relative = (got - want).abs() / want.abs().max(1e-6);
                        max_relative = max_relative.max(relative);
                        assert!(
                            relative <= 1e-4,
                            "rho={rho} n={n} x={x} got={got} want={want} relative={relative}"
                        );
                    }
                }
            }
        }
        eprintln!("CSF max_relative={max_relative:e}");
    }
}

// ---------------------------------------------------------------------------
// Generic Metric surface.
// ---------------------------------------------------------------------------

use zenmetrics_abstractions as za;

impl Error {
    fn kind(&self) -> za::ErrorKind {
        match self {
            Error::DimensionMismatch { .. } | Error::PlaneShapeMismatch { .. } => {
                za::ErrorKind::DimensionMismatch
            }
            Error::NoWarmReference => za::ErrorKind::Internal,
            Error::InvalidImageSize { .. } | Error::TooShortForFilter { .. } | Error::NoFrames => {
                za::ErrorKind::TooSmall
            }
            Error::InvalidFps => za::ErrorKind::InvalidConfig,
            Error::MixedSampleTypes => za::ErrorKind::UnsupportedInput,
        }
    }
}

/// Output revision of [`Cvvdp`] on the generic surface.
const SCORE_REVISION: u32 = 1;

impl Cvvdp {
    /// Re-plan for a `w × h` input when it differs from the configured
    /// size, keeping params, geometry and strip mode.
    fn za_fit(&mut self, w: usize, h: usize) -> za::MetricResult<()> {
        use za::ResultMetricExt as _;
        if (self.width, self.height) == (w, h) {
            return Ok(());
        }
        let (w, h) = (w as u32, h as u32);
        let next = match self.strip_scratch_h_body {
            Some(h_body) => Cvvdp::new_strip(w, h, self.params, h_body),
            None => Cvvdp::with_geometry(w, h, self.params, self.geometry),
        };
        *self = next.metric_err_with("cvvdp", Error::kind)?;
        Ok(())
    }

    fn za_diffmap(&self, map: Vec<f32>, jod: f32) -> crate::diffmap::CvvdpDiffmap {
        crate::diffmap::CvvdpDiffmap {
            map,
            width: self.width as u32,
            height: self.height as u32,
            jod,
        }
    }
}

/// `Cvvdp` implements the generic surface on packed `RGB8_SRGB` (strided
/// input is repacked), re-planning when the input size differs. Map: the
/// masked-error diffmap. [`za::Metric::warm_reference`] caches the
/// reference DKL planes and Weber pyramid ([`Cvvdp::warm_reference`]).
impl za::Metric for Cvvdp {
    /// Every knob that reaches the arithmetic: the display model, the
    /// geometry behind `ppd`, and the perf mode. The `csf`/`masking`/
    /// `pooling`/`jod` parameter bundles are unread scaffolding (see
    /// [`CvvdpParams`]) and are not recorded. Strip mode is bit-identical
    /// to full-frame and is not identity either.
    fn id(&self) -> za::MetricId {
        let d = &self.params.display;
        let g = &self.geometry;
        za::MetricId::new("cvvdp", za::implementation!(SCORE_REVISION))
            .with_reference(alloc::format!(
                "pycvvdp {}",
                crate::PYCVVDP_REFERENCE_VERSION
            ))
            .with_config("y_peak", d.y_peak)
            .with_config("y_black", d.y_black)
            .with_config("y_refl", d.y_refl)
            .with_config("eotf", alloc::format!("{:?}", d.eotf))
            .with_config("primaries", alloc::format!("{:?}", d.primaries))
            .with_config("e_ambient_lux", d.e_ambient_lux)
            .with_config("k_refl", d.k_refl)
            .with_config(
                "geometry",
                alloc::format!(
                    "{}x{}@{}m/{}in",
                    g.resolution_w,
                    g.resolution_h,
                    g.distance_m,
                    g.diagonal_inches
                ),
            )
            .with_config("ppd", self.ppd)
            .with_config("perf_mode", alloc::format!("{:?}", self.params.perf_mode))
    }

    fn outputs(&self) -> alloc::borrow::Cow<'static, [za::ScoreSpec]> {
        const OUTPUTS: &[za::ScoreSpec] = &[za::ScoreSpec::new("jod", za::ScoreKind::Jod)];
        alloc::borrow::Cow::Borrowed(OUTPUTS)
    }

    fn accepts(&self, format: &za::InputFormat) -> bool {
        za::is_rgb8_srgb(format)
    }

    fn viewing_conditions(&self) -> Option<za::ViewingConditions> {
        Some(za::ViewingConditions::new(
            self.ppd,
            Some(self.params.display.y_peak),
        ))
    }

    fn evaluate(
        &mut self,
        r: za::Image<'_>,
        d: za::Image<'_>,
        opts: za::EvalOpts<'_>,
    ) -> za::MetricResult<alloc::boxed::Box<dyn za::Evaluation>> {
        use za::ResultMetricExt as _;
        opts.checkpoint()?;
        let (r, d) = za::rgb8_pair(&r, &d)?;
        self.za_fit(r.width, r.height)?;
        let (rp, dp) = (za::contiguous_rgb8(&r), za::contiguous_rgb8(&d));
        if let Some(req) = opts.map {
            let (_, dm) = self
                .score_and_diffmap(&rp, &dp)
                .metric_err_with("cvvdp", Error::kind)?;
            return za::apply_map_request(alloc::boxed::Box::new(dm), req);
        }
        let jod = self.score(&rp, &dp).metric_err_with("cvvdp", Error::kind)?;
        Ok(alloc::boxed::Box::new(za::ScalarEval::single(
            "jod",
            f64::from(jod),
        )))
    }

    fn warm_reference<'m>(
        &'m mut self,
        r: za::Image<'_>,
        opts: za::EvalOpts<'_>,
    ) -> za::MetricResult<alloc::boxed::Box<dyn za::WarmReference + 'm>> {
        use za::ResultMetricExt as _;
        opts.checkpoint()?;
        let r = za::rgb8_view(&r)?;
        self.za_fit(r.width, r.height)?;
        self.warm_reference(&za::contiguous_rgb8(&r))
            .metric_err_with("cvvdp", Error::kind)?;
        Ok(alloc::boxed::Box::new(CvvdpWarm { metric: self }))
    }

    /// cvvdp's video path pools the whole clip into one JOD.
    fn temporal(&self) -> za::Temporal {
        za::Temporal::Pooled
    }

    /// A [`crate::VideoScorer`] session with this instance's display model
    /// and geometry. Requires `info.frame_rate`; the pooled result's
    /// extras record the rate and frame count, since they change the JOD
    /// but are not part of [`za::Metric::id`]. A one-frame clip scores as
    /// the still image (bit-identical to [`za::Metric::evaluate`]).
    fn sequence<'m>(
        &'m mut self,
        info: za::SequenceInfo,
    ) -> za::MetricResult<alloc::boxed::Box<dyn za::Sequence + 'm>> {
        let Some(rate) = info.frame_rate.filter(|r| r.num > 0 && r.den > 0) else {
            return za::fail(
                za::MetricError::new(za::ErrorKind::InvalidConfig)
                    .with_metric("cvvdp")
                    .with_message("cvvdp video needs a positive SequenceInfo::frame_rate"),
            );
        };
        Ok(alloc::boxed::Box::new(CvvdpVideo {
            params: self.params,
            geometry: self.geometry,
            rate,
            scorer: None,
            size: None,
            pushed: 0,
            failed: false,
        }))
    }
}

/// A cvvdp video session over [`crate::VideoScorer`].
struct CvvdpVideo {
    params: CvvdpParams,
    geometry: DisplayGeometry,
    rate: za::FrameRate,
    scorer: Option<crate::VideoScorer>,
    size: Option<(usize, usize)>,
    pushed: u64,
    failed: bool,
}

impl CvvdpVideo {
    fn push_inner(
        &mut self,
        r: za::Image<'_>,
        d: za::Image<'_>,
        opts: za::EvalOpts<'_>,
    ) -> za::MetricResult<()> {
        use za::ResultMetricExt as _;
        opts.checkpoint()?;
        opts.refuse_map("cvvdp")?;
        let (r, d) = za::rgb8_pair(&r, &d)?;
        match self.size {
            Some(s) if s != (r.width, r.height) => {
                return za::fail(
                    za::MetricError::new(za::ErrorKind::DimensionMismatch)
                        .with_metric("cvvdp")
                        .with_message(alloc::format!(
                            "frame {} is {}x{}, the clip started {}x{}",
                            self.pushed,
                            r.width,
                            r.height,
                            s.0,
                            s.1
                        )),
                );
            }
            Some(_) => {}
            None => {
                let fps = (f64::from(self.rate.num) / f64::from(self.rate.den)) as f32;
                self.scorer = Some(
                    crate::VideoScorer::new(
                        r.width as u32,
                        r.height as u32,
                        fps,
                        self.params,
                        self.geometry,
                    )
                    .metric_err_with("cvvdp", Error::kind)?,
                );
                self.size = Some((r.width, r.height));
            }
        }
        let Some(scorer) = self.scorer.as_mut() else {
            return za::fail(za::MetricError::new(za::ErrorKind::Internal).with_metric("cvvdp"));
        };
        scorer
            .push_frame(&za::contiguous_rgb8(&r), &za::contiguous_rgb8(&d))
            .metric_err_with("cvvdp", Error::kind)?;
        self.pushed += 1;
        Ok(())
    }
}

impl za::Sequence for CvvdpVideo {
    fn push(
        &mut self,
        r: za::Image<'_>,
        d: za::Image<'_>,
        opts: za::EvalOpts<'_>,
    ) -> za::MetricResult<Vec<za::FrameEvaluation>> {
        if self.failed {
            return za::fail(
                za::MetricError::new(za::ErrorKind::SequenceOrder)
                    .with_metric("cvvdp")
                    .with_message("push after a failed push"),
            );
        }
        let out = self.push_inner(r, d, opts);
        self.failed = out.is_err();
        out.map(|()| Vec::new())
    }

    fn finish(
        mut self: alloc::boxed::Box<Self>,
        opts: za::EvalOpts<'_>,
    ) -> za::MetricResult<za::SequenceSummary> {
        use za::ResultMetricExt as _;
        opts.checkpoint()?;
        let scorer = match (self.failed, self.scorer.take()) {
            (false, Some(s)) => s,
            _ => {
                return za::fail(
                    za::MetricError::new(za::ErrorKind::SequenceOrder)
                        .with_metric("cvvdp")
                        .with_message("finish after a failed push or with no frames"),
                );
            }
        };
        let jod = scorer.finish().metric_err_with("cvvdp", Error::kind)?;
        let pooled = CvvdpVideoResult {
            jod,
            rate: self.rate,
            frames: self.pushed,
        };
        Ok(za::SequenceSummary::new(
            Vec::new(),
            Some(alloc::boxed::Box::new(pooled)),
            self.pushed,
        ))
    }

    fn frames_pushed(&self) -> u64 {
        self.pushed
    }
}

/// The pooled result of a cvvdp video sequence.
#[derive(Debug, Clone, Copy)]
struct CvvdpVideoResult {
    jod: f32,
    rate: za::FrameRate,
    frames: u64,
}

impl za::Evaluation for CvvdpVideoResult {
    fn score(&self) -> f64 {
        f64::from(self.jod)
    }

    fn scores(&self) -> za::Scores<'_> {
        alloc::boxed::Box::new(core::iter::once((
            alloc::borrow::Cow::Borrowed("jod"),
            f64::from(self.jod),
        )))
    }

    fn extras(&self) -> za::Extras<'_> {
        alloc::boxed::Box::new(
            [
                (
                    alloc::borrow::Cow::Borrowed("frame_rate"),
                    alloc::borrow::Cow::Owned(alloc::format!(
                        "{}/{}",
                        self.rate.num,
                        self.rate.den
                    )),
                ),
                (
                    alloc::borrow::Cow::Borrowed("frames"),
                    alloc::borrow::Cow::Owned(alloc::format!("{}", self.frames)),
                ),
            ]
            .into_iter(),
        )
    }

    fn as_any(&self) -> &dyn core::any::Any {
        self
    }
}

/// A warmed [`Cvvdp`]: candidates reuse the reference DKL planes and
/// Weber pyramid.
struct CvvdpWarm<'m> {
    metric: &'m mut Cvvdp,
}

impl za::WarmReference for CvvdpWarm<'_> {
    fn evaluate(
        &mut self,
        d: za::Image<'_>,
        opts: za::EvalOpts<'_>,
    ) -> za::MetricResult<alloc::boxed::Box<dyn za::Evaluation>> {
        use za::ResultMetricExt as _;
        opts.checkpoint()?;
        let d = za::rgb8_view(&d)?;
        if (d.width, d.height) != (self.metric.width, self.metric.height) {
            return za::fail(
                za::MetricError::new(za::ErrorKind::DimensionMismatch)
                    .with_metric("cvvdp")
                    .with_message(alloc::format!(
                        "warm reference {}x{}, candidate {}x{}",
                        self.metric.width,
                        self.metric.height,
                        d.width,
                        d.height
                    )),
            );
        }
        let dp = za::contiguous_rgb8(&d);
        if let Some(req) = opts.map {
            let mut map = Vec::new();
            let jod = self
                .metric
                .score_with_warm_ref_diffmap(&dp, &mut map)
                .metric_err_with("cvvdp", Error::kind)?;
            return za::apply_map_request(
                alloc::boxed::Box::new(self.metric.za_diffmap(map, jod)),
                req,
            );
        }
        let jod = self
            .metric
            .score_with_warm_ref(&dp)
            .metric_err_with("cvvdp", Error::kind)?;
        Ok(alloc::boxed::Box::new(za::ScalarEval::single(
            "jod",
            f64::from(jod),
        )))
    }

    fn reuses_reference_work(&self) -> bool {
        true
    }
}
