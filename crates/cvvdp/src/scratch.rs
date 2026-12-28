//! Persistent scratch buffers used by `Cvvdp` to avoid per-call
//! allocations.
//!
//! Four classes of scratch:
//!
//! - **Color planes**: 3× `Vec<f32>` per side (REF + DIST) at full
//!   resolution. Reused across calls; sized to `w * h` once on
//!   `new()`.
//! - **Pyramid scratch**: 5 buffers used by the reduce/expand
//!   passes — see `pyramid::PyramidScratch`.
//! - **Per-band scratch**: per-band `T_p`, `R_p`, `D` buffers sized
//!   to each band's pixel count. Re-used across bands by resizing.
//! - **WeberPyramid slots + per-band workspaces**: 6 `WeberPyramid`
//!   output buffers (one per channel × side) and `n_levels` band
//!   workspaces, each holding the 13 per-band `Vec<f32>` slots
//!   consumed by the band loop. Indexed by band index, so the
//!   parallel band loop can write into them without aliasing.

use alloc::vec;
use alloc::vec::Vec;

use crate::diffmap::DiffmapAccum;
use crate::pyramid::{PyramidScratch, WeberPyramid, WeberPyramidCache};

/// Per-band workspace owned by `Scratch`. Each band index in
/// `fold_bands_parallel` gets its own slot, so the rayon parallel
/// iterator writes into mutually-exclusive memory.
///
/// All fields are `pub(crate)` so the band loop can directly resize
/// + write into them. Sizes match the per-band pixel count.
///
/// **Strip variant (Phase 9.Z.F / chunk 4)**: see
/// [`StripBandWorkspace`] below — a slimmed-down version sized at
/// `R_k × bw` (strip-shaped) rather than `bh × bw` (full-image). For
/// shallow levels (`k < k_split`) the strip walker allocates one
/// `StripBandWorkspace` per shallow level; deep levels reuse the
/// existing full-image `BandWorkspace`.
#[derive(Default)]
pub(crate) struct BandWorkspace {
    // T_p / R_p per channel: CSF-weighted contrasts.
    pub t_p_a: Vec<f32>,
    pub t_p_rg: Vec<f32>,
    pub t_p_vy: Vec<f32>,
    pub r_p_a: Vec<f32>,
    pub r_p_rg: Vec<f32>,
    pub r_p_vy: Vec<f32>,
    // D per channel: post-masking diff.
    pub d_a: Vec<f32>,
    pub d_rg: Vec<f32>,
    pub d_vy: Vec<f32>,
    // mult_mutual intermediates.
    pub m_mm_a: Vec<f32>,
    pub m_mm_rg: Vec<f32>,
    pub m_mm_vy: Vec<f32>,
    pub term_a: Vec<f32>,
    pub term_rg: Vec<f32>,
    pub term_vy: Vec<f32>,
    pub pu_h: Vec<f32>,
}

/// Strip-shaped per-band workspace owned by `Scratch`.
///
/// Chunk 4 of the cvvdp CPU K_SPLIT walker port. For shallow levels
/// (`k < k_split`) the strip walker dispatches band-fold work in
/// row-strips of `R_k` rows × `bw` columns instead of the full
/// `bh × bw` rectangle. Each shallow level gets one
/// `StripBandWorkspace` slot sized at `R_k × bw` (a strict subset of
/// the full band's pixel count for `R_k < bh`).
///
/// At `h_body = 512, k = 0, W = H = 4096`, this is `1148 × 4096 × 4
/// bytes = 18.4 MB` per buffer vs the full-image's `4096 × 4096 × 4
/// bytes = 64 MB` per buffer — a ~3.5× reduction at the level
/// dominating peak heap.
///
/// Mirrors the GPU's `DBandsTransient::new_strip` (cvvdp-gpu
/// `pipeline.rs:6388` allocator). Allocated by
/// [`Scratch::ensure_strip_band_ws`] and consumed by
/// `pipeline::process_shallow_strip_band` (chunk 6's dispatcher).
#[derive(Default)]
pub(crate) struct StripBandWorkspace {
    pub t_p_a: Vec<f32>,
    pub t_p_rg: Vec<f32>,
    pub t_p_vy: Vec<f32>,
    pub r_p_a: Vec<f32>,
    pub r_p_rg: Vec<f32>,
    pub r_p_vy: Vec<f32>,
    pub d_a: Vec<f32>,
    pub d_rg: Vec<f32>,
    pub d_vy: Vec<f32>,
    pub m_mm_a: Vec<f32>,
    pub m_mm_rg: Vec<f32>,
    pub m_mm_vy: Vec<f32>,
    pub term_a: Vec<f32>,
    pub term_rg: Vec<f32>,
    pub term_vy: Vec<f32>,
    pub pu_h: Vec<f32>,
}

impl StripBandWorkspace {
    /// Allocate (or resize) every per-band slot to `n_strip = R_k × bw`
    /// f32 entries.
    pub(crate) fn ensure_strip_sized(&mut self, n_strip: usize) {
        self.t_p_a.clear();
        self.t_p_a.resize(n_strip, 0.0);
        self.t_p_rg.clear();
        self.t_p_rg.resize(n_strip, 0.0);
        self.t_p_vy.clear();
        self.t_p_vy.resize(n_strip, 0.0);
        self.r_p_a.clear();
        self.r_p_a.resize(n_strip, 0.0);
        self.r_p_rg.clear();
        self.r_p_rg.resize(n_strip, 0.0);
        self.r_p_vy.clear();
        self.r_p_vy.resize(n_strip, 0.0);
        self.d_a.clear();
        self.d_a.resize(n_strip, 0.0);
        self.d_rg.clear();
        self.d_rg.resize(n_strip, 0.0);
        self.d_vy.clear();
        self.d_vy.resize(n_strip, 0.0);
        self.m_mm_a.clear();
        self.m_mm_a.resize(n_strip, 0.0);
        self.m_mm_rg.clear();
        self.m_mm_rg.resize(n_strip, 0.0);
        self.m_mm_vy.clear();
        self.m_mm_vy.resize(n_strip, 0.0);
        self.term_a.clear();
        self.term_a.resize(n_strip, 0.0);
        self.term_rg.clear();
        self.term_rg.resize(n_strip, 0.0);
        self.term_vy.clear();
        self.term_vy.resize(n_strip, 0.0);
        self.pu_h.clear();
        self.pu_h.resize(n_strip, 0.0);
    }
}

/// All scratch state owned by a `Cvvdp` instance.
///
/// Layout:
///
/// - `dist_*` / `ref_*`: per-side DKL planes (full resolution).
/// - `pyr`: shared pyramid reduce/expand scratch (legacy slot, used
///   by the cold sequential test path).
/// - `weber_ref` / `weber_dist`: 3 `WeberPyramid` output slots per
///   side. Buffers persist across calls; `weber_contrast_pyr_into`
///   resizes-in-place.
/// - `weber_cache_ref` / `weber_cache_dist`: per-channel pyramid
///   caches (the two intermediate Gaussian pyramids + per-channel
///   PyramidScratch). One cache per channel per side.
/// - `band_ws`: one `BandWorkspace` per band, indexed by band id.
///   Each holds the 16 per-band working Vec<f32>s so the parallel
///   band loop can write into mutually-exclusive memory without
///   aliasing. Grown lazily inside `fold_bands_parallel` to match
///   `n_levels`.
pub(crate) struct Scratch {
    // Source-derived DKL planes for the DIST side (REF lives in the
    // warm reference state when warm_reference has been called).
    pub dist_a: Vec<f32>,
    pub dist_rg: Vec<f32>,
    pub dist_vy: Vec<f32>,
    // Same for REF when not using warm-ref.
    pub ref_a: Vec<f32>,
    pub ref_rg: Vec<f32>,
    pub ref_vy: Vec<f32>,
    // Legacy pyramid scratch — kept for the warm_reference path which
    // builds its own single-side pyramid outside the recycle scaffolding.
    #[allow(dead_code)]
    pub pyr: PyramidScratch,
    // Persistent WeberPyramid output slots (3 per side).
    pub weber_ref: [WeberPyramid; 3],
    pub weber_dist: [WeberPyramid; 3],
    // Per-channel pyramid caches (3 per side).
    pub weber_cache_ref: [WeberPyramidCache; 3],
    pub weber_cache_dist: [WeberPyramidCache; 3],
    // Per-band workspaces. Indexed by band id; grown lazily.
    pub band_ws: Vec<BandWorkspace>,
    // Per-shallow-level strip workspaces. `Some(slots)` only when strip
    // mode is active and the dispatcher has called
    // `ensure_strip_band_ws`. `slots[k]` is a strip-shaped
    // `StripBandWorkspace` for shallow level `k`; deep levels reuse
    // `band_ws[k]` (which is small at deep levels).
    //
    // Chunk 4 of the CPU K_SPLIT walker port. Allocated lazily so
    // Full-mode `Scratch::new` doesn't pay the strip allocator's
    // cost.
    pub strip_band_ws: Option<Vec<StripBandWorkspace>>,
    // Per-band pooled scores reused across calls (length = n_levels).
    pub q_per_ch: Vec<[f32; 3]>,
    // Lazy reusable diffmap accumulator + output plane (zero capacity unless
    // a diffmap is explicitly requested).
    pub diffmap_accum: DiffmapAccum,
    pub diffmap_out: Vec<f32>,
    // Lazy single-row conversion buffer for `Cvvdp::score_pixels`.
    #[cfg(feature = "pixels")]
    pub pixel_row_buf: Vec<u8>,
}

impl Scratch {
    /// Construct with strip-shape pre-allocation for `width × height`
    /// image, `n_levels` weber pyramid bands, and `h_body` rows per
    /// scale-0 strip.
    ///
    /// **Phase 9.Z.F chunk 6 of the CPU K_SPLIT walker port.** At
    /// shallow levels (`k < k_split`) the persistent `weber_dist`,
    /// `weber_cache_dist`, and `weber_ref` slots are sized at
    /// `bw × R_k` via
    /// [`crate::pyramid::WeberPyramid::with_capacity_strip`] /
    /// [`crate::pyramid::WeberPyramidCache::with_capacity_strip`] —
    /// the strip-shape variants documented in those types.
    ///
    /// This constructor is exposed for the strip-major dispatcher
    /// (forthcoming in chunk 6). The Full-mode `Cvvdp` constructor
    /// continues to use [`Self::new`] for full-image allocations.
    ///
    /// **NOTE (2026-05-28): the strip-major dispatcher is not yet
    /// wired through to use this constructor.** The
    /// `with_capacity_strip` methods exist (chunk 6 step 1) but the
    /// existing `weber_contrast_pyr_into` build path writes
    /// full-image-shape outputs, so calling this constructor without
    /// the dispatcher would resize the strip-shape buffers back to
    /// full-image on the first `score*` call. The constructor is here
    /// as an integration point for the next chunk 6 step (the actual
    /// dispatcher). See `crates/cvvdp/docs/CPU_KSPL_HANDOFF_chunks_4_and_6.md`
    /// for the remaining work.
    #[allow(dead_code)]
    pub(crate) fn new_strip(width: usize, height: usize, n_levels: usize, h_body: u32) -> Self {
        let n = width * height;
        Self {
            dist_a: vec![0.0; n],
            dist_rg: vec![0.0; n],
            dist_vy: vec![0.0; n],
            ref_a: vec![0.0; n],
            ref_rg: vec![0.0; n],
            ref_vy: vec![0.0; n],
            pyr: PyramidScratch::default(),
            weber_ref: [
                WeberPyramid::with_capacity_strip(width, height, n_levels, h_body),
                WeberPyramid::with_capacity_strip(width, height, n_levels, h_body),
                WeberPyramid::with_capacity_strip(width, height, n_levels, h_body),
            ],
            weber_dist: [
                WeberPyramid::with_capacity_strip(width, height, n_levels, h_body),
                WeberPyramid::with_capacity_strip(width, height, n_levels, h_body),
                WeberPyramid::with_capacity_strip(width, height, n_levels, h_body),
            ],
            // weber_cache_ref stays default (lazy) — same as `Self::new`.
            // The cold `score()` path uses local caches; this constructor
            // is intended for strip-mode `score_strip` callers which
            // build per-strip caches.
            weber_cache_ref: [
                WeberPyramidCache::default(),
                WeberPyramidCache::default(),
                WeberPyramidCache::default(),
            ],
            weber_cache_dist: [
                WeberPyramidCache::with_capacity_strip(width, height, n_levels, h_body),
                WeberPyramidCache::with_capacity_strip(width, height, n_levels, h_body),
                WeberPyramidCache::with_capacity_strip(width, height, n_levels, h_body),
            ],
            band_ws: Vec::new(),
            strip_band_ws: None,
            q_per_ch: Vec::with_capacity(n_levels),
            diffmap_accum: DiffmapAccum::default(),
            diffmap_out: Vec::new(),
            #[cfg(feature = "pixels")]
            pixel_row_buf: Vec::new(),
        }
    }

    /// Construct with full pre-allocation for `width × height` image and
    /// `n_levels` weber pyramid bands.
    ///
    /// Phase 9.YA Part 2: every per-level Vec<f32> in
    /// `weber_ref` / `weber_dist` (output bands + log_l_bkg) and in
    /// `weber_cache_ref` / `weber_cache_dist` (gauss_img + gauss_l +
    /// inner PyramidScratch) is sized at construction time so the
    /// first `score()` call doesn't take the cold-allocation hit. This
    /// pre-allocation is large (~3 GB at 40 MP for the 6 caches + 6
    /// outputs combined) but the alternative was paying it inside the
    /// first per-call build path. Both `score()` cold path and
    /// `warm_reference` cold-path callers benefit.
    pub(crate) fn new(width: usize, height: usize, n_levels: usize) -> Self {
        let n = width * height;
        Self {
            dist_a: vec![0.0; n],
            dist_rg: vec![0.0; n],
            dist_vy: vec![0.0; n],
            ref_a: vec![0.0; n],
            ref_rg: vec![0.0; n],
            ref_vy: vec![0.0; n],
            pyr: PyramidScratch::default(),
            weber_ref: [
                WeberPyramid::with_capacity(width, height, n_levels),
                WeberPyramid::with_capacity(width, height, n_levels),
                WeberPyramid::with_capacity(width, height, n_levels),
            ],
            weber_dist: [
                WeberPyramid::with_capacity(width, height, n_levels),
                WeberPyramid::with_capacity(width, height, n_levels),
                WeberPyramid::with_capacity(width, height, n_levels),
            ],
            // weber_cache_ref is NOT pre-allocated — it's only used by
            // the cold `score()` path, never by the warm
            // `warm_reference` + `score_with_warm_ref` path (which uses
            // local caches in `build_one_side_warm_ref_into` from
            // Phase 9.YA Part 1). Pre-allocating it would burn ~640 MB
            // of peak heap in the warm path with no benefit.
            //
            // The cold score() path's first call still pays the
            // alloc cost for weber_cache_ref's gauss_img + gauss_l
            // band growth (~213 MB × 6 = 1.3 GB across 3 ref channels'
            // gauss_img + gauss_l). Subsequent calls reuse capacity.
            weber_cache_ref: [
                WeberPyramidCache::default(),
                WeberPyramidCache::default(),
                WeberPyramidCache::default(),
            ],
            // weber_cache_dist IS pre-allocated — it's used by both
            // cold `score()` and warm `score_with_warm_ref` paths.
            // Pre-allocation removes the first-call cost for the
            // distorted-side pyramid build in both modes.
            weber_cache_dist: [
                WeberPyramidCache::with_capacity(width, height, n_levels),
                WeberPyramidCache::with_capacity(width, height, n_levels),
                WeberPyramidCache::with_capacity(width, height, n_levels),
            ],
            band_ws: Vec::new(),
            strip_band_ws: None,
            q_per_ch: Vec::with_capacity(n_levels),
            diffmap_accum: DiffmapAccum::default(),
            diffmap_out: Vec::new(),
            #[cfg(feature = "pixels")]
            pixel_row_buf: Vec::new(),
        }
    }

    /// Candidate-only scratch for shared `&self` warm-reference scoring
    /// (`PreparedCvvdpSpatial::evaluate_shared`), leaving reference buffers empty.
    #[cfg(feature = "zenpsy")]
    pub(crate) fn new_warm_candidate(width: usize, height: usize, n_levels: usize) -> Self {
        let n = width * height;
        Self {
            dist_a: vec![0.0; n],
            dist_rg: vec![0.0; n],
            dist_vy: vec![0.0; n],
            ref_a: Vec::new(),
            ref_rg: Vec::new(),
            ref_vy: Vec::new(),
            pyr: PyramidScratch::default(),
            weber_ref: [
                WeberPyramid::empty(),
                WeberPyramid::empty(),
                WeberPyramid::empty(),
            ],
            weber_dist: [
                WeberPyramid::with_capacity(width, height, n_levels),
                WeberPyramid::with_capacity(width, height, n_levels),
                WeberPyramid::with_capacity(width, height, n_levels),
            ],
            weber_cache_ref: [
                WeberPyramidCache::default(),
                WeberPyramidCache::default(),
                WeberPyramidCache::default(),
            ],
            weber_cache_dist: [
                WeberPyramidCache::with_capacity(width, height, n_levels),
                WeberPyramidCache::with_capacity(width, height, n_levels),
                WeberPyramidCache::with_capacity(width, height, n_levels),
            ],
            band_ws: Vec::new(),
            strip_band_ws: None,
            q_per_ch: Vec::with_capacity(n_levels),
            diffmap_accum: DiffmapAccum::default(),
            diffmap_out: Vec::new(),
            #[cfg(feature = "pixels")]
            pixel_row_buf: Vec::new(),
        }
    }

    /// Grow the per-band workspace slot vector to at least `n_levels`
    /// entries. Called by the band loop before parallel dispatch.
    pub(crate) fn ensure_band_ws(&mut self, n_levels: usize) {
        while self.band_ws.len() < n_levels {
            self.band_ws.push(BandWorkspace::default());
        }
    }

    /// Grow the per-shallow-level strip workspace vector to at least
    /// `k_split` entries. Called by the strip-major dispatcher before
    /// strip iteration. Each shallow level's slot is sized at
    /// `R_k × bw` via [`StripBandWorkspace::ensure_strip_sized`] when
    /// the strip is dispatched.
    ///
    /// Chunk 4 of the CPU K_SPLIT walker port; populated lazily so
    /// the Full-mode path's `Scratch::new` doesn't pay the strip
    /// allocator's cost.
    pub(crate) fn ensure_strip_band_ws(&mut self, k_split: usize) {
        if self.strip_band_ws.is_none() {
            self.strip_band_ws = Some(Vec::new());
        }
        let slots = self.strip_band_ws.as_mut().unwrap();
        while slots.len() < k_split {
            slots.push(StripBandWorkspace::default());
        }
    }

    /// Release candidate-side and diagnostic scratch while preserving
    /// any cached warm reference (`ref_*` and `weber_ref`).
    #[cfg(feature = "zenpsy")]
    pub(crate) fn release_candidate_scratch(&mut self) {
        self.dist_a = Vec::new();
        self.dist_rg = Vec::new();
        self.dist_vy = Vec::new();
        self.weber_dist = [
            WeberPyramid::empty(),
            WeberPyramid::empty(),
            WeberPyramid::empty(),
        ];
        self.weber_cache_dist = [
            WeberPyramidCache::default(),
            WeberPyramidCache::default(),
            WeberPyramidCache::default(),
        ];
        self.band_ws = Vec::new();
        self.strip_band_ws = None;
        self.q_per_ch = Vec::new();
        self.diffmap_accum = DiffmapAccum::default();
        self.diffmap_out = Vec::new();
        #[cfg(feature = "pixels")]
        {
            self.pixel_row_buf = Vec::new();
        }
    }
}

/// Exact closed-form heap accounting for [`crate::zenpsy::CvvdpSpatial`].
///
/// Tracks every buffer owned or temporarily allocated by `NativeCvvdp`,
/// `Scratch::new`, `build_one_side_warm_ref_into`, `build_one_side_dist_into`,
/// `fold_bands_parallel` / `fold_bands_sequential`, and `DiffmapAccum`.
#[cfg(feature = "zenpsy")]
pub(crate) mod plan {
    use super::*;
    use crate::incremental::plan::{vec_grow_once, vec_push_cap};
    use crate::kernels::masking::PU_PADSIZE;
    use crate::pyramid::Band;
    use core::mem::size_of;

    /// Exact retained heap bytes in `PreparedCvvdpSpatial` (`NativeCvvdp`) after
    /// `warm_linear_reference_strided` finishes.
    ///
    /// Note: `Scratch::new` pre-allocates `weber_ref[0..3].log_l_bkg`, and
    /// `finish_weber_from_shared_l` calls `log_l_bkg.clear()` on channels 1 and 2
    /// (freeing their inner `Vec<f32>` buffers while keeping outer capacities).
    pub(crate) fn spatial_retained_bytes(w: usize, h: usize, n_levels: usize) -> u64 {
        let f32_b = size_of::<f32>() as u64;
        let band_b = size_of::<Band>() as u64;
        let vec_b = size_of::<Vec<f32>>() as u64;
        let q_b = size_of::<[f32; 3]>() as u64;

        let n0 = (w as u64).saturating_mul(h as u64);
        let nl = n_levels as u64;
        let mut sum_px = 0u64;
        let (mut bw, mut bh) = (w, h);
        for _ in 0..n_levels {
            sum_px = sum_px.saturating_add((bw as u64).saturating_mul(bh as u64));
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        // NativeCvvdp::freqs (`Vec::with_capacity(n_levels)` from band_frequencies)
        let freqs = nl.saturating_mul(f32_b);
        // 6 full-resolution DKL planes (dist_a/rg/vy + ref_a/rg/vy)
        let dkl = 6u64.saturating_mul(n0).saturating_mul(f32_b);
        // weber_ref[0..3]: 3 band pyramids + ch0 log_l_bkg (ch1/ch2 inner vecs cleared)
        let weber_ref = 3u64
            .saturating_mul(nl)
            .saturating_mul(band_b.saturating_add(vec_b))
            .saturating_add(4u64.saturating_mul(sum_px).saturating_mul(f32_b));
        // weber_dist[0..3]: 3 band pyramids + 3 log_l_bkg pyramids (not yet cleared)
        let weber_dist = 3u64
            .saturating_mul(nl)
            .saturating_mul(band_b.saturating_add(vec_b))
            .saturating_add(6u64.saturating_mul(sum_px).saturating_mul(f32_b));
        // weber_cache_dist[0..3]: 3 * (gauss_img + gauss_l)
        let weber_cache_dist = 6u64
            .saturating_mul(nl)
            .saturating_mul(band_b)
            .saturating_add(6u64.saturating_mul(sum_px).saturating_mul(f32_b));
        // q_per_ch: Vec::with_capacity(n_levels)
        let q_per_ch = nl.saturating_mul(q_b);

        freqs
            .saturating_add(dkl)
            .saturating_add(weber_ref)
            .saturating_add(weber_dist)
            .saturating_add(weber_cache_dist)
            .saturating_add(q_per_ch)
    }

    /// Exact candidate-side buffers allocated by `Scratch::new_warm_candidate`
    /// plus `freqs` clone during `PreparedCvvdpSpatial::evaluate_shared` (and
    /// reallocated by `evaluate` after `release_scratch`).
    pub(crate) fn spatial_shared_candidate_bytes(w: usize, h: usize, n_levels: usize) -> u64 {
        let f32_b = size_of::<f32>() as u64;
        let band_b = size_of::<Band>() as u64;
        let vec_b = size_of::<Vec<f32>>() as u64;
        let q_b = size_of::<[f32; 3]>() as u64;
        let nl = n_levels as u64;
        let n0 = (w as u64).saturating_mul(h as u64);

        let mut sum_px = 0u64;
        let (mut bw, mut bh) = (w, h);
        for _ in 0..n_levels {
            sum_px = sum_px.saturating_add((bw as u64).saturating_mul(bh as u64));
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        let freqs = nl.saturating_mul(f32_b);
        let dkl = 3u64.saturating_mul(n0).saturating_mul(f32_b);
        let weber_dist = 3u64
            .saturating_mul(nl)
            .saturating_mul(band_b.saturating_add(vec_b))
            .saturating_add(6u64.saturating_mul(sum_px).saturating_mul(f32_b));
        let weber_cache_dist = 6u64
            .saturating_mul(nl)
            .saturating_mul(band_b)
            .saturating_add(6u64.saturating_mul(sum_px).saturating_mul(f32_b));
        let q_per_ch = nl.saturating_mul(q_b);

        freqs
            .saturating_add(dkl)
            .saturating_add(weber_dist)
            .saturating_add(weber_cache_dist)
            .saturating_add(q_per_ch)
    }

    /// Exact peak heap bytes during `CvvdpSpatial::warm_reference` (`est`, `bnd`).
    pub(crate) fn spatial_prepare_peak_bytes(
        w: usize,
        h: usize,
        n_levels: usize,
        unpack: u64,
        est_t: usize,
        bnd_t: usize,
    ) -> (u64, u64) {
        let f32_b = size_of::<f32>() as u64;
        let band_b = size_of::<Band>() as u64;
        let vec_b = size_of::<Vec<f32>>() as u64;

        let mut sum_px = 0u64;
        let mut sum_px_grow = 0u64;
        let mut bb_px = 0u64;
        let mut bb_px_grow = 0u64;
        let (mut bw, mut bh) = (w, h);
        for k in 0..n_levels {
            let np = (bw as u64).saturating_mul(bh as u64);
            let np_g = vec_grow_once(bw.saturating_mul(bh), size_of::<f32>()) as u64;
            sum_px = sum_px.saturating_add(np);
            sum_px_grow = sum_px_grow.saturating_add(np_g);
            if k + 1 == n_levels {
                bb_px = np;
                bb_px_grow = np_g;
            }
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        // Initial Scratch::new holds weber_ref[1..2].log_l_bkg before clear()
        let initial_scratch = spatial_retained_bytes(w, h, n_levels)
            .saturating_add(2u64.saturating_mul(sum_px).saturating_mul(f32_b));

        // Local caches inside build_one_side_warm_ref_into:
        // c0.gauss_l + c1.gauss_img + c2.gauss_img (grown via push + extend_from_slice/resize)
        let gauss_hdr = (vec_push_cap(n_levels, size_of::<Band>()) as u64).saturating_mul(band_b);
        let local_gauss =
            3u64.saturating_mul(gauss_hdr.saturating_add(sum_px_grow.saturating_mul(f32_b)));

        // c0.l_exp: n_levels - 1 non-baseband expanded luma planes
        let l_exp_len = n_levels.saturating_sub(1);
        let local_l_exp = (vec_push_cap(l_exp_len, size_of::<Vec<f32>>()) as u64)
            .saturating_mul(vec_b)
            .saturating_add(sum_px_grow.saturating_sub(bb_px_grow).saturating_mul(f32_b));

        // PyramidScratch::vscratch + parallel map_rows_scratch row buffers
        let dw0 = w.div_ceil(2);
        let reduce_row_len = w.saturating_add(2usize.saturating_mul(dw0.saturating_add(24)));
        let expand_row_len = 2usize.saturating_mul(dw0).saturating_add(w);
        let max_row_len = reduce_row_len.max(expand_row_len);
        let vscratch_serial = 3u64
            .saturating_mul(vec_grow_once(max_row_len, size_of::<f32>()) as u64)
            .saturating_mul(f32_b);

        let n0 = w.saturating_mul(h);
        let par_bands = crate::par::n_bands(n0);
        let par_rows_for = |t: usize| -> u64 {
            if cfg!(feature = "parallel") && t > 1 && par_bands > 1 {
                let workers = t.min(par_bands) as u64;
                workers
                    .saturating_mul(max_row_len as u64)
                    .saturating_mul(f32_b)
            } else {
                0
            }
        };

        let _ = bb_px;
        let base = unpack
            .saturating_add(initial_scratch)
            .saturating_add(local_gauss)
            .saturating_add(local_l_exp)
            .saturating_add(vscratch_serial);

        let est = base.saturating_add(par_rows_for(est_t));
        // Small headroom for Rayon join task closures & allocator alignment.
        let slack = if cfg!(feature = "parallel") && bnd_t > 1 {
            if par_bands > 1 { 4096 } else { 2048 }
        } else {
            128
        };
        let bnd = base
            .saturating_add(par_rows_for(bnd_t))
            .saturating_add(slack);
        (est, bnd)
    }

    /// Exact delta peak heap bytes during `PreparedCvvdpSpatial::evaluate` /
    /// `with_evaluation` above `spatial_retained_bytes` (`est`, `bnd`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn spatial_warm_eval_bytes(
        w: usize,
        h: usize,
        n_levels: usize,
        unpack: u64,
        want_map: bool,
        owned_score_bytes: u64,
        est_t: usize,
        bnd_t: usize,
    ) -> (u64, u64) {
        let f32_b = size_of::<f32>() as u64;
        let vec_b = size_of::<Vec<f32>>() as u64;
        let bws_b = size_of::<BandWorkspace>() as u64;

        let n0 = (w as u64).saturating_mul(h as u64);
        let mut sum_px = 0u64;
        let mut sum_px_grow = 0u64;
        let mut bb_px = 0u64;
        let mut bb_px_grow = 0u64;
        let mut pu_h_all_bytes = 0u64;
        let mut pu_h_max_bytes = 0u64;

        let (mut bw, mut bh) = (w, h);
        for k in 0..n_levels {
            let np = (bw as u64).saturating_mul(bh as u64);
            let np_g = vec_grow_once(bw.saturating_mul(bh), size_of::<f32>()) as u64;
            sum_px = sum_px.saturating_add(np);
            sum_px_grow = sum_px_grow.saturating_add(np_g);
            let is_baseband = k + 1 == n_levels;
            if is_baseband {
                bb_px = np;
                bb_px_grow = np_g;
            } else if bw > PU_PADSIZE && bh > PU_PADSIZE {
                let pu = (vec_grow_once(14usize.saturating_mul(bw), size_of::<f32>()) as u64)
                    .saturating_mul(f32_b);
                pu_h_all_bytes = pu_h_all_bytes.saturating_add(pu);
                pu_h_max_bytes = pu_h_max_bytes.max(pu);
            }
            bw = bw.div_ceil(2);
            bh = bh.div_ceil(2);
        }

        // weber_cache_dist[0].l_exp allocated BEFORE weber_dist[0..3].log_l_bkg.clear()
        let l_exp_len = n_levels.saturating_sub(1);
        let l_exp_bytes = (vec_push_cap(l_exp_len, size_of::<Vec<f32>>()) as u64)
            .saturating_mul(vec_b)
            .saturating_add(sum_px_grow.saturating_sub(bb_px_grow).saturating_mul(f32_b));

        // PyramidScratch::vscratch inside weber_cache_dist[0..3]
        let dw0 = w.div_ceil(2);
        let reduce_row_len = w.saturating_add(2usize.saturating_mul(dw0.saturating_add(24)));
        let expand_row_len = 2usize.saturating_mul(dw0).saturating_add(w);
        let max_row_len = reduce_row_len.max(expand_row_len);
        let vscratch_bytes = 3u64
            .saturating_mul(vec_grow_once(max_row_len, size_of::<f32>()) as u64)
            .saturating_mul(f32_b);

        // DiffmapAccum (3 * w*h f32) + diffmap_out (1 * w*h f32)
        let diffmap_bytes = if want_map {
            4u64.saturating_mul(vec_grow_once(w.saturating_mul(h), size_of::<f32>()) as u64)
                .saturating_mul(f32_b)
        } else {
            0
        };

        // weber_dist[0..3].log_l_bkg.clear() frees 3 * sum_px * 4 bytes!
        let freed_dist_log = 3u64.saturating_mul(sum_px).saturating_mul(f32_b);

        let par_bands = crate::par::n_bands(w.saturating_mul(h));

        let delta_for = |t: usize| -> u64 {
            let is_par = cfg!(feature = "parallel") && t > 1;
            let par_pyr_rows = if is_par && par_bands > 1 {
                (t.min(par_bands) as u64)
                    .saturating_mul(max_row_len as u64)
                    .saturating_mul(f32_b)
            } else {
                0
            };

            // Peak 1: end of fill_l_expands (before weber_dist.log_l_bkg.clear()).
            let peak1 = unpack
                .saturating_add(l_exp_bytes)
                .saturating_add(vscratch_bytes)
                .saturating_add(par_pyr_rows);

            // Peak 2: inside fold_bands (+ optional diffmap + owned score vecs).
            // Parallel fold allocates one BandWorkspace per level; sequential uses band_ws[0].
            let band_ws_bytes = if is_par {
                let hdr = (vec_push_cap(n_levels, size_of::<BandWorkspace>()) as u64)
                    .saturating_mul(bws_b);
                // Non-baseband: 15 planes (6 t_p/r_p + 3 d + 3 m_mm + 3 term); baseband: 3 d planes
                let non_bb = 15u64
                    .saturating_mul(sum_px_grow.saturating_sub(bb_px_grow))
                    .saturating_mul(f32_b);
                let bb = 3u64.saturating_mul(bb_px_grow).saturating_mul(f32_b);
                // Parallel pu_blur_fused_minabs_scaled allocates per-band 14*bw rings via map_rows_scratch
                let par_pu_rings = if par_bands > 1 && w > PU_PADSIZE && h > PU_PADSIZE {
                    (t.min(par_bands) as u64)
                        .saturating_mul(14u64)
                        .saturating_mul(w as u64)
                        .saturating_mul(f32_b)
                } else {
                    0
                };
                // collect_bands partial sums vec (tiny: <= 32 * 8 B per channel)
                let par_pool_vec = (par_bands as u64).saturating_mul(32);
                hdr.saturating_add(non_bb)
                    .saturating_add(bb)
                    .saturating_add(pu_h_all_bytes)
                    .saturating_add(par_pu_rings)
                    .saturating_add(par_pool_vec)
            } else {
                let hdr =
                    (vec_push_cap(1, size_of::<BandWorkspace>()) as u64).saturating_mul(bws_b);
                let n0_grow = vec_grow_once(w.saturating_mul(h), size_of::<f32>()) as u64;
                // Sequential: band_ws[0] grows to level-0 pixel count (15 planes if n_levels >= 2, else 9)
                let planes = if n_levels >= 2 { 15u64 } else { 9u64 };
                hdr.saturating_add(planes.saturating_mul(n0_grow).saturating_mul(f32_b))
                    .saturating_add(pu_h_max_bytes)
            };

            let peak2 = unpack
                .saturating_add(l_exp_bytes)
                .saturating_add(vscratch_bytes)
                .saturating_add(band_ws_bytes)
                .saturating_add(diffmap_bytes)
                .saturating_add(owned_score_bytes)
                .saturating_sub(freed_dist_log);

            let _ = (n0, bb_px);
            peak1.max(peak2)
        };

        let est = delta_for(est_t);
        let slack = if cfg!(feature = "parallel") && bnd_t > 1 {
            if par_bands > 1 { 4096 } else { 2048 }
        } else {
            128
        };
        let bnd = delta_for(bnd_t).saturating_add(slack);
        (est, bnd)
    }
}
