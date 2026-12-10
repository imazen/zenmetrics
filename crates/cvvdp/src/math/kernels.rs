// One definition for the native eight- and sixteen-lane families.
macro_rules! kernels {
    ($Vector:ident, $Convert:ident, $lanes:literal, $exp:ident, $ln:ident, $pow:ident) => {
        use super::MathPolicy;
        use magetypes::simd::backends::$Convert;
        use magetypes::simd::generic::$Vector;
        /// `out[i] = (xs[i] + offset)^p - offset_pow_p` for every element.
        ///
        /// All inputs must satisfy `xs[i] + offset > 0` so the unchecked
        /// `pow_midp_unchecked` path is sound. The caller passes
        /// `offset_pow_p = offset.powf(p)` (loop-invariant, computed once).
        #[inline(always)]
        pub fn safe_pow_with_offset_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            xs: &[f32],
            out: &mut [f32],
            offset: f32,
            p: f32,
            offset_pow_p: f32,
        ) {
            debug_assert_eq!(xs.len(), out.len());

            type F32x8<T> = $Vector<T>;
            let offset_v = F32x8::<T>::splat_t(token, offset);
            let offset_pow_p_v = F32x8::<T>::splat_t(token, offset_pow_p);
            let exact_offset = F32x8::<T>::splat_t(token, P::scalar_pow(offset, p) - offset_pow_p);

            let (in_chunks, in_tail) = F32x8::<T>::partition_slice_t(token, xs);
            let (out_chunks, out_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            debug_assert_eq!(in_chunks.len(), out_chunks.len());

            for (in_chunk, out_chunk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
                let x = F32x8::<T>::load_t(token, in_chunk);
                let shifted = x + offset_v;
                // pow_midp_unchecked = exp2_midp_unchecked(p * log2_midp_unchecked(x)).
                // Input is guaranteed > 0 because the caller pre-offsets by
                // `offset = SAFE_EPS > 0` and the magnitudes the masking
                // pipeline produces never go below 0.
                let raised = P::$pow(shifted, p);
                let result = raised - offset_pow_p_v;
                // Preserve the scalar offset result when the addition loses x.
                F32x8::<T>::blend(shifted.simd_eq(offset_v), exact_offset, result).store(out_chunk);
            }

            // Evaluate any partial tail via a padded token vector so every lane
            // uses identical polynomial/FMA rounding regardless of slice width.
            if !in_tail.is_empty() {
                let rem = in_tail.len();
                let mut pad = [0.0f32; $lanes];
                pad[..rem].copy_from_slice(in_tail);
                let x = F32x8::<T>::load_t(token, &pad);
                let shifted = x + offset_v;
                let raised = P::$pow(shifted, p);
                let result = raised - offset_pow_p_v;
                let mut out_pad = [0.0f32; $lanes];
                F32x8::<T>::blend(shifted.simd_eq(offset_v), exact_offset, result)
                    .store(&mut out_pad);
                out_tail.copy_from_slice(&out_pad[..rem]);
            }
        }

        /// `out[i] = exp(xs[i])`.
        #[inline(always)]
        pub fn vexp_kernel<T: $Convert, P: MathPolicy>(token: T, xs: &[f32], out: &mut [f32]) {
            debug_assert_eq!(xs.len(), out.len());
            type F32x8<T> = $Vector<T>;

            let (in_chunks, in_tail) = F32x8::<T>::partition_slice_t(token, xs);
            let (out_chunks, out_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            for (in_chunk, out_chunk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
                P::$exp(F32x8::<T>::load_t(token, in_chunk)).store(out_chunk);
            }
            if !in_tail.is_empty() {
                let rem = in_tail.len();
                let mut pad = [0.0f32; $lanes];
                pad[..rem].copy_from_slice(in_tail);
                let mut out_pad = [0.0f32; $lanes];
                P::$exp(F32x8::<T>::load_t(token, &pad)).store(&mut out_pad);
                out_tail.copy_from_slice(&out_pad[..rem]);
            }
        }

        /// `out[i] = ln(xs[i])`. Inputs must be `> 0`.
        #[inline(always)]
        pub fn vlog_kernel<T: $Convert, P: MathPolicy>(token: T, xs: &[f32], out: &mut [f32]) {
            debug_assert_eq!(xs.len(), out.len());
            type F32x8<T> = $Vector<T>;

            let (in_chunks, in_tail) = F32x8::<T>::partition_slice_t(token, xs);
            let (out_chunks, out_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            for (in_chunk, out_chunk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
                P::$ln(F32x8::<T>::load_t(token, in_chunk)).store(out_chunk);
            }
            if !in_tail.is_empty() {
                let rem = in_tail.len();
                let mut pad = [1.0f32; $lanes];
                pad[..rem].copy_from_slice(in_tail);
                let mut out_pad = [0.0f32; $lanes];
                P::$ln(F32x8::<T>::load_t(token, &pad)).store(&mut out_pad);
                out_tail.copy_from_slice(&out_pad[..rem]);
            }
        }

        /// `out[i] = xs[i]^p`. Inputs must be `> 0`.
        #[inline(always)]
        pub fn vpow_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            xs: &[f32],
            out: &mut [f32],
            p: f32,
        ) {
            debug_assert_eq!(xs.len(), out.len());
            type F32x8<T> = $Vector<T>;

            let (in_chunks, in_tail) = F32x8::<T>::partition_slice_t(token, xs);
            let (out_chunks, out_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            for (in_chunk, out_chunk) in in_chunks.iter().zip(out_chunks.iter_mut()) {
                P::$pow(F32x8::<T>::load_t(token, in_chunk), p).store(out_chunk);
            }
            if !in_tail.is_empty() {
                let rem = in_tail.len();
                let mut pad = [1.0f32; $lanes];
                pad[..rem].copy_from_slice(in_tail);
                let mut out_pad = [0.0f32; $lanes];
                P::$pow(F32x8::<T>::load_t(token, &pad), p).store(&mut out_pad);
                out_tail.copy_from_slice(&out_pad[..rem]);
            }
        }

        /// Weber-contrast band fill (pyramid non-baseband levels):
        /// `band[i] = clamp((fine[i] - img_exp[i]) / l, -1000, 1000)`,
        /// `log[i] = log10(l)`, where `l = max(expanded_l[i], 0.01)`.
        /// Replaces a scalar loop whose per-pixel `log10f` dominated the
        /// video profile; the vector `ln * LOG10_E` differs from `log10f` by
        /// ~1 ulp, far below the 1e-3 JOD gate.
        #[inline(always)]
        pub fn vweber_band_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            band: &mut [f32],
            log: &mut [f32],
            fine: &[f32],
            img_exp: &[f32],
            exp_l: &[f32],
        ) {
            debug_assert_eq!(band.len(), log.len());
            debug_assert_eq!(band.len(), fine.len());
            debug_assert_eq!(band.len(), img_exp.len());
            debug_assert_eq!(band.len(), exp_l.len());
            type F32x8<T> = $Vector<T>;
            let floor_v = F32x8::<T>::splat_t(token, 0.01);
            let log10e = F32x8::<T>::splat_t(token, core::f32::consts::LOG10_E);
            let hi = F32x8::<T>::splat_t(token, 1000.0);
            let lo = F32x8::<T>::splat_t(token, -1000.0);
            let (b_chunks, b_tail) = F32x8::<T>::partition_slice_mut_t(token, band);
            let (l_chunks, l_tail) = F32x8::<T>::partition_slice_mut_t(token, log);
            let (f_chunks, f_tail) = F32x8::<T>::partition_slice_t(token, fine);
            let (e_chunks, e_tail) = F32x8::<T>::partition_slice_t(token, img_exp);
            let (x_chunks, x_tail) = F32x8::<T>::partition_slice_t(token, exp_l);
            for ((((b, lg), f), e), x) in b_chunks
                .iter_mut()
                .zip(l_chunks.iter_mut())
                .zip(f_chunks.iter())
                .zip(e_chunks.iter())
                .zip(x_chunks.iter())
            {
                let l = F32x8::<T>::load_t(token, x).max(floor_v);
                let c = (F32x8::<T>::load_t(token, f) - F32x8::<T>::load_t(token, e)) / l;
                c.min(hi).max(lo).store(b);
                (P::$ln(l) * log10e).store(lg);
            }
            for ((((b, lg), f), e), x) in b_tail
                .iter_mut()
                .zip(l_tail.iter_mut())
                .zip(f_tail.iter())
                .zip(e_tail.iter())
                .zip(x_tail.iter())
            {
                let l = x.max(0.01);
                *b = ((f - e) / l).clamp(-1000.0, 1000.0);
                *lg = super::scalar_log10(l);
            }
        }

        // ---------------------------------------------------------------------------
        // Elementwise arithmetic kernels (video path — temporal FIR, masking glue,
        // spatial pooling). Same conventions as the transcendental kernels above:
        // caller-owned `out`, non-fused mul+add so the lane semantics mirror the
        // scalar loops they replace.
        // ---------------------------------------------------------------------------

        /// `dst[i] += a * src[i]` — scalar-broadcast multiply-accumulate
        /// (the temporal FIR inner loop).
        #[inline(always)]
        pub fn vaxpy_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            dst: &mut [f32],
            src: &[f32],
            a: f32,
        ) {
            debug_assert_eq!(dst.len(), src.len());
            type F32x8<T> = $Vector<T>;
            let av = F32x8::<T>::splat_t(token, a);
            let (d_chunks, d_tail) = F32x8::<T>::partition_slice_mut_t(token, dst);
            let (s_chunks, s_tail) = F32x8::<T>::partition_slice_t(token, src);
            for (d_chunk, s_chunk) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                let acc = F32x8::<T>::load_t(token, d_chunk);
                let v = F32x8::<T>::load_t(token, s_chunk);
                (acc + v * av).store(d_chunk);
            }
            for (di, si) in d_tail.iter_mut().zip(s_tail.iter()) {
                *di += a * *si;
            }
        }

        /// `dst[i] = a * src[i]` — scalar-broadcast multiply into a distinct
        /// buffer (the post-blur `mask_c_lin` scaling).
        #[inline(always)]
        pub fn vscale_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            dst: &mut [f32],
            src: &[f32],
            a: f32,
        ) {
            debug_assert_eq!(dst.len(), src.len());
            type F32x8<T> = $Vector<T>;
            let av = F32x8::<T>::splat_t(token, a);
            let (d_chunks, d_tail) = F32x8::<T>::partition_slice_mut_t(token, dst);
            let (s_chunks, s_tail) = F32x8::<T>::partition_slice_t(token, src);
            for (d_chunk, s_chunk) in d_chunks.iter_mut().zip(s_chunks.iter()) {
                (F32x8::<T>::load_t(token, s_chunk) * av).store(d_chunk);
            }
            for (di, si) in d_tail.iter_mut().zip(s_tail.iter()) {
                *di = *si * a;
            }
        }

        /// `out[i] = |x[i] - y[i]|`.
        #[inline(always)]
        pub fn vabs_diff_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            out: &mut [f32],
            x: &[f32],
            y: &[f32],
        ) {
            debug_assert_eq!(out.len(), x.len());
            debug_assert_eq!(out.len(), y.len());
            type F32x8<T> = $Vector<T>;
            let (o_chunks, o_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            let (x_chunks, x_tail) = F32x8::<T>::partition_slice_t(token, x);
            let (y_chunks, y_tail) = F32x8::<T>::partition_slice_t(token, y);
            for ((o_chunk, x_chunk), y_chunk) in o_chunks
                .iter_mut()
                .zip(x_chunks.iter())
                .zip(y_chunks.iter())
            {
                let xv = F32x8::<T>::load_t(token, x_chunk);
                let yv = F32x8::<T>::load_t(token, y_chunk);
                (xv - yv).abs().store(o_chunk);
            }
            for ((oi, xi), yi) in o_tail.iter_mut().zip(x_tail.iter()).zip(y_tail.iter()) {
                *oi = (*xi - *yi).abs();
            }
        }

        /// `out[i] = (|x[i] − y[i]| + offset)^p − offset_pow_p` — the
        /// `vabs_diff` + `safe_pow_with_offset` pair fused into one pass
        /// (the |diff| plane is never materialised). Same per-element op
        /// order as the two-pass chain → bit-identical.
        #[inline(always)]
        pub fn vabs_diff_pow_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            out: &mut [f32],
            x: &[f32],
            y: &[f32],
            offset: f32,
            p: f32,
            offset_pow_p: f32,
        ) {
            debug_assert_eq!(out.len(), x.len());
            debug_assert_eq!(x.len(), y.len());
            type F32x8<T> = $Vector<T>;
            let offset_v = F32x8::<T>::splat_t(token, offset);
            let offset_pow_p_v = F32x8::<T>::splat_t(token, offset_pow_p);
            let exact_offset = F32x8::<T>::splat_t(token, P::scalar_pow(offset, p) - offset_pow_p);
            let (o_chunks, o_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            let (x_chunks, x_tail) = F32x8::<T>::partition_slice_t(token, x);
            let (y_chunks, y_tail) = F32x8::<T>::partition_slice_t(token, y);
            for ((o_chunk, x_chunk), y_chunk) in o_chunks
                .iter_mut()
                .zip(x_chunks.iter())
                .zip(y_chunks.iter())
            {
                let d =
                    (F32x8::<T>::load_t(token, x_chunk) - F32x8::<T>::load_t(token, y_chunk)).abs();
                let shifted = d + offset_v;
                let result = P::$pow(shifted, p) - offset_pow_p_v;
                F32x8::<T>::blend(shifted.simd_eq(offset_v), exact_offset, result).store(o_chunk);
            }
            if !o_tail.is_empty() {
                let rem = o_tail.len();
                let mut xp = [0.0f32; $lanes];
                let mut yp = [0.0f32; $lanes];
                xp[..rem].copy_from_slice(x_tail);
                yp[..rem].copy_from_slice(y_tail);
                let d = (F32x8::<T>::load_t(token, &xp) - F32x8::<T>::load_t(token, &yp)).abs();
                let shifted = d + offset_v;
                let result = P::$pow(shifted, p) - offset_pow_p_v;
                let mut op = [0.0f32; $lanes];
                F32x8::<T>::blend(shifted.simd_eq(offset_v), exact_offset, result).store(&mut op);
                o_tail.copy_from_slice(&op[..rem]);
            }
        }

        /// `out[i] = min(|x[i]|, |y[i]|)` — the mutual-mask raw term.
        #[inline(always)]
        pub fn vmin_abs_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            out: &mut [f32],
            x: &[f32],
            y: &[f32],
        ) {
            debug_assert_eq!(out.len(), x.len());
            debug_assert_eq!(out.len(), y.len());
            type F32x8<T> = $Vector<T>;
            let (o_chunks, o_tail) = F32x8::<T>::partition_slice_mut_t(token, out);
            let (x_chunks, x_tail) = F32x8::<T>::partition_slice_t(token, x);
            let (y_chunks, y_tail) = F32x8::<T>::partition_slice_t(token, y);
            for ((o_chunk, x_chunk), y_chunk) in o_chunks
                .iter_mut()
                .zip(x_chunks.iter())
                .zip(y_chunks.iter())
            {
                let xv = F32x8::<T>::load_t(token, x_chunk);
                let yv = F32x8::<T>::load_t(token, y_chunk);
                xv.abs().min(yv.abs()).store(o_chunk);
            }
            for ((oi, xi), yi) in o_tail.iter_mut().zip(x_tail.iter()).zip(y_tail.iter()) {
                *oi = xi.abs().min(yi.abs());
            }
        }

        /// Weber-contrast non-baseband fill WITHOUT the `log_l_bkg` output —
        /// identical `band` values to [`vweber_band_kernel`]; only the
        /// reference achromatic pyramid's `log_l_bkg` is ever read, so the
        /// other pyramids skip the `log10` and the plane write entirely.
        #[inline(always)]
        pub fn vweber_band_nolog_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            band: &mut [f32],
            fine: &[f32],
            img_exp: &[f32],
            exp_l: &[f32],
        ) {
            debug_assert_eq!(band.len(), fine.len());
            debug_assert_eq!(band.len(), img_exp.len());
            debug_assert_eq!(band.len(), exp_l.len());
            type F32x8<T> = $Vector<T>;
            let floor_v = F32x8::<T>::splat_t(token, 0.01);
            let hi = F32x8::<T>::splat_t(token, 1000.0);
            let lo = F32x8::<T>::splat_t(token, -1000.0);
            let (b_chunks, b_tail) = F32x8::<T>::partition_slice_mut_t(token, band);
            let (f_chunks, f_tail) = F32x8::<T>::partition_slice_t(token, fine);
            let (e_chunks, e_tail) = F32x8::<T>::partition_slice_t(token, img_exp);
            let (x_chunks, x_tail) = F32x8::<T>::partition_slice_t(token, exp_l);
            for (((b, f), e), x) in b_chunks
                .iter_mut()
                .zip(f_chunks.iter())
                .zip(e_chunks.iter())
                .zip(x_chunks.iter())
            {
                let l = F32x8::<T>::load_t(token, x).max(floor_v);
                let c = (F32x8::<T>::load_t(token, f) - F32x8::<T>::load_t(token, e)) / l;
                c.min(hi).max(lo).store(b);
            }
            for (((b, f), e), x) in b_tail
                .iter_mut()
                .zip(f_tail.iter())
                .zip(e_tail.iter())
                .zip(x_tail.iter())
            {
                let l = x.max(0.01);
                *b = ((f - e) / l).clamp(-1000.0, 1000.0);
            }
        }

        /// `d1[i] = a1 * src[i]`, `d2[i] = a2 * src[i]` — one read of `src`
        /// feeding two scale outputs. The transient channel's FIR reads the
        /// same sustained-A planes as channel 0 with different taps.
        #[inline(always)]
        pub fn vscale2_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            d1: &mut [f32],
            d2: &mut [f32],
            src: &[f32],
            a1: f32,
            a2: f32,
        ) {
            debug_assert_eq!(d1.len(), src.len());
            debug_assert_eq!(d2.len(), src.len());
            type F32x8<T> = $Vector<T>;
            let a1v = F32x8::<T>::splat_t(token, a1);
            let a2v = F32x8::<T>::splat_t(token, a2);
            let (d1c, d1t) = F32x8::<T>::partition_slice_mut_t(token, d1);
            let (d2c, d2t) = F32x8::<T>::partition_slice_mut_t(token, d2);
            let (s_chunks, s_tail) = F32x8::<T>::partition_slice_t(token, src);
            for ((o1, o2), s_chunk) in d1c.iter_mut().zip(d2c.iter_mut()).zip(s_chunks.iter()) {
                let v = F32x8::<T>::load_t(token, s_chunk);
                (v * a1v).store(o1);
                (v * a2v).store(o2);
            }
            for ((o1, o2), &sv) in d1t.iter_mut().zip(d2t.iter_mut()).zip(s_tail.iter()) {
                *o1 = sv * a1;
                *o2 = sv * a2;
            }
        }

        /// `d1[i] += a1 * src[i]`, `d2[i] += a2 * src[i]` — dual accumulator
        /// for the shared sustained-A FIR input (channels 0 and 3).
        #[inline(always)]
        pub fn vaxpy2_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            d1: &mut [f32],
            d2: &mut [f32],
            src: &[f32],
            a1: f32,
            a2: f32,
        ) {
            debug_assert_eq!(d1.len(), src.len());
            debug_assert_eq!(d2.len(), src.len());
            type F32x8<T> = $Vector<T>;
            let a1v = F32x8::<T>::splat_t(token, a1);
            let a2v = F32x8::<T>::splat_t(token, a2);
            let (d1c, d1t) = F32x8::<T>::partition_slice_mut_t(token, d1);
            let (d2c, d2t) = F32x8::<T>::partition_slice_mut_t(token, d2);
            let (s_chunks, s_tail) = F32x8::<T>::partition_slice_t(token, src);
            for ((o1, o2), s_chunk) in d1c.iter_mut().zip(d2c.iter_mut()).zip(s_chunks.iter()) {
                let v = F32x8::<T>::load_t(token, s_chunk);
                let acc1 = F32x8::<T>::load_t(token, o1);
                let acc2 = F32x8::<T>::load_t(token, o2);
                (acc1 + v * a1v).store(o1);
                (acc2 + v * a2v).store(o2);
            }
            for ((o1, o2), &sv) in d1t.iter_mut().zip(d2t.iter_mut()).zip(s_tail.iter()) {
                *o1 += a1 * sv;
                *o2 += a2 * sv;
            }
        }

        /// `dst[i] = Σ_k coeffs[k]·srcs[k][off + i]` — the temporal FIR as a
        /// single fused pass: every source plane is read once per output
        /// element instead of once per `vaxpy` tap call (~3× less plane
        /// traffic). The per-element add sequence is `c0·s0` then
        /// `acc + ck·sk` in ascending k — the identical order the
        /// `vscale`-first-tap + `vaxpy` chain produces, so results are
        /// bit-identical to the unfused loop.
        #[inline(always)]
        pub fn vfir_into_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            dst: &mut [f32],
            srcs: &[&[f32]],
            coeffs: &[f32],
            off: usize,
        ) {
            debug_assert_eq!(srcs.len(), coeffs.len());
            debug_assert!(!srcs.is_empty());
            type F32x8<T> = $Vector<T>;
            let (d_chunks, d_tail) = F32x8::<T>::partition_slice_mut_t(token, dst);
            let c0 = F32x8::<T>::splat_t(token, coeffs[0]);
            let mut i = 0usize;
            for dc in d_chunks.iter_mut() {
                let b = off + i;
                let mut acc =
                    F32x8::<T>::load_t(token, srcs[0][b..b + $lanes].try_into().unwrap()) * c0;
                for (s, &c) in srcs[1..].iter().zip(coeffs[1..].iter()) {
                    let v = F32x8::<T>::load_t(token, s[b..b + $lanes].try_into().unwrap());
                    acc += v * F32x8::<T>::splat_t(token, c);
                }
                acc.store(dc);
                i += $lanes;
            }
            for (j, d) in d_tail.iter_mut().enumerate() {
                let b = off + i + j;
                let mut acc = srcs[0][b] * coeffs[0];
                for (s, &c) in srcs[1..].iter().zip(coeffs[1..].iter()) {
                    acc += s[b] * c;
                }
                *d = acc;
            }
        }

        /// Two fused FIR outputs over the same source planes —
        /// `d0[i] = Σ_k c0[k]·srcs[k][off+i]`, `d1[i] = Σ_k c1[k]·srcs[k][off+i]`.
        /// Channel 0 and channel 3 both filter the sustained-A plane with
        /// different taps; sharing the loads halves the source traffic
        /// again. Per-element add order matches the unfused tap chain.
        #[inline(always)]
        pub fn vfir2_into_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            d0: &mut [f32],
            d1: &mut [f32],
            srcs: &[&[f32]],
            coeffs0: &[f32],
            coeffs1: &[f32],
            off: usize,
        ) {
            debug_assert_eq!(d0.len(), d1.len());
            debug_assert_eq!(srcs.len(), coeffs0.len());
            debug_assert_eq!(srcs.len(), coeffs1.len());
            debug_assert!(!srcs.is_empty());
            type F32x8<T> = $Vector<T>;
            let (d0c, d0t) = F32x8::<T>::partition_slice_mut_t(token, d0);
            let (d1c, d1t) = F32x8::<T>::partition_slice_mut_t(token, d1);
            let ca0 = F32x8::<T>::splat_t(token, coeffs0[0]);
            let cb0 = F32x8::<T>::splat_t(token, coeffs1[0]);
            let mut i = 0usize;
            for (o0, o1) in d0c.iter_mut().zip(d1c.iter_mut()) {
                let b = off + i;
                let v0 = F32x8::<T>::load_t(token, srcs[0][b..b + $lanes].try_into().unwrap());
                let mut acc0 = v0 * ca0;
                let mut acc1 = v0 * cb0;
                for ((s, &c0k), &c1k) in srcs[1..]
                    .iter()
                    .zip(coeffs0[1..].iter())
                    .zip(coeffs1[1..].iter())
                {
                    let v = F32x8::<T>::load_t(token, s[b..b + $lanes].try_into().unwrap());
                    acc0 += v * F32x8::<T>::splat_t(token, c0k);
                    acc1 += v * F32x8::<T>::splat_t(token, c1k);
                }
                acc0.store(o0);
                acc1.store(o1);
                i += $lanes;
            }
            for (j, (o0, o1)) in d0t.iter_mut().zip(d1t.iter_mut()).enumerate() {
                let b = off + i + j;
                let mut acc0 = srcs[0][b] * coeffs0[0];
                let mut acc1 = srcs[0][b] * coeffs1[0];
                for ((s, &c0k), &c1k) in srcs[1..]
                    .iter()
                    .zip(coeffs0[1..].iter())
                    .zip(coeffs1[1..].iter())
                {
                    acc0 += s[b] * c0k;
                    acc1 += s[b] * c1k;
                }
                *o0 = acc0;
                *o1 = acc1;
            }
        }

        /// `o1[i] = ((x1[i]·a)·w[i])·b`, `o2[i] = ((x2[i]·a)·w[i])·b` — the
        /// `vmul2_scale2` pair for test and reference CSF weighting in one
        /// pass (the sensitivity map `w` is loaded once).
        #[allow(clippy::too_many_arguments)]
        #[inline(always)]
        pub fn vmul2_scale2_pair_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            o1: &mut [f32],
            o2: &mut [f32],
            x1: &[f32],
            x2: &[f32],
            w: &[f32],
            a: f32,
            b: f32,
        ) {
            debug_assert_eq!(o1.len(), x1.len());
            debug_assert_eq!(o2.len(), x2.len());
            debug_assert_eq!(o1.len(), w.len());
            type F32x8<T> = $Vector<T>;
            let av = F32x8::<T>::splat_t(token, a);
            let bv = F32x8::<T>::splat_t(token, b);
            let (o1c, o1t) = F32x8::<T>::partition_slice_mut_t(token, o1);
            let (o2c, o2t) = F32x8::<T>::partition_slice_mut_t(token, o2);
            let (x1c, x1t) = F32x8::<T>::partition_slice_t(token, x1);
            let (x2c, x2t) = F32x8::<T>::partition_slice_t(token, x2);
            let (w_chunks, w_tail) = F32x8::<T>::partition_slice_t(token, w);
            for ((((p1, p2), v1), v2), wv) in o1c
                .iter_mut()
                .zip(o2c.iter_mut())
                .zip(x1c.iter())
                .zip(x2c.iter())
                .zip(w_chunks.iter())
            {
                let wv = F32x8::<T>::load_t(token, wv);
                ((F32x8::<T>::load_t(token, v1) * av * wv) * bv).store(p1);
                ((F32x8::<T>::load_t(token, v2) * av * wv) * bv).store(p2);
            }
            for ((((p1, p2), &v1), &v2), &wv) in o1t
                .iter_mut()
                .zip(o2t.iter_mut())
                .zip(x1t.iter())
                .zip(x2t.iter())
                .zip(w_tail.iter())
            {
                *p1 = ((v1 * a) * wv) * b;
                *p2 = ((v2 * a) * wv) * b;
            }
        }

        /// Fused `|t[i]−r[i]|·s[i]` followed by the `lp_norm_mean_p2`
        /// accumulation — identical chunk/lane order to running
        /// `vabs_diff_mul_into` then `vlp_norm_mean_p2`, minus the
        /// intermediate plane write+read. Returns the final scalar.
        #[inline(always)]
        pub fn vabs_diff_mul_lp2_sum_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            t: &[f32],
            r: &[f32],
            s: &[f32],
        ) -> f32 {
            const LP_SAFE_EPS: f32 = 1e-5;
            let n = t.len();
            debug_assert_eq!(r.len(), n);
            debug_assert_eq!(s.len(), n);
            if n == 0 {
                return 0.0;
            }
            type F32x8<T> = $Vector<T>;
            let e = F32x8::<T>::splat_t(token, LP_SAFE_EPS);
            let e2 = F32x8::<T>::splat_t(token, LP_SAFE_EPS * LP_SAFE_EPS);
            let (t_chunks, t_tail) = F32x8::<T>::partition_slice_t(token, t);
            let (r_chunks, r_tail) = F32x8::<T>::partition_slice_t(token, r);
            let (s_chunks, s_tail) = F32x8::<T>::partition_slice_t(token, s);
            let mut acc = F32x8::<T>::zero_t(token);
            for ((tc, rc), sc) in t_chunks.iter().zip(r_chunks.iter()).zip(s_chunks.iter()) {
                let d = (F32x8::<T>::load_t(token, tc) - F32x8::<T>::load_t(token, rc)).abs()
                    * F32x8::<T>::load_t(token, sc);
                let u = d.abs() + e;
                acc += u * u - e2;
            }
            let mut sum = acc.reduce_add();
            for ((&tv, &rv), &sv) in t_tail.iter().zip(r_tail.iter()).zip(s_tail.iter()) {
                let d = (tv - rv).abs() * sv;
                let u = d.abs() + LP_SAFE_EPS;
                sum += u * u - LP_SAFE_EPS * LP_SAFE_EPS;
            }
            sum
        }

        /// Shared `(mean + eps)^0.5 − eps^0.5` tail for the `*_lp2` reduce
        /// kernels — applied once to the (possibly band-folded) total sum.

        /// `vxcm_pool_clamp_4ch` without the `d` write — reads the `pow`
        /// planes, computes the clamped diff in-register, and accumulates the
        /// `lp_norm_mean_p2` sum per channel in the identical chunk/lane
        /// order, returning the four final norms.
        #[inline(always)]
        pub fn vxcm_pool_clamp_4ch_sqsum_partial_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            d: &[&[f32]; 4],
            t: &[&[f32]; 4],
            w: &[[f32; 4]; 4],
            d_max: f32,
        ) -> [f32; 4] {
            const LP_SAFE_EPS: f32 = 1e-5;
            let n = d[0].len();
            debug_assert!(d.iter().all(|c| c.len() == n));
            debug_assert!(t.iter().all(|c| c.len() == n));
            type F32x8<T> = $Vector<T>;
            let d_max_v = F32x8::<T>::splat_t(token, d_max);
            let one = F32x8::<T>::splat_t(token, 1.0);
            let e = F32x8::<T>::splat_t(token, LP_SAFE_EPS);
            let e2 = F32x8::<T>::splat_t(token, LP_SAFE_EPS * LP_SAFE_EPS);
            let mut wv = [[F32x8::<T>::zero_t(token); 4]; 4];
            for (k, wv_row) in wv.iter_mut().enumerate() {
                for (cc, wv_e) in wv_row.iter_mut().enumerate() {
                    *wv_e = F32x8::<T>::splat_t(token, w[k][cc]);
                }
            }

            let (t0c, t0t) = F32x8::<T>::partition_slice_t(token, t[0]);
            let (t1c, t1t) = F32x8::<T>::partition_slice_t(token, t[1]);
            let (t2c, t2t) = F32x8::<T>::partition_slice_t(token, t[2]);
            let (t3c, t3t) = F32x8::<T>::partition_slice_t(token, t[3]);
            let t_chunks = [t0c, t1c, t2c, t3c];
            let t_tails = [t0t, t1t, t2t, t3t];
            let (d0c, d0t) = F32x8::<T>::partition_slice_t(token, d[0]);
            let (d1c, d1t) = F32x8::<T>::partition_slice_t(token, d[1]);
            let (d2c, d2t) = F32x8::<T>::partition_slice_t(token, d[2]);
            let (d3c, d3t) = F32x8::<T>::partition_slice_t(token, d[3]);
            let d_chunks = [d0c, d1c, d2c, d3c];
            let d_tails = [d0t, d1t, d2t, d3t];

            let mut acc = [F32x8::<T>::zero_t(token); 4];
            for i in 0..t_chunks[0].len() {
                let tv = [
                    F32x8::<T>::load_t(token, &t_chunks[0][i]),
                    F32x8::<T>::load_t(token, &t_chunks[1][i]),
                    F32x8::<T>::load_t(token, &t_chunks[2][i]),
                    F32x8::<T>::load_t(token, &t_chunks[3][i]),
                ];
                for cc in 0..4 {
                    let m = wv[0][cc] * tv[0]
                        + wv[1][cc] * tv[1]
                        + wv[2][cc] * tv[2]
                        + wv[3][cc] * tv[3];
                    let dv = F32x8::<T>::load_t(token, &d_chunks[cc][i]);
                    let du = dv / (one + m);
                    let fin = (d_max_v * du) / (d_max_v + du);
                    let u = fin.abs() + e;
                    acc[cc] += u * u - e2;
                }
            }
            let mut sums = [
                acc[0].reduce_add(),
                acc[1].reduce_add(),
                acc[2].reduce_add(),
                acc[3].reduce_add(),
            ];
            for i in 0..t_tails[0].len() {
                for cc in 0..4 {
                    let m = w[0][cc] * t_tails[0][i]
                        + w[1][cc] * t_tails[1][i]
                        + w[2][cc] * t_tails[2][i]
                        + w[3][cc] * t_tails[3][i];
                    let du = d_tails[cc][i] / (1.0 + m);
                    let fin = d_max * du / (d_max + du);
                    let u = fin.abs() + LP_SAFE_EPS;
                    sums[cc] += u * u - LP_SAFE_EPS * LP_SAFE_EPS;
                }
            }
            sums
        }

        /// Three-channel masking fold for the still pipeline — one pass
        /// replacing the separate `safe_pow(|M_mm|, q_c)`, `|T−R|+eps)^p`
        /// and scalar pool+clamp passes (`mult_mutual_band_into` steps
        /// 3+4). Per lane, for each channel c:
        ///   `term_c = (ms_c + offset)^qs_c − offset_pow_qs_c`
        ///   `pw_c   = (|t_c − r_c| + offset)^p − offset_pow_p`
        ///   `m_c    = w[0][c]·term_0 + w[1][c]·term_1 + w[2][c]·term_2`
        ///   `du     = pw_c / (1 + m_c)`
        ///   `out_c  = d_max·du / (d_max + du)`
        /// Each stage keeps its original per-element op order (mul/add —
        /// no FMA — plain div), so results are bit-identical to the
        /// three-pass chain. `w` is `XCM_3X3` (`w[in][c]`).
        #[inline(always)]
        #[allow(clippy::too_many_arguments)]
        pub fn mask_fold_pool_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            mut d: [&mut [f32]; 3],
            t: [&[f32]; 3],
            r: [&[f32]; 3],
            mm: [&[f32]; 3],
            offset: f32,
            p: f32,
            offset_pow_p: f32,
            qs: [f32; 3],
            offset_pow_qs: [f32; 3],
            w: &[[f32; 3]; 3],
            d_max: f32,
        ) {
            let n = d[0].len();
            debug_assert!(d[1].len() == n && d[2].len() == n);
            debug_assert!(t.iter().all(|c| c.len() == n));
            debug_assert!(r.iter().all(|c| c.len() == n));
            debug_assert!(mm.iter().all(|c| c.len() == n));
            type F32x8<T> = $Vector<T>;
            let offset_v = F32x8::<T>::splat_t(token, offset);
            let off_p_v = F32x8::<T>::splat_t(token, offset_pow_p);
            let exact_p = F32x8::<T>::splat_t(token, P::scalar_pow(offset, p) - offset_pow_p);
            let off_q_v = offset_pow_qs.map(|o| F32x8::<T>::splat_t(token, o));
            let exact_q = qs.map(|q| P::scalar_pow(offset, q));
            let exact_q = [
                exact_q[0] - offset_pow_qs[0],
                exact_q[1] - offset_pow_qs[1],
                exact_q[2] - offset_pow_qs[2],
            ]
            .map(|v| F32x8::<T>::splat_t(token, v));

            // Two-phase stack tiles: phase 1 evaluates the six
            // transcendentals into `pw`/`tm` (pow constants live), phase
            // 2 runs the XCM pool + clamp (XCM/one/d_max constants live).
            // A single fused loop keeps ~19 vector constants live and
            // spills on 16-vector-register targets; the tile split keeps
            // each phase inside the register file. TILE is a multiple of
            // both native widths so the scalar/vector element split is
            // identical to a whole-slice partition → bit-identical.
            const TILE: usize = 64;
            let n = d[0].len();
            let mut pw = [[0.0f32; TILE]; 3];
            let mut tm = [[0.0f32; TILE]; 3];
            let mut start = 0;
            while start < n {
                let tl = TILE.min(n - start);
                for c in 0..3 {
                    let (tc, tt) = F32x8::<T>::partition_slice_t(token, &t[c][start..start + tl]);
                    let (rc, rt) = F32x8::<T>::partition_slice_t(token, &r[c][start..start + tl]);
                    let (mc, mt) = F32x8::<T>::partition_slice_t(token, &mm[c][start..start + tl]);
                    let (pwc, pwt) = F32x8::<T>::partition_slice_mut_t(token, &mut pw[c][..tl]);
                    let (tmc, tmt) = F32x8::<T>::partition_slice_mut_t(token, &mut tm[c][..tl]);
                    for i in 0..tc.len() {
                        let sh = (F32x8::<T>::load_t(token, &tc[i])
                            - F32x8::<T>::load_t(token, &rc[i]))
                        .abs()
                            + offset_v;
                        let rp = P::$pow(sh, p) - off_p_v;
                        F32x8::<T>::blend(sh.simd_eq(offset_v), exact_p, rp).store(&mut pwc[i]);
                        let mq = F32x8::<T>::load_t(token, &mc[i]) + offset_v;
                        let rq = P::$pow(mq, qs[c]) - off_q_v[c];
                        F32x8::<T>::blend(mq.simd_eq(offset_v), exact_q[c], rq).store(&mut tmc[i]);
                    }
                    if !tt.is_empty() {
                        let rem = tt.len();
                        let mut tp = [0.0f32; $lanes];
                        let mut rp_pad = [0.0f32; $lanes];
                        let mut mp = [0.0f32; $lanes];
                        tp[..rem].copy_from_slice(tt);
                        rp_pad[..rem].copy_from_slice(rt);
                        mp[..rem].copy_from_slice(mt);
                        let sh = (F32x8::<T>::load_t(token, &tp)
                            - F32x8::<T>::load_t(token, &rp_pad))
                        .abs()
                            + offset_v;
                        let rp = P::$pow(sh, p) - off_p_v;
                        let mut pw_pad = [0.0f32; $lanes];
                        F32x8::<T>::blend(sh.simd_eq(offset_v), exact_p, rp).store(&mut pw_pad);
                        pwt.copy_from_slice(&pw_pad[..rem]);
                        let mq = F32x8::<T>::load_t(token, &mp) + offset_v;
                        let rq = P::$pow(mq, qs[c]) - off_q_v[c];
                        let mut tm_pad = [0.0f32; $lanes];
                        F32x8::<T>::blend(mq.simd_eq(offset_v), exact_q[c], rq).store(&mut tm_pad);
                        tmt.copy_from_slice(&tm_pad[..rem]);
                    }
                }
                let one = F32x8::<T>::splat_t(token, 1.0);
                let d_max_v = F32x8::<T>::splat_t(token, d_max);
                let mut wv = [[F32x8::<T>::zero_t(token); 3]; 3];
                for (k, wv_row) in wv.iter_mut().enumerate() {
                    for (cc, wv_e) in wv_row.iter_mut().enumerate() {
                        *wv_e = F32x8::<T>::splat_t(token, w[k][cc]);
                    }
                }
                let pw_sl: [&[f32]; 3] = [&pw[0][..tl], &pw[1][..tl], &pw[2][..tl]];
                let tm_sl: [&[f32]; 3] = [&tm[0][..tl], &tm[1][..tl], &tm[2][..tl]];
                let pc = pw_sl.map(|s| F32x8::<T>::partition_slice_t(token, s));
                let tmc2 = tm_sl.map(|s| F32x8::<T>::partition_slice_t(token, s));
                let dc = d
                    .each_mut()
                    .map(|s| F32x8::<T>::partition_slice_mut_t(token, &mut s[start..start + tl]));
                let nc = pc[0].0.len();
                for i in 0..nc {
                    let tv = [
                        F32x8::<T>::load_t(token, &tmc2[0].0[i]),
                        F32x8::<T>::load_t(token, &tmc2[1].0[i]),
                        F32x8::<T>::load_t(token, &tmc2[2].0[i]),
                    ];
                    for c in 0..3 {
                        let m = wv[0][c] * tv[0] + wv[1][c] * tv[1] + wv[2][c] * tv[2];
                        let dv = F32x8::<T>::load_t(token, &pc[c].0[i]);
                        let du = dv / (one + m);
                        ((d_max_v * du) / (d_max_v + du)).store(&mut dc[c].0[i]);
                    }
                }
                for i in 0..pc[0].1.len() {
                    for c in 0..3 {
                        let m = w[0][c] * tmc2[0].1[i]
                            + w[1][c] * tmc2[1].1[i]
                            + w[2][c] * tmc2[2].1[i];
                        let du = pc[c].1[i] / (1.0 + m);
                        dc[c].1[i] = d_max * du / (d_max + du);
                    }
                }
                start += tl;
            }
        }

        /// Three-channel fused LUT/apply: the `(xs[i]-min)*inv_step` bracket,
        /// its floor and its lane indices are identical across channels, so
        /// phase one computes them once per stack-tile block instead of
        /// three times per block (the index chain was ~40% of
        /// `gather_lerp_exp`'s time: one vector truncate + sixteen scalar
        /// table reads per channel otherwise). Phase two then runs each
        /// channel's gather/exp/apply over the tile, keeping only ~4 stream
        /// pointers + ~4 vector constants live per inner loop — single-loop
        /// fusion spilled registers on 16-vector-register targets (v3).
        /// Per channel, `sens = exp((lerp(luts[c], xs[i]) + offset) * scale)`
        /// feeds the caller's multiply directly, in the caller's exact order:
        ///   `out_a[c][i] = (in_a[c][i] * (band_mul * sens)) * gains[c]`
        ///   `out_b[c][i] = (in_b[c][i] * (band_mul * sens)) * gains[c]`
        /// so results are bit-identical to a per-channel `gather_lerp_exp`
        /// followed by a separate `(v * bm) * gain` pass, while saving the
        /// sens-plane round trip and 2/3 of the index work.
        #[inline(always)]
        pub fn gather_lerp_exp3_apply_kernel<T: $Convert, P: MathPolicy>(
            token: T,
            xs: &[f32],
            luts: [&[f32]; 3],
            min: f32,
            inv_step: f32,
            max_index: f32,
            offset: f32,
            scale: f32,
            band_mul: f32,
            gains: [f32; 3],
            ins_a: [&[f32]; 3],
            ins_b: [&[f32]; 3],
            outs_a: [&mut [f32]; 3],
            outs_b: [&mut [f32]; 3],
        ) {
            assert_eq!(xs.len(), ins_a[0].len());
            for c in 1..3 {
                assert_eq!(xs.len(), ins_a[c].len());
            }
            for c in 0..3 {
                assert_eq!(xs.len(), ins_b[c].len());
                assert_eq!(xs.len(), outs_a[c].len());
                assert_eq!(xs.len(), outs_b[c].len());
                assert!(luts[c].len() >= 2 && max_index < (luts[c].len() - 1) as f32);
            }
            assert!(max_index >= 0.0);
            type V<T> = $Vector<T>;
            const TB: usize = 8;
            let min_v = V::<T>::splat_t(token, min);
            let step_v = V::<T>::splat_t(token, inv_step);
            let zero = V::<T>::zero_t(token);
            let max_v = V::<T>::splat_t(token, max_index);
            let offset_v = V::<T>::splat_t(token, offset);
            let scale_v = V::<T>::splat_t(token, scale);
            let bm_v = V::<T>::splat_t(token, band_mul);
            let gain_v = gains.map(|g| V::<T>::splat_t(token, g));
            let hi_cap = luts.map(|lut| lut.len() - 1);
            let (xc, xt) = V::<T>::partition_slice_t(token, xs);
            let pa = ins_a.map(|s| V::<T>::partition_slice_t(token, s));
            let pb = ins_b.map(|s| V::<T>::partition_slice_t(token, s));
            let oa = outs_a.map(|s| V::<T>::partition_slice_mut_t(token, s));
            let ob = outs_b.map(|s| V::<T>::partition_slice_mut_t(token, s));
            let n = xc.len();
            let pa_c = [&pa[0].0[..n], &pa[1].0[..n], &pa[2].0[..n]];
            let pb_c = [&pb[0].0[..n], &pb[1].0[..n], &pb[2].0[..n]];
            let pa_t = [pa[0].1, pa[1].1, pa[2].1];
            let pb_t = [pb[0].1, pb[1].1, pb[2].1];
            let [(oa0c, oa0t), (oa1c, oa1t), (oa2c, oa2t)] = oa;
            let [(ob0c, ob0t), (ob1c, ob1t), (ob2c, ob2t)] = ob;
            let oa_c = [&mut oa0c[..n], &mut oa1c[..n], &mut oa2c[..n]];
            let ob_c = [&mut ob0c[..n], &mut ob1c[..n], &mut ob2c[..n]];
            let oa_t = [oa0t, oa1t, oa2t];
            let ob_t = [ob0t, ob1t, ob2t];
            let mut lanes_t = [[0i32; $lanes]; TB];
            let mut frac_t = [[0f32; $lanes]; TB];
            let mut blk = 0usize;
            while blk < n {
                let tb = (n - blk).min(TB);
                for t in 0..tb {
                    let idx = ((V::<T>::load_t(token, &xc[blk + t]) - min_v) * step_v)
                        .max(zero)
                        .min(max_v);
                    lanes_t[t] = idx.to_i32().to_array();
                    frac_t[t] = (idx - idx.floor()).to_array();
                }
                for c in 0..3 {
                    let lut = luts[c];
                    let cap = hi_cap[c];
                    let pa_c = pa_c[c];
                    let pb_c = pb_c[c];
                    let oa_c = &mut *oa_c[c];
                    let ob_c = &mut *ob_c[c];
                    for t in 0..tb {
                        let lanes = &lanes_t[t];
                        let lo = V::<T>::from_array_t(
                            token,
                            core::array::from_fn(|j| lut[(lanes[j] as usize).min(cap - 1)]),
                        );
                        let hi = V::<T>::from_array_t(
                            token,
                            core::array::from_fn(|j| lut[(lanes[j] as usize + 1).min(cap)]),
                        );
                        let frac = V::<T>::from_array_t(token, frac_t[t]);
                        let value = lo + frac * (hi - lo);
                        let sens = P::$exp((value + offset_v) * scale_v);
                        let bg = bm_v * sens;
                        let va = V::<T>::load_t(token, &pa_c[blk + t]);
                        let vb = V::<T>::load_t(token, &pb_c[blk + t]);
                        ((va * bg) * gain_v[c]).store(&mut oa_c[blk + t]);
                        ((vb * bg) * gain_v[c]).store(&mut ob_c[blk + t]);
                    }
                }
                blk += tb;
            }
            let n_tail = xt.len();
            for t in 0..n_tail {
                let idx = ((xt[t] - min) * inv_step).clamp(0.0, max_index);
                let floor = super::scalar_floor(idx);
                for c in 0..3 {
                    let lut = luts[c];
                    let lo = (floor as usize).min(lut.len() - 2);
                    let value = lut[lo] + (idx - floor) * (lut[lo + 1] - lut[lo]);
                    let sens = P::scalar_exp((value + offset) * scale);
                    let bg = band_mul * sens;
                    oa_t[c][t] = (pa_t[c][t] * bg) * gains[c];
                    ob_t[c][t] = (pb_t[c][t] * bg) * gains[c];
                }
            }
        }

        /// Uniform-axis LUT interpolation, optionally followed by exp((value+offset)*scale).
        /// The bracket is bounded by `max_index < lut.len()-1`; finite x inputs only.
        #[inline(always)]
        pub fn gather_lerp_kernel<T: $Convert, P: MathPolicy, const EXP: bool>(
            token: T,
            xs: &[f32],
            lut: &[f32],
            min: f32,
            inv_step: f32,
            max_index: f32,
            offset: f32,
            scale: f32,
            out: &mut [f32],
        ) {
            assert_eq!(xs.len(), out.len());
            assert!(lut.len() >= 2 && max_index >= 0.0 && max_index < (lut.len() - 1) as f32);
            type V<T> = $Vector<T>;
            let min_v = V::<T>::splat_t(token, min);
            let step_v = V::<T>::splat_t(token, inv_step);
            let zero = V::<T>::zero_t(token);
            let max_v = V::<T>::splat_t(token, max_index);
            let offset_v = V::<T>::splat_t(token, offset);
            let scale_v = V::<T>::splat_t(token, scale);
            let (xc, xt) = V::<T>::partition_slice_t(token, xs);
            let (oc, ot) = V::<T>::partition_slice_mut_t(token, out);
            // `idx` is clamped to [0, max_index] before `floor`, so
            // trunc == floor and the lane index lies in
            // [0, floor(max_index)] ⊆ [0, lut.len() - 2]. The `.min`
            // clamps below are therefore identity maps — they exist
            // only to prove the bound to the optimizer, replacing the
            // per-lane panic branches a slice index would emit. Lanes
            // come from one vector truncate instead of eight scalar
            // `as usize` saturating casts (each ~7 uops on x86).
            let hi_cap = lut.len() - 1;
            for (x, o) in xc.iter().zip(oc) {
                let idx = ((V::<T>::load_t(token, x) - min_v) * step_v)
                    .max(zero)
                    .min(max_v);
                let floor = idx.floor();
                let lanes = idx.to_i32().to_array();
                let lo = V::<T>::from_array_t(
                    token,
                    core::array::from_fn(|j| lut[(lanes[j] as usize).min(hi_cap - 1)]),
                );
                let hi = V::<T>::from_array_t(
                    token,
                    core::array::from_fn(|j| lut[(lanes[j] as usize + 1).min(hi_cap)]),
                );
                let value = lo + (idx - floor) * (hi - lo);
                if EXP {
                    P::$exp((value + offset_v) * scale_v).store(o);
                } else {
                    value.store(o);
                }
            }
            for (x, o) in xt.iter().zip(ot) {
                let idx = ((*x - min) * inv_step).clamp(0.0, max_index);
                let floor = super::scalar_floor(idx);
                let lo = (floor as usize).min(lut.len() - 2);
                let value = lut[lo] + (idx - floor) * (lut[lo + 1] - lut[lo]);
                *o = if EXP {
                    P::scalar_exp((value + offset) * scale)
                } else {
                    value
                };
            }
        }
    };
}
