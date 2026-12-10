use super::*;
use crate::ingress;

pub(crate) fn fixture(w: usize, h: usize, salt: usize) -> (Vec<u8>, [Vec<f32>; 3]) {
    let bytes: Vec<u8> = (0..w * h * 3)
        .map(|i| ((i * 31 + i / w * 97 + salt * (i % 19)) % 256) as u8)
        .collect();
    let planes = std::array::from_fn(|c| {
        (0..w * h)
            .map(|i| opsin::srgb_to_linear(bytes[i * 3 + c]))
            .collect()
    });
    (bytes, planes)
}
fn input(p: &[Vec<f32>; 3], w: usize, h: usize) -> JxlInput<'_> {
    JxlInput::jxlrgb(Planes::new(p.each_ref().map(Vec::as_slice), w, h, [w; 3]).unwrap())
}
fn padded(p: &[Vec<f32>; 3], w: usize, h: usize) -> [Vec<f32>; 3] {
    std::array::from_fn(|c| {
        let s = w + c + 3;
        let mut v = vec![f32::NAN; s * h];
        for y in 0..h {
            v[y * s..y * s + w].copy_from_slice(&p[c][y * w..(y + 1) * w]);
        }
        v
    })
}
#[test]
fn jxlrgb_matches_every_canonical_map_bit_and_all_five_norms() {
    for (w, h) in [(8, 8), (9, 17), (33, 73), (129, 277), (1031, 137)] {
        let (a, pa) = fixture(w, h, 0);
        let (b, pb) = fixture(w, h, 1);
        let a = ingress::EncodedRows::new(ingress::Samples::U8(&a), w, h, w * 3, 3).unwrap();
        let b = ingress::EncodedRows::new(ingress::Samples::U8(&b), w, h, w * 3, 3).unwrap();
        let expected =
            row_psycho::compute_geometry(&a, &b, 128, 512, &ButteraugliParams::default()).unwrap();
        let map = expected.diffmap.as_ref().unwrap();
        let norms = Norms {
            max: expected.score,
            p1: crate::pnorm(map, 1.0),
            p2: crate::pnorm(map, 2.0),
            p3: expected.pnorm_3,
            p6: crate::pnorm(map, 6.0),
        };
        let aa = padded(&pa, w, h);
        let bb = padded(&pb, w, h);
        let view = |p| JxlInput::jxlrgb(Planes::new(p, w, h, [w + 3, w + 4, w + 5]).unwrap());
        let reference =
            MargarineRef::new(view(aa.each_ref().map(Vec::as_slice)), RdoConfig::default())
                .unwrap();
        let mut scratch = MargarineScratch::default();
        let actual = reference
            .compare(
                view(bb.each_ref().map(Vec::as_slice)),
                &mut scratch,
                MapRequest::Diffmap,
            )
            .unwrap();
        for y in 0..h {
            assert_eq!(
                &actual.diffmap.as_ref().unwrap()[y * w..(y + 1) * w],
                map.row(y),
                "{w}x{h} row {y}"
            );
        }
        assert_eq!(actual.norms, norms, "{w}x{h}");
        let scores = reference
            .compare(
                view(bb.each_ref().map(Vec::as_slice)),
                &mut scratch,
                MapRequest::None,
            )
            .unwrap();
        assert!(scores.diffmap.is_none());
        assert_eq!(scores.norms, norms);
    }
}
// Independent staged inverse, explicitly unlike the composed A_unit bridge.
fn decode_xyb(p: &[Vec<f32>; 3], ij: f32) -> [Vec<f32>; 3] {
    let scale = 255.0 / ij;
    std::array::from_fn(|c| {
        (0..p[0].len())
            .map(|i| {
                let [x, y, b] = [p[0][i], p[1][i], p[2][i]];
                let bias = JXL_BIAS.cbrt();
                let u = [y + x + bias, y - x + bias, b + bias].map(|v| v * v * v - JXL_BIAS);
                (JXL_INVERSE[c][0] as f32 * u[0]
                    + JXL_INVERSE[c][1] as f32 * u[1]
                    + JXL_INVERSE[c][2] as f32 * u[2])
                    * scale
            })
            .collect()
    })
}
fn encode_xyb(p: &[Vec<f32>; 3], ij: f32) -> [Vec<f32>; 3] {
    let mut out: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::new());
    for ((r, g), b) in p[0].iter().zip(&p[1]).zip(&p[2]) {
        let [r, g, b] = [*r, *g, *b].map(|v| v * (ij / 255.0));
        let bias = JXL_BIAS.cbrt();
        let l = (0.30 * r + 0.622 * g + 0.078 * b + JXL_BIAS).cbrt() - bias;
        let m = (0.23 * r + 0.692 * g + 0.078 * b + JXL_BIAS).cbrt() - bias;
        let s = (0.24342269 * r + 0.20476745 * g + 0.55180986 * b + JXL_BIAS).cbrt() - bias;
        out[0].push((l - m) * 0.5);
        out[1].push((l + m) * 0.5);
        out[2].push(s);
    }
    out
}
#[test]
fn cube_a_bridge_matches_staged_inverse_sdr_hdr_both_scales() {
    let mut max_map = 0.0f32;
    let mut max_score = 0.0f64;
    for (w, h) in [(8, 8), (33, 25), (64, 153)] {
        for (ij, ib) in [(255.0, 80.0), (1000.0, 80.0), (1000.0, 1000.0)] {
            for single in [false, true] {
                let (_, a) = fixture(w, h, 0);
                let (_, b) = fixture(w, h, 1);
                let a = encode_xyb(&a, ij);
                let b = encode_xyb(&b, ij);
                let rgb_a = decode_xyb(&a, ij);
                let rgb_b = decode_xyb(&b, ij);
                let pa = padded(&a, w, h);
                let pb = padded(&b, w, h);
                let xyb = |p| {
                    JxlInput::jxl_xyb(
                        Planes::new(p, w, h, [w + 3, w + 4, w + 5]).unwrap(),
                        ij,
                        ib,
                        XybMode::Exact,
                    )
                    .unwrap()
                };
                let config = RdoConfig {
                    intensity_target: ib,
                    single_resolution: single,
                };
                let expected = compare_jxl(
                    input(&rgb_a, w, h),
                    input(&rgb_b, w, h),
                    config,
                    MapRequest::Diffmap,
                )
                .unwrap();
                let actual = compare_jxl(
                    xyb(pa.each_ref().map(Vec::as_slice)),
                    xyb(pb.each_ref().map(Vec::as_slice)),
                    config,
                    MapRequest::Diffmap,
                )
                .unwrap();
                for (a, b) in actual
                    .diffmap
                    .unwrap()
                    .iter()
                    .zip(expected.diffmap.unwrap())
                {
                    max_map = max_map.max((a - b).abs());
                }
                for (a, b) in [
                    actual.norms.max,
                    actual.norms.p1,
                    actual.norms.p2,
                    actual.norms.p3,
                    actual.norms.p6,
                ]
                .into_iter()
                .zip([
                    expected.norms.max,
                    expected.norms.p1,
                    expected.norms.p2,
                    expected.norms.p3,
                    expected.norms.p6,
                ]) {
                    max_score = max_score.max((a - b).abs());
                }
                let same = compare_jxl(
                    xyb(pa.each_ref().map(Vec::as_slice)),
                    xyb(pa.each_ref().map(Vec::as_slice)),
                    config,
                    MapRequest::None,
                )
                .unwrap();
                assert_eq!(same.norms, Norms::default());
            }
        }
    }
    eprintln!("XYB parity: 18 configurations, max_map={max_map:e}, max_norm={max_score:e}");
    assert!(max_map < 0.002, "{max_map}");
    assert!(max_score < 0.0002, "{max_score}");
}
#[test]
fn raw_cube_a_has_fixed_source_to_viewing_intensity_scale() {
    // Gray is an independent algebraic anchor: all JXL absorbance row sums
    // equal one. The large scale difference catches 1/I_J or I_B/I_J mistakes.
    let ij = 1000.0f32;
    let t = 0.25f32;
    let q = (t * ij / 255.0 + JXL_BIAS).cbrt() - JXL_BIAS.cbrt();
    let p = [vec![0.0; 64], vec![q; 64], vec![q; 64]];
    for ib in [80.0, 1000.0] {
        let xyb = JxlInput::jxl_xyb(input(&p, 8, 8).planes, ij, ib, XybMode::Exact).unwrap();
        for (c, a) in xyb.pixel(0, 0).into_iter().enumerate() {
            let e = BA_MATRIX[c].iter().sum::<f64>() * f64::from(t * ib) + f64::from(BA_BIAS[c]);
            assert!((f64::from(a) - e).abs() < 0.0003, "{ib}: {a} {e}");
        }
    }
}
#[test]
fn cheap_mode_is_explicit_and_cannot_mix_with_an_exact_reference() {
    let (_, a) = fixture(33, 25, 0);
    let (_, b) = fixture(33, 25, 1);
    let a = encode_xyb(&a, 255.0);
    let b = encode_xyb(&b, 255.0);
    let source = |p, mode| JxlInput::jxl_xyb(p, 255.0, 80.0, mode).unwrap();
    let a = input(&a, 33, 25).planes;
    let b = input(&b, 33, 25).planes;
    let exact = MargarineRef::new(source(a, XybMode::Exact), RdoConfig::default()).unwrap();
    let cheap =
        MargarineRef::new(source(a, XybMode::ExperimentalLocal), RdoConfig::default()).unwrap();
    let mut scratch = MargarineScratch::default();
    assert!(
        exact
            .compare(
                source(b, XybMode::ExperimentalLocal),
                &mut scratch,
                MapRequest::None
            )
            .is_err()
    );
    assert!(
        cheap
            .compare(source(b, XybMode::Exact), &mut scratch, MapRequest::None)
            .is_err()
    );
    let exact = exact
        .compare(source(b, XybMode::Exact), &mut scratch, MapRequest::None)
        .unwrap();
    let cheap = cheap
        .compare(
            source(b, XybMode::ExperimentalLocal),
            &mut scratch,
            MapRequest::None,
        )
        .unwrap();
    assert_ne!(exact.norms, cheap.norms);
}
fn copy_scale(s: &CachedScale, r: Rect) -> CachedScale {
    let copy = |p: &image::ImageF| {
        let mut out = image::ImageF::new(r.width, r.height);
        for y in 0..r.height {
            out.row_mut(y)
                .copy_from_slice(&p.row(r.y + y)[r.x..r.x + r.width]);
        }
        out.freeze();
        out
    };
    CachedScale {
        bands: psycho::PsychoImage {
            uhf: s.bands.uhf.each_ref().map(copy),
            hf: s.bands.hf.each_ref().map(copy),
            mf: image::Image3F::from_planes(
                copy(s.bands.mf.plane(0)),
                copy(s.bands.mf.plane(1)),
                copy(s.bands.mf.plane(2)),
            ),
            lf: image::Image3F::from_planes(
                copy(s.bands.lf.plane(0)),
                copy(s.bands.lf.plane(1)),
                copy(s.bands.lf.plane(2)),
            ),
        },
        mask: mask::PrecomputedMask {
            mask: copy(&s.mask.mask),
            blurred: copy(&s.mask.blurred),
        },
    }
}
#[test]
fn parent_regions_use_actual_cached_samples_after_input_drop_concurrently() {
    let (w, h) = (129, 277);
    let parent = {
        let (_, p) = fixture(w, h, 0);
        MargarineRef::new(input(&p, w, h), RdoConfig::default()).unwrap()
    };
    for r in [
        Rect {
            x: 0,
            y: 0,
            width: w,
            height: h,
        },
        Rect {
            x: 2,
            y: 4,
            width: 17,
            height: 19,
        },
        Rect {
            x: 110,
            y: 258,
            width: 19,
            height: 19,
        },
    ] {
        let slice = parent.full.slice(r);
        assert_eq!(
            slice.bands.uhf[0].row(0).as_ptr(),
            parent.full.bands.uhf[0].row(r.y)[r.x..].as_ptr()
        );
        assert_eq!(
            slice.mask.blurred.row(0).as_ptr(),
            parent.full.mask.blurred.row(r.y)[r.x..].as_ptr()
        );
        let oracle = MargarineRef {
            config: parent.config,
            cheap: parent.cheap,
            full: copy_scale(&parent.full, r),
            half: parent.half.as_ref().map(|s| {
                copy_scale(
                    s,
                    Rect {
                        x: r.x / 2,
                        y: r.y / 2,
                        width: r.width.div_ceil(2),
                        height: r.height.div_ceil(2),
                    },
                )
            }),
            width: r.width,
            height: r.height,
        };
        let (_, cand) = fixture(r.width, r.height, 1);
        let expected = oracle
            .compare(
                input(&cand, r.width, r.height),
                &mut MargarineScratch::default(),
                MapRequest::Diffmap,
            )
            .unwrap();
        std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        let mut scratch = MargarineScratch::default();
                        for _ in 0..2 {
                            let got = parent
                                .compare_region(
                                    r,
                                    input(&cand, r.width, r.height),
                                    &mut scratch,
                                    MapRequest::Diffmap,
                                )
                                .unwrap();
                            assert_eq!(got.norms, expected.norms);
                            assert_eq!(got.diffmap, expected.diffmap);
                        }
                        scratch.release();
                        assert_eq!(scratch.retained_bytes(), 0);
                    })
                })
                .collect();
            for job in jobs {
                job.join().unwrap();
            }
        });
    }
    for r in [
        Rect {
            x: 1,
            y: 0,
            width: 8,
            height: 8,
        },
        Rect {
            x: 0,
            y: 1,
            width: 8,
            height: 8,
        },
        Rect {
            x: 0,
            y: 0,
            width: 0,
            height: 8,
        },
        Rect {
            x: usize::MAX,
            y: 0,
            width: 8,
            height: 8,
        },
        Rect {
            x: 128,
            y: 0,
            width: 8,
            height: 8,
        },
    ] {
        assert!(parent.validate_region(r).is_err());
    }
    assert!(parent.memory_bytes() <= MargarineRef::memory_estimate(w, h, parent.config).unwrap());
}
#[test]
fn rejects_active_nonfinite_overflow_and_target_mismatch() {
    assert!(Planes::new([&[]; 3], usize::MAX, 2, [usize::MAX; 3]).is_err());
    assert!(Planes::new([&[0.0]; 3], 2, 2, [2; 3]).is_err());
    assert!(Planes::new([&[f32::NAN]; 3], 1, 1, [1; 3]).is_err());
    assert!(Planes::new([&[f32::INFINITY]; 3], 1, 1, [1; 3]).is_err());
    let p = Planes::new([&[f32::MAX]; 3], 1, 1, [1; 3]).unwrap();
    assert!(JxlInput::jxl_xyb(p, 255.0, 80.0, XybMode::Exact).is_err());
    assert!(JxlInput::jxl_xyb(p, 0.0, 80.0, XybMode::Exact).is_err());
    assert!(MargarineRef::new(JxlInput::jxlrgb(p), RdoConfig::default()).is_err());
    let (_, p) = fixture(8, 8, 0);
    let xyb = JxlInput::jxl_xyb(input(&p, 8, 8).planes, 255.0, 1000.0, XybMode::Exact).unwrap();
    assert!(MargarineRef::new(xyb, RdoConfig::default()).is_err());
}

#[test]
fn minimum_bottom_right_region_matches_independently_copied_parent_cache() {
    let (_, pixels) = fixture(128, 96, 0);
    let parent = MargarineRef::new(input(&pixels, 128, 96), RdoConfig::default()).unwrap();
    let r = Rect {
        x: 120,
        y: 88,
        width: 8,
        height: 8,
    };
    let oracle = MargarineRef {
        config: parent.config,
        cheap: parent.cheap,
        full: copy_scale(&parent.full, r),
        half: parent.half.as_ref().map(|s| {
            copy_scale(
                s,
                Rect {
                    x: 60,
                    y: 44,
                    width: 4,
                    height: 4,
                },
            )
        }),
        width: 8,
        height: 8,
    };
    let (_, cand) = fixture(8, 8, 1);
    let mut scratch = MargarineScratch::default();
    for mode in [MapRequest::None, MapRequest::Diffmap] {
        let expected = oracle
            .compare(input(&cand, 8, 8), &mut scratch, mode)
            .unwrap();
        let actual = parent
            .compare_region(r, input(&cand, 8, 8), &mut scratch, mode)
            .unwrap();
        assert_eq!(actual.norms, expected.norms);
        assert_eq!(actual.diffmap, expected.diffmap);
    }
}

#[test]
fn ingress_srgb_u8_lut_matches_butteraugli_opsin_bit_exact() {
    let mut rgb = Vec::with_capacity(256 * 3);
    for v in 0..=255u8 {
        rgb.extend_from_slice(&[v, v, v]);
    }
    let rows = ingress::EncodedRows::new(ingress::Samples::U8(&rgb), 256, 1, 256 * 3, 3).unwrap();
    let linear = rows.linear_strip(0, 1);
    for v in 0..=255u8 {
        let expected = opsin::srgb_to_linear(v).to_bits();
        for c in 0..3 {
            assert_eq!(linear[usize::from(v) * 3 + c].to_bits(), expected);
        }
    }
}
