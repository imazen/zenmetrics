#![cfg(feature = "zenpsy")]

use cvvdp::display::DisplayPreset;
use cvvdp::zenpsy::{Cvvdp, CvvdpSpatial, DISTORTION_KEY, MAP_KEY, SCORE_KEY};
use zenpsy_api::zenpixels::{
    ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
};
use zenpsy_api::{
    DynPrepareReference, Erased, ErrorKind, EvalOpts, Evaluation, FrameView, MetricError,
    PatchDecision, PatchSession, WarmReference, fail, prepare_reference,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_map_semantics,
    check_metric, check_patch_resource_plan, check_prepared, check_prepared_erased,
    check_prepared_resource_plan, check_resource_plan,
};

fn mk_frame(buf: &[Vec<f32>; 3], w: u32, h: u32) -> FrameView<'_> {
    let p0 = PlaneView::from_samples(
        &buf[0],
        w,
        h,
        PlaneFormat::new(PlaneRole::R, SampleType::F32),
    )
    .unwrap();
    let p1 = PlaneView::from_samples(
        &buf[1],
        w,
        h,
        PlaneFormat::new(PlaneRole::G, SampleType::F32),
    )
    .unwrap();
    let p2 = PlaneView::from_samples(
        &buf[2],
        w,
        h,
        PlaneFormat::new(PlaneRole::B, SampleType::F32),
    )
    .unwrap();
    FrameView::from(
        PlanarView::new(w, h, &[p0, p1, p2])
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    )
}

#[test]
fn spatial_adapter_matches_native_map_and_score_with_strided_candidates() {
    let (w, h) = (67usize, 55usize);
    let reference: [Vec<f32>; 3] = core::array::from_fn(|channel| {
        (0..w * h)
            .map(|i| ((i * 43 + channel * 59) % 251) as f32 / 255.0)
            .collect()
    });
    let mut distorted = reference.clone();
    for plane in &mut distorted {
        for y in 13..33 {
            plane[y * w + 7..y * w + 24].fill(0.8);
        }
    }

    let stride = w + 7;
    let padded: [Vec<f32>; 3] = core::array::from_fn(|channel| {
        let mut out = vec![f32::NAN; stride * (h - 1) + w];
        for y in 0..h {
            out[y * stride..y * stride + w]
                .copy_from_slice(&distorted[channel][y * w..(y + 1) * w]);
        }
        out
    });
    let planes = core::array::from_fn::<_, 3, _>(|c| {
        PlaneView::from_samples_strided(
            &padded[c],
            w as u32,
            h as u32,
            SampleStride(stride),
            PlaneFormat::new(
                [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                SampleType::F32,
            ),
        )
        .unwrap()
    });
    let candidate = FrameView::from(
        PlanarView::new(w as u32, h as u32, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );

    let mut native = cvvdp::Cvvdp::new(w as u32, h as u32, cvvdp::CvvdpParams::default()).unwrap();
    let mut expected = Vec::new();
    let jod = native
        .score_from_linear_planes_with_diffmap(
            &reference[0],
            &reference[1],
            &reference[2],
            &distorted[0],
            &distorted[1],
            &distorted[2],
            w,
            &mut expected,
        )
        .unwrap();

    let source = mk_frame(&reference, w as u32, h as u32);
    let mut prepared =
        prepare_reference(&CvvdpSpatial::default(), &source, EvalOpts::new()).unwrap();
    let score_only = prepared.score(&candidate, EvalOpts::new()).unwrap();
    assert!(score_only.maps().next().is_none());
    assert_eq!(
        score_only.scores().next().unwrap().value.to_bits(),
        f64::from(jod).to_bits()
    );
    prepared
        .with_evaluation(&candidate, EvalOpts::new().with_map(MAP_KEY), &mut |eval| {
            assert_eq!(
                eval.primary_score().unwrap().value.to_bits(),
                f64::from(jod).to_bits()
            );
            let map = eval.map(MAP_KEY).unwrap();
            for (y, row) in expected.chunks_exact(w).enumerate() {
                let got = map.f32_row(y as u32).unwrap();
                assert!(got.iter().zip(row).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
            Ok(())
        })
        .unwrap();
}

#[test]
fn cvvdp_passes_zenpsy_testkit_and_patch_session_conformance() {
    let profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((64, 64))
        .with_primary_map(None)
        .with_scalar_keys(&[SCORE_KEY, DISTORTION_KEY])
        .with_deterministic(true);

    for preset in [
        DisplayPreset::MacbookPro16,
        DisplayPreset::Standard4k,
        DisplayPreset::StandardFhd,
    ] {
        let mut m = Cvvdp::new(preset);
        assert_conformance(check_metric(&mut m, &profile));
        assert_conformance(check_prepared(&mut m, &profile));
        assert_conformance(check_prepared_erased(
            &Erased::new(Cvvdp::new(preset)).enable_sync().enable_patch(),
            &profile,
        ));
        assert_conformance(check_resource_plan(&m, &profile));
        assert_conformance(check_prepared_resource_plan(&m, &profile));
        assert_conformance(check_patch_resource_plan(&m, &profile));
        assert_conformance(check_erased_resource_plan(
            &Erased::new(Cvvdp::new(preset)),
            &profile,
        ));
        check_patch_fixture(preset);
    }

    // Spatial adapter (supports "diffmap"; refuses max_threads under feature = "parallel").
    let spatial_profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((64, 64))
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY])
        .with_max_threads(Some(!cfg!(feature = "parallel")))
        .with_deterministic(true);
    let mut spatial = CvvdpSpatial::default();
    assert_conformance(check_map_semantics(&mut spatial, &spatial_profile));
    assert_conformance(check_resource_plan(&spatial, &spatial_profile));
    assert_conformance(check_prepared_resource_plan(&spatial, &spatial_profile));
    assert_conformance(check_erased_resource_plan(
        &Erased::new(spatial),
        &spatial_profile,
    ));
}

// The shared fixture's small sample changes can produce JOD 10 even for
// different pixels. Use visible local distortion for the strict improvement
// and full-frame splice checks, with the same comparison bound.
fn check_patch_fixture(preset: DisplayPreset) {
    const SIDE: u32 = 64;
    const TOLERANCE: f64 = 1e-6;
    let opts = EvalOpts::new();
    let src: [Vec<f32>; 3] = core::array::from_fn(|channel| {
        (0..SIDE * SIDE)
            .map(|i| 0.1 + ((i as usize * 41 + channel * 59) % 251) as f32 / 300.0)
            .collect()
    });
    let mut baseline = src.clone();
    for plane in &mut baseline {
        for y in 12..52 {
            for x in 12..52 {
                let value = &mut plane[y * SIDE as usize + x];
                *value = 1.0 - *value;
            }
        }
    }
    let reference = mk_frame(&src, SIDE, SIDE);
    let distorted = mk_frame(&baseline, SIDE, SIDE);
    let metric = Cvvdp::new(preset);
    let prepared = prepare_reference(&metric, &reference, opts).unwrap();
    let mut oracle = prepare_reference(&metric, &reference, opts).unwrap();
    let mut session = prepared.prepare_patch_session(&distorted, opts).unwrap();
    let keys = [SCORE_KEY, DISTORTION_KEY];
    let scores = |out: &zenpsy_api::helpers::Assessment| {
        keys.map(|key| {
            out.scores()
                .find(|score| score.spec.key() == key)
                .unwrap()
                .value
        })
    };
    let current = |session: &_| {
        let mut values = [0.0; 2];
        PatchSession::with_current(session, &mut |out| {
            values = keys.map(|key| out.score(key).unwrap().value);
            Ok(())
        })
        .unwrap();
        values
    };
    let equivalent = |observed: [f64; 2], expected: [f64; 2]| {
        for (actual, reference) in observed.into_iter().zip(expected) {
            assert!(
                (actual - reference).abs() <= TOLERANCE,
                "{preset:?}: {actual} vs {reference}"
            );
        }
    };
    let splice = |dst: &mut [Vec<f32>; 3], rect: PixelRect| {
        for (dst, src) in dst.iter_mut().zip(&src) {
            for y in rect.y..rect.y + rect.height {
                let start = (y * SIDE + rect.x) as usize;
                let row = start..start + rect.width as usize;
                dst[row.clone()].copy_from_slice(&src[row]);
            }
        }
    };
    let base = current(&session);
    assert!(
        base[0] < 10.0,
        "{preset:?} fixture must have visible distortion"
    );
    equivalent(base, scores(&oracle.score(&distorted, opts).unwrap()));
    let rects = [
        PixelRect::new(16, 16, 32, 32),
        PixelRect::new(7, 5, 13, 11),
        PixelRect::new(55, 57, 9, 7),
        PixelRect::new(11, 13, 1, 1),
        PixelRect::new(0, 0, SIDE, SIDE),
    ];
    let invalid = PixelRect::new(SIDE, 0, 1, 1);
    let one_pixel = reference.crop(rects[3]).unwrap();
    assert_eq!(
        session
            .probe_patch(invalid, &one_pixel, opts)
            .err()
            .expect("out-of-bounds patch must fail")
            .error()
            .kind(),
        ErrorKind::DimensionMismatch,
    );
    assert_eq!(current(&session).map(f64::to_bits), base.map(f64::to_bits));
    for (i, rect) in rects.into_iter().enumerate() {
        let mut candidate = baseline.clone();
        splice(&mut candidate, rect);
        let expected = oracle
            .score(&mk_frame(&candidate, SIDE, SIDE), opts)
            .unwrap();
        let patch = reference.crop(rect).unwrap();
        let actual = scores(&session.probe_patch(rect, &patch, opts).unwrap());
        equivalent(actual, scores(&expected));
        if i == 0 || i == rects.len() - 1 {
            assert!(
                actual[0] > base[0],
                "{preset:?} {rect:?}: {actual:?} vs {base:?}"
            );
        }
        assert_eq!(current(&session).map(f64::to_bits), base.map(f64::to_bits));
    }
    let rect = rects[0];
    let patch = reference.crop(rect).unwrap();
    let probed = scores(&session.probe_patch(rect, &patch, opts).unwrap());
    assert_eq!(
        session
            .try_patch(rect, &patch, opts, &mut |out| {
                equivalent(keys.map(|key| out.score(key).unwrap().value), probed);
                Ok(PatchDecision::Rollback)
            })
            .unwrap(),
        PatchDecision::Rollback
    );
    assert_eq!(current(&session).map(f64::to_bits), base.map(f64::to_bits));
    let error = session
        .try_patch(rect, &patch, opts, &mut |_| {
            fail(MetricError::new(ErrorKind::UnsupportedRequest).with_message("patch-sentinel"))
        })
        .unwrap_err();
    assert_eq!(error.error().kind(), ErrorKind::UnsupportedRequest);
    assert_eq!(error.error().message(), Some("patch-sentinel"));
    assert_eq!(current(&session).map(f64::to_bits), base.map(f64::to_bits));

    let mut candidate = baseline.clone();
    for (i, rect) in rects[..3].iter().copied().enumerate() {
        let patch = reference.crop(rect).unwrap();
        splice(&mut candidate, rect);
        if i == 0 {
            assert_eq!(
                session
                    .try_patch(rect, &patch, opts, &mut |_| Ok(PatchDecision::Commit))
                    .unwrap(),
                PatchDecision::Commit
            );
            equivalent(current(&session), probed);
        } else {
            session.apply_patch(rect, &patch, opts).unwrap();
        }
        let expected = oracle
            .score(&mk_frame(&candidate, SIDE, SIDE), opts)
            .unwrap();
        equivalent(current(&session), scores(&expected));
    }
    equivalent(
        scores(&session.reset_candidate(&distorted, opts).unwrap()),
        base,
    );
    session.release_scratch();
}

#[test]
fn cvvdp_try_patch_allocates_zero_and_rolls_back_bit_exact() {
    let (w, h) = (64u32, 64u32);
    let n = (w * h) as usize;
    let mk = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 41 + c * 59 + seed * 23) % 251) as f32) / 300.0)
                .collect()
        })
    };
    let r_buf = mk(1);
    let d_buf = mk(2);
    let c_buf = mk(3);

    let ref_v = mk_frame(&r_buf, w, h);
    let base_v = mk_frame(&d_buf, w, h);
    let cand_v = mk_frame(&c_buf, w, h);
    let rect = PixelRect::new(16, 16, 16, 16);
    let patch_v = cand_v.crop(rect).unwrap();

    let prepared = prepare_reference(
        &Cvvdp::new(DisplayPreset::MacbookPro16),
        &ref_v,
        EvalOpts::new(),
    )
    .unwrap();
    assert_eq!(prepared.patch_halo_pixels(), Some(64));
    let mut sess = prepared
        .prepare_patch_session(&base_v, EvalOpts::new())
        .unwrap();

    sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |e| {
        assert!(e.score(SCORE_KEY).is_some());
        assert!(e.score(DISTORTION_KEY).is_some());
        Ok(PatchDecision::Rollback)
    })
    .unwrap();

    let info = allocation_counter::measure(|| {
        sess.with_current(&mut |_| Ok(())).unwrap();
        sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Rollback)
        })
        .unwrap();
        sess.try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Commit)
        })
        .unwrap();
    });
    assert_eq!(
        info.count_total, 0,
        "steady-state cvvdp PatchSession hot loop allocated {} times",
        info.count_total
    );

    let factory: Box<dyn DynPrepareReference> = Box::new(
        Erased::new(Cvvdp::new(DisplayPreset::Standard4k))
            .enable_sync()
            .enable_patch(),
    );
    let warm = factory
        .warm_reference_erased_sync(&ref_v, EvalOpts::new())
        .expect("sync")
        .unwrap();
    let mut esess = warm
        .warm_patch_session_erased(&base_v, EvalOpts::new())
        .expect("patch")
        .unwrap();
    assert_eq!(
        esess
            .try_patch(rect, &patch_v, EvalOpts::new(), &mut |_| Ok(
                PatchDecision::Commit
            ))
            .unwrap(),
        PatchDecision::Commit
    );
}

#[test]
fn spatial_adapter_independent_strides_and_lending_allocate_zero() {
    let (w, h) = (67usize, 55usize);
    let reference: [Vec<f32>; 3] = core::array::from_fn(|c| {
        (0..w * h)
            .map(|i| ((i * 37 + c * 71) % 251) as f32 / 255.0)
            .collect()
    });
    let mut distorted = reference.clone();
    for plane in &mut distorted {
        for y in 10..34 {
            plane[y * w + 8..y * w + 28].fill(0.75);
        }
    }

    let strides = [w + 3, w + 7, w + 13];
    let make_strided = |src: &[Vec<f32>; 3]| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            let mut out = vec![f32::NAN; strides[c] * (h - 1) + w];
            for y in 0..h {
                out[y * strides[c]..y * strides[c] + w]
                    .copy_from_slice(&src[c][y * w..(y + 1) * w]);
            }
            out
        })
    };
    let r_strided = make_strided(&reference);
    let d_strided = make_strided(&distorted);

    fn as_frame<'a>(
        buf: &'a [Vec<f32>; 3],
        w: usize,
        h: usize,
        strides: [usize; 3],
    ) -> FrameView<'a> {
        let planes = core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples_strided(
                &buf[c],
                w as u32,
                h as u32,
                SampleStride(strides[c]),
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        });
        FrameView::from(
            PlanarView::new(w as u32, h as u32, &planes)
                .unwrap()
                .with_color(ColorSpace::LINEAR_SRGB),
        )
    }
    let ref_frame = as_frame(&r_strided, w, h, strides);
    let cand_frame = as_frame(&d_strided, w, h, strides);

    let mut native = cvvdp::Cvvdp::new(w as u32, h as u32, cvvdp::CvvdpParams::default()).unwrap();
    let mut expected_map = Vec::new();
    let expected_jod = native
        .score_from_linear_planes_with_diffmap(
            &reference[0],
            &reference[1],
            &reference[2],
            &distorted[0],
            &distorted[1],
            &distorted[2],
            w,
            &mut expected_map,
        )
        .unwrap();

    let metric = CvvdpSpatial::default();
    assert!(zenpsy_api::PrepareReference::reference_memory(&metric, w as u32, h as u32).is_some());
    let mut prepared = prepare_reference(&metric, &ref_frame, EvalOpts::new()).unwrap();

    // Warm up candidate & diffmap scratch, capture lent map pointer.
    let mut lent_ptr = 0usize;
    #[allow(unused_mut)]
    let mut run_checks = || {
        prepared
            .with_evaluation(&cand_frame, EvalOpts::new().with_map(MAP_KEY), &mut |ev| {
                assert_eq!(
                    ev.primary_score().unwrap().value.to_bits(),
                    f64::from(expected_jod).to_bits()
                );
                let map = ev.map(MAP_KEY).unwrap();
                lent_ptr = map.f32_row(0).unwrap().as_ptr() as usize;
                for (y, row) in expected_map.chunks_exact(w).enumerate() {
                    let got = map.f32_row(y as u32).unwrap();
                    assert!(got.iter().zip(row).all(|(a, b)| a.to_bits() == b.to_bits()));
                }
                Ok(())
            })
            .unwrap();

        let score_alloc = allocation_counter::measure(|| {
            prepared
                .with_evaluation(&cand_frame, EvalOpts::new(), &mut |ev| {
                    assert_eq!(
                        ev.primary_score().unwrap().value.to_bits(),
                        f64::from(expected_jod).to_bits()
                    );
                    assert!(ev.map(MAP_KEY).is_none());
                    Ok(())
                })
                .unwrap();
        });
        assert_eq!(
            score_alloc.count_total, 0,
            "PreparedCvvdpSpatial score-only allocated {:?}",
            score_alloc
        );

        let map_alloc = allocation_counter::measure(|| {
            prepared
                .with_evaluation(&cand_frame, EvalOpts::new().with_map(MAP_KEY), &mut |ev| {
                    let map = ev.map(MAP_KEY).unwrap();
                    assert_eq!(map.f32_row(0).unwrap().as_ptr() as usize, lent_ptr);
                    Ok(())
                })
                .unwrap();
        });
        assert_eq!(
            map_alloc.count_total, 0,
            "PreparedCvvdpSpatial with_evaluation(diffmap) allocated {:?}",
            map_alloc
        );

        // release_scratch frees candidate buffers while preserving warm ref.
        prepared.release_scratch();
        let after = prepared.score(&cand_frame, EvalOpts::new()).unwrap();
        assert_eq!(
            after.scores().next().unwrap().value.to_bits(),
            f64::from(expected_jod).to_bits()
        );
    };

    // Execute on a 1-thread pool when rayon is enabled so thread-local
    // allocation counting observes the exact serial path without worker-pool noise.
    #[cfg(feature = "parallel")]
    {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        pool.install(run_checks);
    }
    #[cfg(not(feature = "parallel"))]
    {
        run_checks();
    }

    // Also verify incremental PreparedCvvdp handles independent strides zero-copy & 0-alloc.
    let inc_metric = Cvvdp::default();
    let mut inc_prepared = prepare_reference(&inc_metric, &ref_frame, EvalOpts::new()).unwrap();
    inc_prepared
        .with_evaluation(&cand_frame, EvalOpts::new(), &mut |_| Ok(()))
        .unwrap();
    let inc_alloc = allocation_counter::measure(|| {
        inc_prepared
            .with_evaluation(&cand_frame, EvalOpts::new(), &mut |ev| {
                assert!(ev.score(SCORE_KEY).is_some());
                assert!(ev.score(DISTORTION_KEY).is_some());
                Ok(())
            })
            .unwrap();
    });
    assert_eq!(
        inc_alloc.count_total, 0,
        "PreparedCvvdp independent-stride evaluation allocated {:?}",
        inc_alloc
    );
}

#[test]
fn closed_form_resource_plans_exact_retained_and_context_init() {
    use zenpsy_api::{
        FrameSpec, MemoryAmount, MemoryFootprint, Metric, OutputDelivery, PrepareReference,
        ResourceQuery, plan_prepare,
    };

    let (w, h) = (128u32, 96u32);
    let buf: [Vec<f32>; 3] = core::array::from_fn(|_| vec![0.25f32; (w * h) as usize]);
    let frame = mk_frame(&buf, w, h);
    let spec = FrameSpec::from_frame(&frame);

    // Incremental Cvvdp is serial, with a separate native cold-runtime bound.
    let inc = Cvvdp::new(DisplayPreset::Standard4k);
    let inc_prep = plan_prepare(&inc, &ResourceQuery::new(spec.clone())).unwrap();
    assert_eq!(inc_prep.context_init().host().estimate_bytes(), Some(0));
    assert_eq!(
        inc_prep.context_init().host().upper_bound_bytes(),
        Some(if cfg!(target_family = "wasm") {
            0
        } else {
            1024 * 1024
        })
    );
    let inc_ret = match inc_prep.retained().host() {
        MemoryAmount::Exact(b) => b,
        other => panic!("expected exact retained, got {other:?}"),
    };
    assert_eq!(
        inc.reference_memory(w, h).unwrap().persistent_bytes,
        inc_ret
    );
    assert!(inc_prep.prepare_peak().host().estimate_bytes().unwrap() >= inc_ret);
    let prepared = prepare_reference(&inc, &frame, EvalOpts::new()).unwrap();
    let splan = prepared
        .plan_patch_session(&ResourceQuery::new(spec.clone()))
        .unwrap();
    assert!(matches!(splan.retained().host(), MemoryAmount::Exact(_)));
    let session = prepared
        .prepare_patch_session(&frame, EvalOpts::new())
        .unwrap();
    let rect = PixelRect::new(8, 8, 16, 16);
    let pplan = session
        .plan_patch(
            rect,
            &ResourceQuery::new(spec.clone().with_size(rect.width, rect.height)),
        )
        .unwrap();
    assert!(matches!(
        pplan.eval_scratch().host(),
        MemoryAmount::Exact(_)
    ));

    // Spatial CvvdpSpatial: exact retained, feature-gated context_init, exact owned map output.
    let spatial = CvvdpSpatial::new(DisplayPreset::Standard4k);
    let sp_prep = plan_prepare(&spatial, &ResourceQuery::new(spec.clone())).unwrap();
    if cfg!(feature = "parallel") {
        assert!(sp_prep.context_init().host().estimate_bytes().unwrap() > 0);
    } else {
        assert_eq!(sp_prep.context_init(), MemoryFootprint::ZERO);
    }
    assert!(matches!(sp_prep.retained().host(), MemoryAmount::Exact(_)));

    let sp_own = spatial
        .plan_resources(
            &ResourceQuery::new(spec.clone())
                .with_map(MAP_KEY)
                .with_delivery(OutputDelivery::Owned),
        )
        .unwrap();
    let expected_map_out = u64::from(w) * u64::from(h) * 4
        + size_of::<zenpsy_api::helpers::MapData>() as u64
        + size_of::<(zenpsy_api::ScoreSpec, f64)>() as u64;
    assert_eq!(
        sp_own.output().host(),
        MemoryAmount::Exact(expected_map_out)
    );
    let sp_lend = spatial
        .plan_resources(
            &ResourceQuery::new(spec)
                .with_map(MAP_KEY)
                .with_delivery(OutputDelivery::Lending),
        )
        .unwrap();
    assert_eq!(sp_lend.output().host(), MemoryAmount::ZERO);
}

#[test]
fn cvvdp_declares_score_scale_and_density_map_semantics() {
    use zenpsy_api::{Direction, MapNormalization, Metric, ScoreScale, SpatialPooling};

    let inc = Cvvdp::new(DisplayPreset::Standard4k);
    let inc_scores = inc.score_specs();
    assert_eq!(inc_scores.len(), 2);
    assert_eq!(inc_scores[0].key(), SCORE_KEY);
    assert_eq!(inc_scores[0].direction(), Direction::Higher);
    assert_eq!(inc_scores[0].perfect(), Some(10.0));
    assert_eq!(inc_scores[0].scale(), ScoreScale::Psychophysical);
    assert_eq!(inc_scores[1].key(), DISTORTION_KEY);
    assert_eq!(inc_scores[1].direction(), Direction::Lower);
    assert_eq!(inc_scores[1].perfect(), Some(0.0));
    assert_eq!(inc_scores[1].scale(), ScoreScale::LinearEnergy);
    assert_eq!(inc_scores[1].spatial_pooling(), SpatialPooling::Lp(2));
    assert!(inc.map_specs().is_empty());
    assert_eq!(inc.min_size(), Some((8, 8)));

    let sp = CvvdpSpatial::new(DisplayPreset::Standard4k);
    let sp_scores = sp.score_specs();
    assert_eq!(sp_scores.len(), 1);
    assert_eq!(sp_scores[0].key(), SCORE_KEY);
    assert_eq!(sp_scores[0].scale(), ScoreScale::Psychophysical);
    let sp_maps = sp.map_specs();
    assert_eq!(sp_maps.len(), 1);
    assert_eq!(sp_maps[0].key(), MAP_KEY);
    assert_eq!(sp_maps[0].scale(), ScoreScale::LinearEnergy);
    assert_eq!(sp_maps[0].map_normalization(), MapNormalization::Density);
    assert_eq!(sp_maps[0].spatial_pooling(), SpatialPooling::Lp(2));
    assert_eq!(sp.primary_map_key(), Some(MAP_KEY));
    assert_eq!(sp.min_size(), Some((8, 8)));

    let (w, h) = (32u32, 32u32);
    let n = (w * h) as usize;
    let r_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
        (0..n)
            .map(|i| 0.1 + ((i * 19 + c * 37) % 251) as f32 / 300.0)
            .collect()
    });
    let d_buf: [Vec<f32>; 3] = core::array::from_fn(|c| {
        (0..n)
            .map(|i| 0.1 + ((i * 31 + c * 53) % 251) as f32 / 300.0)
            .collect()
    });
    let ref_v = mk_frame(&r_buf, w, h);
    let cand_v = mk_frame(&d_buf, w, h);

    let mut prep_inc = prepare_reference(&inc, &ref_v, EvalOpts::new()).unwrap();
    assert_eq!(prep_inc.score_specs(), inc_scores);
    assert!(prep_inc.map_specs().is_empty());
    let inc_eval = prep_inc.score(&cand_v, EvalOpts::new()).unwrap();
    let energy = inc_eval
        .linear_energy_score()
        .expect("cvvdp.distortion LinearEnergy scalar");
    assert_eq!(energy.spec.key(), DISTORTION_KEY);

    let mut prep_sp = prepare_reference(&sp, &ref_v, EvalOpts::new()).unwrap();
    assert_eq!(prep_sp.score_specs(), sp_scores);
    assert_eq!(prep_sp.map_specs(), sp_maps);
    let sp_eval = prep_sp
        .score(&cand_v, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    let map = sp_eval.map(MAP_KEY).expect("diffmap");
    let full = PixelRect::new(0, 0, w, h);
    let mean_density = map.mean_rect_density(full).unwrap();
    let raw_mean: f64 = (0..h)
        .flat_map(|y| map.f32_row(y).unwrap().iter().copied())
        .map(f64::from)
        .sum::<f64>()
        / (n as f64);
    let rel = (mean_density - raw_mean).abs() / raw_mean.abs().max(1e-6);
    assert!(
        rel < 1e-6,
        "Density full-frame mean_rect_density {mean_density} vs raw mean {raw_mean}"
    );
}

#[test]
fn cvvdp_named_set_and_skip_scores_contracts() {
    use zenpsy_api::{FrameSpec, Metric, MetricResult, ResourceQuery, plan_score};
    fn bits(m: zenpsy_api::MapView<'_>) -> Vec<u32> {
        (0..m.values.height())
            .flat_map(|y| m.f32_row(y).unwrap().iter().copied())
            .map(f32::to_bits)
            .collect()
    }
    fn ek<T>(r: MetricResult<T>) -> ErrorKind {
        r.err().unwrap().error().kind()
    }
    let mk = |a: usize, b: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..32 * 32)
                .map(|i| 0.1 + ((i * a + c * b) % 251) as f32 / 300.0)
                .collect()
        })
    };
    let (r_buf, d_buf) = (mk(19, 37), mk(31, 53));
    let (rf, cf) = (mk_frame(&r_buf, 32, 32), mk_frame(&d_buf, 32, 32));
    let keys = [MAP_KEY];

    let mut sp = CvvdpSpatial::default();
    let base = sp
        .evaluate(&rf, &cf, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    let expected = bits(base.map(MAP_KEY).unwrap());
    let ns = sp
        .evaluate(&rf, &cf, EvalOpts::new().with_maps(&keys))
        .unwrap();
    assert_eq!(bits(ns.map(MAP_KEY).unwrap()), expected);
    assert_eq!(
        ns.primary_score().unwrap().value.to_bits(),
        base.primary_score().unwrap().value.to_bits()
    );

    let mut warm = prepare_reference(&sp, &rf, EvalOpts::new()).unwrap();
    for opts in [
        EvalOpts::new().with_map_only(MAP_KEY),
        EvalOpts::new().with_maps_only(&keys),
        EvalOpts::new().with_native_map_only(),
    ] {
        let out = zenpsy_api::score(&mut sp, &rf, &cf, opts).unwrap();
        assert_eq!(out.scores().count(), 0);
        assert_eq!(bits(out.map(MAP_KEY).unwrap()), expected);
        warm.with_evaluation(&cf, opts, &mut |e| {
            let mut n = 0;
            e.visit_scores(|_| n += 1);
            assert_eq!(n, 0);
            assert_eq!(bits(e.map(MAP_KEY).unwrap()), expected);
            Ok(())
        })
        .unwrap();
    }

    let spec = FrameSpec::from_frame(&rf);
    let q = |ks| ResourceQuery::new(spec.clone()).with_maps(ks);
    let p1 = plan_score(&sp, &ResourceQuery::new(spec.clone()).with_map(MAP_KEY)).unwrap();
    assert_eq!(plan_score(&sp, &q(&keys)).unwrap().output(), p1.output());
    assert_eq!(ek(plan_score(&sp, &q(&[]))), ErrorKind::InvalidConfig);
    assert_eq!(
        ek(plan_score(&sp, &q(&[MAP_KEY, "nope"]))),
        ErrorKind::NoMap
    );
    assert_eq!(
        ek(warm.evaluate(&cf, EvalOpts::new().with_skip_scores(true))),
        ErrorKind::InvalidConfig
    );

    let mut inc = Cvvdp::default();
    assert_eq!(ek(plan_score(&inc, &q(&keys))), ErrorKind::NoMap);
    assert_eq!(ek(plan_score(&inc, &q(&[]))), ErrorKind::InvalidConfig);
    assert_eq!(
        ek(inc.evaluate(&rf, &cf, EvalOpts::new().with_maps(&keys))),
        ErrorKind::NoMap
    );
    assert_eq!(
        ek(inc.evaluate(&rf, &cf, EvalOpts::new().with_skip_scores(true))),
        ErrorKind::InvalidConfig
    );
}
