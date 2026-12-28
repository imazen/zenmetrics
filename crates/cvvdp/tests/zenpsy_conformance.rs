#![cfg(feature = "zenpsy")]

use cvvdp::display::DisplayPreset;
use cvvdp::zenpsy::{Cvvdp, CvvdpSpatial, DISTORTION_KEY, MAP_KEY, SCORE_KEY};
use zenpsy_api::zenpixels::{
    ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleStride, SampleType,
};
use zenpsy_api::{
    DynPrepareReference, Erased, ErrorKind, EvalOpts, Evaluation, FrameView, InputFormatPreference,
    Metric, MetricError, PatchDecision, PatchSession, StageDecision, StagedPatchSession,
    WarmReference, fail, prepare_reference,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_map_semantics,
    check_max_threads_one, check_metric, check_patch_resource_plan, check_prepared,
    check_prepared_erased, check_prepared_resource_plan, check_resource_plan,
    check_staged_patch_session,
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
        assert_eq!(
            m.preferred_input_format(),
            InputFormatPreference::LinearRgbF32Planar
        );
        assert_conformance(check_metric(&mut m, &profile));
        assert_conformance(check_max_threads_one(&mut m, &profile));
        assert_conformance(check_prepared(&mut m, &profile));
        assert_conformance(check_prepared_erased(
            &Erased::new(Cvvdp::new(preset)).enable_sync().enable_patch(),
            &profile,
        ));
        assert_conformance(check_staged_patch_session(&m, &profile, 1e-6));
        assert_conformance(check_resource_plan(&m, &profile));
        assert_conformance(check_prepared_resource_plan(&m, &profile));
        assert_conformance(check_patch_resource_plan(&m, &profile));
        assert_conformance(check_erased_resource_plan(
            &Erased::new(Cvvdp::new(preset)),
            &profile,
        ));
        check_patch_fixture(preset);
    }

    // Spatial adapter (supports "diffmap", cvvdp.distortion, and max_threads(Some(1))).
    let spatial_profile = MetricProfile::new()
        .with_min_size((8, 8))
        .with_sample_size((64, 64))
        .with_primary_map(Some(MAP_KEY))
        .with_scalar_keys(&[SCORE_KEY, DISTORTION_KEY])
        .with_max_threads(Some(true))
        .with_deterministic(true);
    let mut spatial = CvvdpSpatial::default();
    assert_eq!(
        spatial.preferred_input_format(),
        InputFormatPreference::LinearRgbF32Planar
    );
    assert_conformance(check_metric(&mut spatial, &spatial_profile));
    assert_conformance(check_max_threads_one(&mut spatial, &spatial_profile));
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
        MemoryAmount::Bounded { .. }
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
        + 2 * size_of::<(zenpsy_api::ScoreSpec, f64)>() as u64;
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
    assert_eq!(sp_scores.len(), 2);
    assert_eq!(sp_scores[0].key(), SCORE_KEY);
    assert_eq!(sp_scores[0].scale(), ScoreScale::Psychophysical);
    assert_eq!(sp_scores[1].key(), DISTORTION_KEY);
    assert_eq!(sp_scores[1].direction(), Direction::Lower);
    assert_eq!(sp_scores[1].perfect(), Some(0.0));
    assert_eq!(sp_scores[1].scale(), ScoreScale::LinearEnergy);
    assert_eq!(sp_scores[1].spatial_pooling(), SpatialPooling::Lp(2));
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

#[test]
fn cvvdp_zenpsy_hdr_p3_and_rgb16_match_native_and_fail_closed() {
    use cvvdp::params::{CvvdpParams, DisplayModel, Primaries as CvvdpPrimaries};
    use zenpsy_api::zenpixels::{
        AlphaMode, ContentLightLevel, DiffuseWhite, HdrMetadata, HlgMode, HlgRendering,
        Orientation, PixelBuf, PixelFormat, Primaries, SampleLayout, SignalRange, Transfer,
    };
    use zenpsy_api::{
        FrameSpec, Metric, PatchSession, ResourceQuery, plan_prepare, plan_score, score,
    };

    let (w, h) = (64u32, 48u32);
    let npix = (w * h) as usize;
    let mk_u8 = |delta: i32| -> Vec<u8> {
        let mut out = Vec::with_capacity(npix * 3);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let wave = (((x / 4) * 3 + (y / 4) * 5) % 7) - 3;
                for c in 0..3 {
                    let base = 40 + x * 2 + y * 3 + c * 17;
                    out.push((base + delta * (wave + c - 1)).clamp(0, 255) as u8);
                }
            }
        }
        out
    };
    let mk_u16 = |delta: i32| -> Vec<u16> {
        let mut out = Vec::with_capacity(npix * 3);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let wave = (((x / 4) * 3 + (y / 4) * 5) % 7) - 3;
                for c in 0..3 {
                    let base = 10_000 + x * 420 + y * 510 + c * 4_000;
                    out.push((base + delta * (wave + c - 1)).clamp(0, 65_535) as u16);
                }
            }
        }
        out
    };
    let u16_bytes = |s: &[u16]| -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() * 2);
        for &v in s {
            out.extend_from_slice(&v.to_ne_bytes());
        }
        out
    };
    let f32_bytes = |s: &[f32]| -> Vec<u8> {
        let mut out = Vec::with_capacity(s.len() * 4);
        for &v in s {
            out.extend_from_slice(&v.to_ne_bytes());
        }
        out
    };
    let mk_f32_packed = |scale: f32, delta: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(npix * 3);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let wave = ((((x / 4) * 3 + (y / 4) * 5) % 7) - 3) as f32;
                for c in 0..3 {
                    let base = 0.08 + x as f32 * 0.009 + y as f32 * 0.011 + c as f32 * 0.06;
                    out.push((base + delta * (wave + c as f32 - 1.0)).clamp(0.0, scale));
                }
            }
        }
        out
    };
    let unpack_planar = |interleaved: &[f32]| -> [Vec<f32>; 3] {
        let mut planes = [
            Vec::with_capacity(npix),
            Vec::with_capacity(npix),
            Vec::with_capacity(npix),
        ];
        for px in interleaved.as_chunks::<3>().0 {
            planes[0].push(px[0]);
            planes[1].push(px[1]);
            planes[2].push(px[2]);
        }
        planes
    };
    let assert_zero_warm_allocs =
        |label: &str,
         mut warm: zenpsy_api::PreparedReference<cvvdp::zenpsy::PreparedCvvdp>,
         cand: &FrameView<'_>,
         expected_jod: f64| {
            warm.with_evaluation(cand, EvalOpts::new(), &mut |_| Ok(()))
                .unwrap();
            let usage = allocation_counter::measure(|| {
                warm.with_evaluation(cand, EvalOpts::new(), &mut |e| {
                    let got = e.primary_score().unwrap().value;
                    assert!(
                        (got - expected_jod).abs() < 1e-6,
                        "{label}: warm={got} vs expected={expected_jod}"
                    );
                    Ok(())
                })
                .unwrap();
            });
            assert_eq!(
                usage.count_total, 0,
                "{label}: warm steady-state lending allocated {} times",
                usage.count_total
            );
        };
    let hdr_meta = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);

    // 1. SDR RGB8 Display P3 + sRGB matches native Cvvdp with DisplayP3 primaries.
    let p3_srgb_fmt = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let r8 = mk_u8(0);
    let d8 = mk_u8(12);
    let r_p3_8 = PixelBuf::from_bytes(r8.clone(), w, h, p3_srgb_fmt.clone()).unwrap();
    let d_p3_8 = PixelBuf::from_bytes(d8.clone(), w, h, p3_srgb_fmt).unwrap();
    let p3_sdr_model = DisplayModel {
        primaries: CvvdpPrimaries::DisplayP3,
        ..DisplayPreset::Standard4k.model()
    };
    let mut native_p3_8 = cvvdp::Cvvdp::with_geometry(
        w,
        h,
        CvvdpParams {
            display: p3_sdr_model,
            ..CvvdpParams::default()
        },
        DisplayPreset::Standard4k.geometry(),
    )
    .unwrap();
    let native_p3_8_jod = f64::from(native_p3_8.score(&r8, &d8).unwrap());
    let mut sdr_metric = Cvvdp::new(DisplayPreset::Standard4k);
    let rf_p3_8 = FrameView::from(r_p3_8.as_view());
    let df_p3_8 = FrameView::from(d_p3_8.as_view());
    let got_p3_8 = score(&mut sdr_metric, &rf_p3_8, &df_p3_8, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert!(
        (got_p3_8 - native_p3_8_jod).abs() < 1e-3,
        "p3_srgb8: zenpsy={got_p3_8} vs native={native_p3_8_jod}"
    );
    let ident_p3_8 = score(&mut sdr_metric, &rf_p3_8, &rf_p3_8, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert_eq!(ident_p3_8, 10.0);
    // Display P3 score must differ from interpreting identical bytes as BT.709.
    let bt709_r8 = PixelBuf::from_bytes(r8.clone(), w, h, PixelFormat::RGB8_SRGB).unwrap();
    let bt709_d8 = PixelBuf::from_bytes(d8.clone(), w, h, PixelFormat::RGB8_SRGB).unwrap();
    let got_bt709_8 = score(
        &mut sdr_metric,
        &FrameView::from(bt709_r8.as_view()),
        &FrameView::from(bt709_d8.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(
        (got_p3_8 - got_bt709_8).abs() > 1e-4,
        "Display P3 must not silently relabel as BT.709: p3={got_p3_8} bt709={got_bt709_8}"
    );
    let warm_p3_8 = prepare_reference(&sdr_metric, &rf_p3_8, EvalOpts::new()).unwrap();
    assert_zero_warm_allocs("p3_srgb8", warm_p3_8, &df_p3_8, got_p3_8);

    // Also verify RGB16 sRGB BT.709, Display P3, and BT.2020 match Cvvdp::score_u16.
    let r16 = mk_u16(0);
    let d16 = mk_u16(900);
    for (name, primaries, cp) in [
        ("bt709_srgb16", Primaries::Bt709, CvvdpPrimaries::Bt709),
        ("p3_srgb16", Primaries::DisplayP3, CvvdpPrimaries::DisplayP3),
        ("bt2020_srgb16", Primaries::Bt2020, CvvdpPrimaries::Bt2020),
    ] {
        let fmt = PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::rgb(
                primaries,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let rb = PixelBuf::from_bytes(u16_bytes(&r16), w, h, fmt.clone()).unwrap();
        let db = PixelBuf::from_bytes(u16_bytes(&d16), w, h, fmt).unwrap();
        let mut native = cvvdp::Cvvdp::with_geometry(
            w,
            h,
            CvvdpParams {
                display: DisplayModel {
                    primaries: cp,
                    ..DisplayPreset::Standard4k.model()
                },
                ..CvvdpParams::default()
            },
            DisplayPreset::Standard4k.geometry(),
        )
        .unwrap();
        let expected = f64::from(native.score_u16(&r16, &d16).unwrap());
        let got = score(
            &mut sdr_metric,
            &FrameView::from(rb.as_view()),
            &FrameView::from(db.as_view()),
            EvalOpts::new(),
        )
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
        assert!(
            (got - expected).abs() < 1e-3,
            "{name}: zenpsy={got} vs native={expected}"
        );
    }

    // 2. HDR PQ RGB16 (BT.2020 + Display P3 + BT.709), RGB8, RGBF32, and CvvdpSpatial diffmap parity.
    let pq_preset = DisplayPreset::StandardHdrPq;
    let mut pq_metric = Cvvdp::new(pq_preset);
    let mut pq_spatial = CvvdpSpatial::new(pq_preset);
    for (name, primaries, cp, dw, attach_meta) in [
        (
            "bt2020_pq16",
            Primaries::Bt2020,
            CvvdpPrimaries::Bt2020,
            None,
            true,
        ),
        (
            "p3_pq16",
            Primaries::DisplayP3,
            CvvdpPrimaries::DisplayP3,
            Some(DiffuseWhite::BT2408),
            true,
        ),
        (
            "bt709_pq16",
            Primaries::Bt709,
            CvvdpPrimaries::Bt709,
            None,
            false,
        ),
    ] {
        let fmt = PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::rgb(
                primaries,
                Transfer::Pq,
                SignalRange::Full,
                AlphaMode::None,
                dw,
            ),
        )
        .unwrap();
        let mut rb = PixelBuf::from_bytes(u16_bytes(&r16), w, h, fmt.clone()).unwrap();
        let mut db = PixelBuf::from_bytes(u16_bytes(&d16), w, h, fmt).unwrap();
        if attach_meta {
            rb = rb.with_hdr(hdr_meta.clone());
            db = db.with_hdr(hdr_meta.clone());
        }
        let rf = FrameView::from(rb.as_view());
        let df = FrameView::from(db.as_view());

        let spec = FrameSpec::from_frame(&rf);
        assert!(
            plan_prepare(&pq_metric, &ResourceQuery::new(spec.clone()))
                .unwrap()
                .prepare_peak()
                .host()
                .estimate_bytes()
                .unwrap()
                > 0
        );
        assert!(
            plan_score(&pq_metric, &ResourceQuery::new(spec))
                .unwrap()
                .eval_scratch()
                .host()
                .estimate_bytes()
                .unwrap()
                > 0
        );

        let mut native = cvvdp::Cvvdp::with_geometry(
            w,
            h,
            CvvdpParams {
                display: DisplayModel {
                    primaries: cp,
                    ..pq_preset.model()
                },
                ..CvvdpParams::default()
            },
            pq_preset.geometry(),
        )
        .unwrap();
        let expected = f64::from(native.score_u16(&r16, &d16).unwrap());
        let got_inc = score(&mut pq_metric, &rf, &df, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        let got_sp = pq_spatial
            .evaluate(&rf, &df, EvalOpts::new().with_map(MAP_KEY))
            .unwrap();
        let got_sp_jod = got_sp.primary_score().unwrap().value;
        assert!(got_sp.map(MAP_KEY).is_some());
        assert!(
            (got_inc - expected).abs() < 1e-3,
            "{name} inc: zenpsy={got_inc} vs native={expected}"
        );
        assert!(
            (got_sp_jod - expected).abs() < 1e-5,
            "{name} spatial: zenpsy={got_sp_jod} vs native={expected}"
        );
        let ident = score(&mut pq_metric, &rf, &rf, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert_eq!(ident, 10.0);

        let warm = prepare_reference(&pq_metric, &rf, EvalOpts::new()).unwrap();
        let warm_score = prepare_reference(&pq_metric, &rf, EvalOpts::new())
            .unwrap()
            .score(&df, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert_eq!(warm_score.to_bits(), got_inc.to_bits());
        assert_zero_warm_allocs(name, warm, &df, got_inc);

        // PatchSession parity on HDR PQ16 (probe + try_patch Rollback/Commit + apply_patch).
        let prep = prepare_reference(&pq_metric, &rf, EvalOpts::new()).unwrap();
        let mut oracle = prepare_reference(&pq_metric, &rf, EvalOpts::new()).unwrap();
        let mut session = prep.prepare_patch_session(&df, EvalOpts::new()).unwrap();
        let rect = PixelRect::new(10, 8, 16, 12);
        let patch = rf.crop(rect).unwrap();
        let mut spliced = d16.clone();
        for y in rect.y..rect.y + rect.height {
            for x in rect.x..rect.x + rect.width {
                let idx = (y * w + x) as usize * 3;
                spliced[idx..idx + 3].copy_from_slice(&r16[idx..idx + 3]);
            }
        }
        let mut spliced_buf = PixelBuf::from_bytes(
            u16_bytes(&spliced),
            w,
            h,
            PixelFormat::new(
                SampleLayout::RGB16,
                ColorSpace::rgb(
                    primaries,
                    Transfer::Pq,
                    SignalRange::Full,
                    AlphaMode::None,
                    dw,
                ),
            )
            .unwrap(),
        )
        .unwrap();
        if attach_meta {
            spliced_buf = spliced_buf.with_hdr(hdr_meta.clone());
        }
        let expected_patched = oracle
            .score(&FrameView::from(spliced_buf.as_view()), EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        let probed = session
            .probe_patch(rect, &patch, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert!(
            (probed - expected_patched).abs() < 1e-6,
            "{name} probe: {probed} vs {expected_patched}"
        );
        // Rollback preserves baseline score bit-exactly.
        assert_eq!(
            session
                .try_patch(rect, &patch, EvalOpts::new(), &mut |_| Ok(
                    PatchDecision::Rollback
                ))
                .unwrap(),
            PatchDecision::Rollback
        );
        let mut after_rb = 0.0;
        PatchSession::with_current(&session, &mut |e| {
            after_rb = e.primary_score().unwrap().value;
            Ok(())
        })
        .unwrap();
        assert_eq!(after_rb.to_bits(), got_inc.to_bits());
        // Commit matches spliced full-frame oracle.
        let applied = session
            .apply_patch(rect, &patch, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert!((applied - expected_patched).abs() < 1e-6);
    }

    // PQ RGB8 and RGBF32 match native Cvvdp::score / score_f32.
    let pq_u8_fmt = PixelFormat::new(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let r_pq8 = PixelBuf::from_bytes(r8.clone(), w, h, pq_u8_fmt.clone()).unwrap();
    let d_pq8 = PixelBuf::from_bytes(d8.clone(), w, h, pq_u8_fmt).unwrap();
    let mut native_pq8 = cvvdp::Cvvdp::with_geometry(
        w,
        h,
        CvvdpParams {
            display: pq_preset.model(),
            ..CvvdpParams::default()
        },
        pq_preset.geometry(),
    )
    .unwrap();
    let exp_pq8 = f64::from(native_pq8.score(&r8, &d8).unwrap());
    let got_pq8 = score(
        &mut pq_metric,
        &FrameView::from(r_pq8.as_view()),
        &FrameView::from(d_pq8.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!((got_pq8 - exp_pq8).abs() < 1e-3);

    let rf32_pq = mk_f32_packed(0.85, 0.0);
    let df32_pq = mk_f32_packed(0.85, 0.05);
    let pq_f32_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let r_pqf = PixelBuf::from_bytes(f32_bytes(&rf32_pq), w, h, pq_f32_fmt.clone()).unwrap();
    let d_pqf = PixelBuf::from_bytes(f32_bytes(&df32_pq), w, h, pq_f32_fmt.clone()).unwrap();
    let exp_pqf = f64::from(native_pq8.score_f32(&rf32_pq, &df32_pq).unwrap());
    let got_pqf = score(
        &mut pq_metric,
        &FrameView::from(r_pqf.as_view()),
        &FrameView::from(d_pqf.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!((got_pqf - exp_pqf).abs() < 1e-3);

    // 3. HDR HLG RGB16 (BT.2020 scene-referred) matches native Cvvdp::score_u16.
    let hlg_preset = DisplayPreset::StandardHdrHlg;
    let mut hlg_metric = Cvvdp::new(hlg_preset);
    let hlg_u16_fmt = PixelFormat::new(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let r_hlg = PixelBuf::from_bytes(u16_bytes(&r16), w, h, hlg_u16_fmt.clone())
        .unwrap()
        .with_hdr(hdr_meta.clone());
    let d_hlg = PixelBuf::from_bytes(u16_bytes(&d16), w, h, hlg_u16_fmt)
        .unwrap()
        .with_hdr(hdr_meta.clone());
    let mut native_hlg = cvvdp::Cvvdp::with_geometry(
        w,
        h,
        CvvdpParams {
            display: hlg_preset.model(),
            ..CvvdpParams::default()
        },
        hlg_preset.geometry(),
    )
    .unwrap();
    let exp_hlg = f64::from(native_hlg.score_u16(&r16, &d16).unwrap());
    let rf_hlg = FrameView::from(r_hlg.as_view());
    let df_hlg = FrameView::from(d_hlg.as_view());
    let got_hlg = score(&mut hlg_metric, &rf_hlg, &df_hlg, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
    assert!(
        (got_hlg - exp_hlg).abs() < 1e-3,
        "bt2020_hlg16: zenpsy={got_hlg} vs native={exp_hlg}"
    );
    let warm_hlg = prepare_reference(&hlg_metric, &rf_hlg, EvalOpts::new()).unwrap();
    assert_zero_warm_allocs("bt2020_hlg16", warm_hlg, &df_hlg, got_hlg);

    // 4. Anchored HDR Linear RGBF32 (packed & planar) across BT.709, Display P3,
    // BT.2020 on StandardHdrLinear: matches native Cvvdp::score_f32 (pycvvdp
    // absolute cd/m² contract) both for DiffuseWhite::new(1.0) and DiffuseWhite::BT2408.
    let lin_preset = DisplayPreset::StandardHdrLinear;
    let mut lin_metric = Cvvdp::new(lin_preset);
    let mut lin_spatial = CvvdpSpatial::new(lin_preset);
    let dw_1nit = DiffuseWhite::new(1.0).unwrap();
    let r_lin_nits: Vec<f32> = mk_f32_packed(1.0, 0.0)
        .into_iter()
        .map(|v| 5.0 + v * 900.0)
        .collect();
    let d_lin_nits: Vec<f32> = mk_f32_packed(1.0, 0.06)
        .into_iter()
        .map(|v| 5.0 + v * 900.0)
        .collect();
    let r_lin_203: Vec<f32> = r_lin_nits.iter().map(|&v| v / 203.0).collect();
    let d_lin_203: Vec<f32> = d_lin_nits.iter().map(|&v| v / 203.0).collect();
    let r_planes_nits = unpack_planar(&r_lin_nits);
    let d_planes_nits = unpack_planar(&d_lin_nits);
    let r_planes_203 = unpack_planar(&r_lin_203);
    let d_planes_203 = unpack_planar(&d_lin_203);
    for (name, primaries, cp) in [
        ("lin_bt709", Primaries::Bt709, CvvdpPrimaries::Bt709),
        ("lin_p3", Primaries::DisplayP3, CvvdpPrimaries::DisplayP3),
        ("lin_bt2020", Primaries::Bt2020, CvvdpPrimaries::Bt2020),
    ] {
        // 4a. DiffuseWhite::new(1.0) (pre-scaled cd/m²) matches Cvvdp::score_f32 directly.
        let cs_1 = ColorSpace::rgb(
            primaries,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(dw_1nit),
        );
        let fmt_1 = PixelFormat::new(SampleLayout::RGBF32, cs_1.clone()).unwrap();
        let rb = PixelBuf::from_bytes(f32_bytes(&r_lin_nits), w, h, fmt_1.clone()).unwrap();
        let db = PixelBuf::from_bytes(f32_bytes(&d_lin_nits), w, h, fmt_1).unwrap();
        let mut native = cvvdp::Cvvdp::with_geometry(
            w,
            h,
            CvvdpParams {
                display: DisplayModel {
                    primaries: cp,
                    ..lin_preset.model()
                },
                ..CvvdpParams::default()
            },
            lin_preset.geometry(),
        )
        .unwrap();
        let exp = f64::from(native.score_f32(&r_lin_nits, &d_lin_nits).unwrap());
        let got_packed = score(
            &mut lin_metric,
            &FrameView::from(rb.as_view()),
            &FrameView::from(db.as_view()),
            EvalOpts::new(),
        )
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
        assert!(
            (got_packed - exp).abs() < 1e-3,
            "{name} packed (1 nit): {got_packed} vs native score_f32 {exp}"
        );
        let sp_out = lin_spatial
            .evaluate(
                &FrameView::from(rb.as_view()),
                &FrameView::from(db.as_view()),
                EvalOpts::new().with_map(MAP_KEY),
            )
            .unwrap();
        assert!(
            (sp_out.primary_score().unwrap().value - exp).abs() < 1e-5,
            "{name} spatial (1 nit): {} vs {exp}",
            sp_out.primary_score().unwrap().value
        );

        let r_pv = core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples(
                &r_planes_nits[c],
                w,
                h,
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        });
        let d_pv = core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples(
                &d_planes_nits[c],
                w,
                h,
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        });
        let r_pf = FrameView::from(
            PlanarView::new(w, h, &r_pv)
                .unwrap()
                .with_color(cs_1.clone()),
        );
        let d_pf = FrameView::from(PlanarView::new(w, h, &d_pv).unwrap().with_color(cs_1));
        let got_planar = score(&mut lin_metric, &r_pf, &d_pf, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert_eq!(got_planar.to_bits(), got_packed.to_bits());
        let warm = prepare_reference(&lin_metric, &r_pf, EvalOpts::new()).unwrap();
        assert_zero_warm_allocs(name, warm, &d_pf, got_planar);

        // 4b. DiffuseWhite::BT2408 (1.0 = 203 cd/m²) with HDR metadata scales
        // identically into physical cd/m² for both packed and planar frames.
        let cs_203 = ColorSpace::rgb(
            primaries,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(DiffuseWhite::BT2408),
        );
        let fmt_203 = PixelFormat::new(SampleLayout::RGBF32, cs_203.clone()).unwrap();
        let rb_203 = PixelBuf::from_bytes(f32_bytes(&r_lin_203), w, h, fmt_203.clone())
            .unwrap()
            .with_hdr(hdr_meta.clone());
        let db_203 = PixelBuf::from_bytes(f32_bytes(&d_lin_203), w, h, fmt_203)
            .unwrap()
            .with_hdr(hdr_meta.clone());
        let got_203 = score(
            &mut lin_metric,
            &FrameView::from(rb_203.as_view()),
            &FrameView::from(db_203.as_view()),
            EvalOpts::new(),
        )
        .unwrap()
        .primary_score()
        .unwrap()
        .value;
        assert!(
            (got_203 - exp).abs() < 1e-3,
            "{name} BT2408 packed: {got_203} vs {exp}"
        );
        let r_pv_203 = core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples(
                &r_planes_203[c],
                w,
                h,
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        });
        let d_pv_203 = core::array::from_fn::<_, 3, _>(|c| {
            PlaneView::from_samples(
                &d_planes_203[c],
                w,
                h,
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        });
        let r_pf_203 = FrameView::from(
            PlanarView::new(w, h, &r_pv_203)
                .unwrap()
                .with_color(cs_203.clone()),
        );
        let d_pf_203 =
            FrameView::from(PlanarView::new(w, h, &d_pv_203).unwrap().with_color(cs_203));
        let got_203_planar = score(&mut lin_metric, &r_pf_203, &d_pf_203, EvalOpts::new())
            .unwrap()
            .primary_score()
            .unwrap()
            .value;
        assert_eq!(got_203_planar.to_bits(), got_203.to_bits());
    }

    // 5. Fail-closed checks: mismatched transfer/primaries, HLG display mode,
    // alpha, narrow range, orientation, HDR/diffuse_white misuse, non-finite f32.
    let assert_unsupported = |m: &mut Cvvdp, f: &FrameView<'_>, label: &str| {
        assert_eq!(
            score(m, f, f, EvalOpts::new())
                .err()
                .unwrap_or_else(|| panic!("{label} must fail"))
                .error()
                .kind(),
            ErrorKind::UnsupportedInput,
            "{label}"
        );
        assert_eq!(
            plan_score(m, &ResourceQuery::new(FrameSpec::from_frame(f)))
                .err()
                .unwrap_or_else(|| panic!("{label} plan must fail"))
                .error()
                .kind(),
            ErrorKind::UnsupportedInput,
            "{label} plan"
        );
    };
    let mk_packed = |layout: SampleLayout, cs: ColorSpace| {
        PixelBuf::new(w, h, PixelFormat::new(layout, cs).unwrap()).unwrap()
    };
    // Transfer mismatches vs configured preset.
    let pq_bt2020_16 = mk_packed(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let srgb_bt709_8 = mk_packed(SampleLayout::RGB8, ColorSpace::SRGB);
    let hlg_bt2020_16 = mk_packed(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let lin_bt709 = mk_packed(SampleLayout::RGBF32, ColorSpace::LINEAR_SRGB);
    assert_unsupported(
        &mut sdr_metric,
        &FrameView::from(pq_bt2020_16.as_view()),
        "pq on sdr",
    );
    assert_unsupported(
        &mut sdr_metric,
        &FrameView::from(hlg_bt2020_16.as_view()),
        "hlg on sdr",
    );
    assert_unsupported(
        &mut pq_metric,
        &FrameView::from(srgb_bt709_8.as_view()),
        "srgb on pq",
    );
    assert_unsupported(
        &mut pq_metric,
        &FrameView::from(hlg_bt2020_16.as_view()),
        "hlg on pq",
    );
    assert_unsupported(
        &mut pq_metric,
        &FrameView::from(lin_bt709.as_view()),
        "linear on pq",
    );
    assert_unsupported(
        &mut hlg_metric,
        &FrameView::from(pq_bt2020_16.as_view()),
        "pq on hlg",
    );
    assert_unsupported(
        &mut hlg_metric,
        &FrameView::from(lin_bt709.as_view()),
        "linear on hlg",
    );
    assert_unsupported(
        &mut lin_metric,
        &FrameView::from(srgb_bt709_8.as_view()),
        "srgb on linear",
    );

    // Primaries / anchoring mismatches vs preset.
    let unknown_prim_srgb = mk_packed(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::Unknown,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let hlg_p3_16 = mk_packed(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let unanchored_lin = mk_packed(SampleLayout::RGBF32, ColorSpace::LINEAR_SRGB);
    let unanchored_lin_planes = core::array::from_fn::<_, 3, _>(|c| {
        PlaneView::from_samples(
            &r_planes_203[c],
            w,
            h,
            PlaneFormat::new(
                [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                SampleType::F32,
            ),
        )
        .unwrap()
    });
    let unanchored_lin_planar = FrameView::from(
        PlanarView::new(w, h, &unanchored_lin_planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    );
    assert_unsupported(
        &mut sdr_metric,
        &FrameView::from(unknown_prim_srgb.as_view()),
        "unknown primaries on sdr",
    );
    assert_unsupported(
        &mut hlg_metric,
        &FrameView::from(hlg_p3_16.as_view()),
        "p3 hlg on hlg",
    );
    // StandardHdrLinear requires an explicit DiffuseWhite anchor; never silently
    // relabel unanchored [0, 1] linear as 1500 cd/m².
    assert_unsupported(
        &mut lin_metric,
        &FrameView::from(unanchored_lin.as_view()),
        "unanchored linear packed on StandardHdrLinear",
    );
    assert_unsupported(
        &mut lin_metric,
        &unanchored_lin_planar,
        "unanchored linear planar on StandardHdrLinear",
    );

    // Alpha, narrow range, orientation, HLG display mode, HDR on SDR, diffuse_white on linear/HLG.
    let alpha_pq = mk_packed(
        SampleLayout::RGBA16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::Straight,
            None,
        ),
    );
    let narrow_pq = mk_packed(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ),
    );
    let hlg_disp = mk_packed(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Display(HlgRendering::REFERENCE_1000_NIT)),
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let sdr_with_hdr = srgb_bt709_8.clone().with_hdr(hdr_meta.clone());
    let sdr_with_ori = srgb_bt709_8.clone().with_orientation(Orientation::Rotate90);
    let lin_with_dw = mk_packed(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(DiffuseWhite::BT2408),
        ),
    );
    let hlg_with_dw = mk_packed(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            Some(DiffuseWhite::BT2408),
        ),
    );
    assert_unsupported(
        &mut pq_metric,
        &FrameView::from(alpha_pq.as_view()),
        "alpha pq",
    );
    assert_unsupported(
        &mut pq_metric,
        &FrameView::from(narrow_pq.as_view()),
        "narrow pq",
    );
    assert_unsupported(
        &mut hlg_metric,
        &FrameView::from(hlg_disp.as_view()),
        "hlg display mode",
    );
    assert_unsupported(
        &mut sdr_metric,
        &FrameView::from(sdr_with_hdr.as_view()),
        "hdr metadata on sdr",
    );
    assert_unsupported(
        &mut sdr_metric,
        &FrameView::from(sdr_with_ori.as_view()),
        "pending orientation",
    );
    assert_unsupported(
        &mut sdr_metric,
        &FrameView::from(lin_with_dw.as_view()),
        "diffuse_white on sdr linear",
    );
    assert_unsupported(
        &mut hlg_metric,
        &FrameView::from(hlg_with_dw.as_view()),
        "diffuse_white on hlg",
    );

    // Non-finite f32 samples fail InvalidInput across PQ/HLG/sRGB/HdrLinear/SdrLinear.
    let hdr_lin_203_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(DiffuseWhite::BT2408),
        ),
    )
    .unwrap();
    for bad_val in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad = rf32_pq.clone();
        bad[5] = bad_val;
        let bad_pq = PixelBuf::from_bytes(f32_bytes(&bad), w, h, pq_f32_fmt.clone()).unwrap();
        assert_eq!(
            score(
                &mut pq_metric,
                &FrameView::from(r_pqf.as_view()),
                &FrameView::from(bad_pq.as_view()),
                EvalOpts::new(),
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::InvalidInput
        );

        let bad_lin = PixelBuf::from_bytes(f32_bytes(&bad), w, h, hdr_lin_203_fmt.clone()).unwrap();
        let ok_lin =
            PixelBuf::from_bytes(f32_bytes(&r_lin_203), w, h, hdr_lin_203_fmt.clone()).unwrap();
        assert_eq!(
            score(
                &mut lin_metric,
                &FrameView::from(ok_lin.as_view()),
                &FrameView::from(bad_lin.as_view()),
                EvalOpts::new(),
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::InvalidInput
        );

        let hlg_f32_fmt = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Hlg(HlgMode::Scene),
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let bad_hlg = PixelBuf::from_bytes(f32_bytes(&bad), w, h, hlg_f32_fmt.clone()).unwrap();
        let ok_hlg = PixelBuf::from_bytes(f32_bytes(&rf32_pq), w, h, hlg_f32_fmt).unwrap();
        assert_eq!(
            score(
                &mut hlg_metric,
                &FrameView::from(ok_hlg.as_view()),
                &FrameView::from(bad_hlg.as_view()),
                EvalOpts::new(),
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::InvalidInput
        );

        let srgb_f32_fmt = PixelFormat::new(
            SampleLayout::RGBF32,
            ColorSpace::rgb(
                Primaries::Bt709,
                Transfer::Srgb,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap();
        let bad_srgb = PixelBuf::from_bytes(f32_bytes(&bad), w, h, srgb_f32_fmt.clone()).unwrap();
        let ok_srgb = PixelBuf::from_bytes(f32_bytes(&rf32_pq), w, h, srgb_f32_fmt).unwrap();
        assert_eq!(
            score(
                &mut sdr_metric,
                &FrameView::from(ok_srgb.as_view()),
                &FrameView::from(bad_srgb.as_view()),
                EvalOpts::new(),
            )
            .err()
            .unwrap()
            .error()
            .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Precedence consistency: sub-8x8 unsupported formats return UnsupportedInput
    // in both plan_score and score (never TooSmall on execute vs UnsupportedInput on plan).
    let tiny_pq = PixelBuf::new(
        4,
        4,
        PixelFormat::new(
            SampleLayout::RGB16,
            ColorSpace::rgb(
                Primaries::Bt2020,
                Transfer::Pq,
                SignalRange::Full,
                AlphaMode::None,
                None,
            ),
        )
        .unwrap(),
    )
    .unwrap();
    let tiny_pq_fv = FrameView::from(tiny_pq.as_view());
    assert_eq!(
        plan_score(
            &sdr_metric,
            &ResourceQuery::new(FrameSpec::from_frame(&tiny_pq_fv))
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::UnsupportedInput
    );
    assert_eq!(
        score(&mut sdr_metric, &tiny_pq_fv, &tiny_pq_fv, EvalOpts::new())
            .err()
            .unwrap()
            .error()
            .kind(),
        ErrorKind::UnsupportedInput
    );

    // Finite linear overflow (SDR `scale * v + bias` and HDR `v * scale_nits`) fails InvalidInput.
    let mut overflow_lin = rf32_pq.clone();
    overflow_lin[2] = 3.0e38;
    let ov_sdr_lin = PixelBuf::from_bytes(
        f32_bytes(&overflow_lin),
        w,
        h,
        PixelFormat::new(SampleLayout::RGBF32, ColorSpace::LINEAR_SRGB).unwrap(),
    )
    .unwrap();
    let ok_sdr_lin = PixelBuf::from_bytes(
        f32_bytes(&rf32_pq),
        w,
        h,
        PixelFormat::new(SampleLayout::RGBF32, ColorSpace::LINEAR_SRGB).unwrap(),
    )
    .unwrap();
    assert_eq!(
        score(
            &mut sdr_metric,
            &FrameView::from(ok_sdr_lin.as_view()),
            &FrameView::from(ov_sdr_lin.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::InvalidInput
    );
    let ov_hdr_lin =
        PixelBuf::from_bytes(f32_bytes(&overflow_lin), w, h, hdr_lin_203_fmt.clone()).unwrap();
    let ok_hdr_lin = PixelBuf::from_bytes(f32_bytes(&r_lin_203), w, h, hdr_lin_203_fmt).unwrap();
    assert_eq!(
        score(
            &mut lin_metric,
            &FrameView::from(ok_hdr_lin.as_view()),
            &FrameView::from(ov_hdr_lin.as_view()),
            EvalOpts::new(),
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::InvalidInput
    );

    // Out-of-range finite PQ/HLG f32 clamps cleanly without NaN.
    let mut oor = rf32_pq.clone();
    oor[0] = -0.25;
    oor[1] = 1.5;
    let oor_hlg_fmt = PixelFormat::new(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    )
    .unwrap();
    let oor_hlg = PixelBuf::from_bytes(f32_bytes(&oor), w, h, oor_hlg_fmt.clone()).unwrap();
    let ok_hlg = PixelBuf::from_bytes(f32_bytes(&rf32_pq), w, h, oor_hlg_fmt).unwrap();
    let oor_jod = score(
        &mut hlg_metric,
        &FrameView::from(ok_hlg.as_view()),
        &FrameView::from(oor_hlg.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(
        oor_jod.is_finite(),
        "out-of-range HLG f32 gave non-finite {oor_jod}"
    );
}

#[test]
fn cvvdp_staged_zero_alloc_spatial_distortion_max_threads_and_evaluate_shared() {
    use core::num::NonZeroUsize;
    use zenpsy_api::{
        FrameSpec, OutputDelivery, PreparePatchSession, PrepareReference, ResourceQuery,
    };

    let (w, h) = (128u32, 96u32);
    let n = (w * h) as usize;
    let mk = |seed: usize| -> [Vec<f32>; 3] {
        core::array::from_fn(|c| {
            (0..n)
                .map(|i| 0.1 + (((i * 37 + c * 73 + seed * 19) % 251) as f32) / 300.0)
                .collect()
        })
    };
    let r_buf = mk(1);
    let b_buf = mk(2);
    let p1_buf = mk(3);
    let p2_buf = mk(4);
    let rv = mk_frame(&r_buf, w, h);
    let bv = mk_frame(&b_buf, w, h);
    let p1v = mk_frame(&p1_buf, w, h);
    let p2v = mk_frame(&p2_buf, w, h);

    // 1. StagedPatchSession steady-state zero-alloc, plan_patch bound, OOB check, unwind rollback.
    let metric = Cvvdp::new(DisplayPreset::Standard4k);
    let raw_prep = metric.warm_reference(&rv, EvalOpts::new()).unwrap();
    let mut sess = raw_prep.warm_patch_session(&bv, EvalOpts::new()).unwrap();
    let rect = PixelRect::new(17, 13, 31, 29);
    let patch1 = p1v.crop(rect).unwrap();
    let patch2 = p2v.crop(rect).unwrap();

    // First stage + commit stays within plan_patch upper bound.
    let q = ResourceQuery::new(FrameSpec::from_frame(&rv))
        .with_candidate(FrameSpec::from_frame(&patch1))
        .with_delivery(OutputDelivery::Lending);
    let plan = sess.plan_patch(rect, &q).unwrap();
    let bound = plan.eval_scratch().host().upper_bound_bytes().unwrap();
    let first_stage = allocation_counter::measure(|| {
        sess.stage_patch(rect, &patch1, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::KeepAsBest)
        })
        .unwrap();
        sess.commit_staged().unwrap();
    });
    assert!(
        first_stage.bytes_max as u64 <= bound,
        "first stage_patch peak {} > plan_patch bound {bound}",
        first_stage.bytes_max
    );

    // Steady-state stage_patch + commit_staged + try_patch allocate 0 bytes.
    let steady = allocation_counter::measure(|| {
        sess.stage_patch(rect, &patch2, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::KeepAsBest)
        })
        .unwrap();
        sess.stage_patch(rect, &patch1, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::Discard)
        })
        .unwrap();
        sess.commit_staged().unwrap();
        sess.try_patch(rect, &patch1, EvalOpts::new(), &mut |_| {
            Ok(PatchDecision::Rollback)
        })
        .unwrap();
    });
    assert_eq!(
        steady.count_total, 0,
        "steady-state CvvdpPatchSession allocated {} times",
        steady.count_total
    );

    // Out-of-bounds patch rect fails DimensionMismatch without disturbing staged state.
    let mut base_jod = 0.0;
    sess.with_current(&mut |e| {
        base_jod = e.primary_score().unwrap().value;
        Ok(())
    })
    .unwrap();
    sess.stage_patch(rect, &patch1, EvalOpts::new(), &mut |_| {
        Ok(StageDecision::KeepAsBest)
    })
    .unwrap();
    let oob = PixelRect::new(w, 0, 16, 16);
    assert_eq!(
        sess.stage_patch(
            oob,
            &rv.crop(PixelRect::new(0, 0, 16, 16)).unwrap(),
            EvalOpts::new(),
            &mut |_| { Ok(StageDecision::KeepAsBest) }
        )
        .err()
        .unwrap()
        .error()
        .kind(),
        ErrorKind::DimensionMismatch
    );
    assert!(sess.has_staged());

    // Unwind safety: panic inside decide rolls back cleanly.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = sess.try_patch(rect, &patch2, EvalOpts::new(), &mut |_| {
            panic!("simulated decide unwind");
        });
    }));
    assert!(panicked.is_err());
    assert!(sess.has_staged());
    sess.with_current(&mut |e| {
        assert_eq!(
            e.primary_score().unwrap().value.to_bits(),
            base_jod.to_bits()
        );
        Ok(())
    })
    .unwrap();

    // 2. PreparedCvvdp::evaluate_shared concurrent parity across threads.
    let mut prep_inc = prepare_reference(&metric, &rv, EvalOpts::new()).unwrap();
    let exp_b = prep_inc.score(&bv, EvalOpts::new()).unwrap();
    let exp_p1 = prep_inc.score(&p1v, EvalOpts::new()).unwrap();
    let exp_b_pair = (
        exp_b.score(SCORE_KEY).unwrap().value.to_bits(),
        exp_b.score(DISTORTION_KEY).unwrap().value.to_bits(),
    );
    let exp_p1_pair = (
        exp_p1.score(SCORE_KEY).unwrap().value.to_bits(),
        exp_p1.score(DISTORTION_KEY).unwrap().value.to_bits(),
    );
    std::thread::scope(|scope| {
        let p_ref = &prep_inc;
        let bv_ref = &bv;
        let p1v_ref = &p1v;
        let h1 = scope.spawn(move || {
            let out = p_ref.score_shared(bv_ref, EvalOpts::new()).unwrap();
            (
                out.score(SCORE_KEY).unwrap().value.to_bits(),
                out.score(DISTORTION_KEY).unwrap().value.to_bits(),
            )
        });
        let h2 = scope.spawn(move || {
            let out = p_ref.score_shared(p1v_ref, EvalOpts::new()).unwrap();
            (
                out.score(SCORE_KEY).unwrap().value.to_bits(),
                out.score(DISTORTION_KEY).unwrap().value.to_bits(),
            )
        });
        assert_eq!(h1.join().unwrap(), exp_b_pair);
        assert_eq!(h2.join().unwrap(), exp_p1_pair);
    });

    // 3. CvvdpSpatial: emits cvvdp.distortion, honors max_threads(Some(1)) bit-identically,
    // and evaluate_shared matches exclusive evaluate bit-identically (with and without map).
    let spatial = CvvdpSpatial::new(DisplayPreset::Standard4k);
    let q1 = ResourceQuery::new(FrameSpec::from_frame(&rv)).with_max_threads(NonZeroUsize::MIN);
    let p1_plan = spatial.plan_resources(&q1).unwrap();
    assert_eq!(p1_plan.max_scaling_threads(), 1);
    assert_eq!(p1_plan.context_init(), zenpsy_api::MemoryFootprint::ZERO);

    let mut prep_sp = spatial.warm_reference(&rv, EvalOpts::new()).unwrap();
    let def_sp = prep_sp
        .evaluate(&bv, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    let ser_sp = prep_sp
        .evaluate(
            &bv,
            EvalOpts::new()
                .with_map(MAP_KEY)
                .with_max_threads(NonZeroUsize::MIN),
        )
        .unwrap();
    let sh_sp = prep_sp
        .evaluate_shared(
            &bv,
            EvalOpts::new()
                .with_map(MAP_KEY)
                .with_max_threads(NonZeroUsize::MIN),
        )
        .unwrap();

    for (label, got) in [("serial", &ser_sp), ("shared", &sh_sp)] {
        assert_eq!(
            got.score(SCORE_KEY).unwrap().value.to_bits(),
            def_sp.score(SCORE_KEY).unwrap().value.to_bits(),
            "{label} JOD mismatch"
        );
        assert_eq!(
            got.score(DISTORTION_KEY).unwrap().value.to_bits(),
            def_sp.score(DISTORTION_KEY).unwrap().value.to_bits(),
            "{label} distortion mismatch"
        );
        let dm_d = def_sp.map(MAP_KEY).unwrap();
        let dm_g = got.map(MAP_KEY).unwrap();
        for y in 0..h {
            assert_eq!(dm_g.f32_row(y).unwrap(), dm_d.f32_row(y).unwrap());
        }
    }
    let sp_dist = def_sp.score(DISTORTION_KEY).unwrap().value;
    let inc_dist = exp_b.score(DISTORTION_KEY).unwrap().value;
    assert!(
        (sp_dist - inc_dist).abs() < 1e-3,
        "CvvdpSpatial distortion {sp_dist} vs Cvvdp distortion {inc_dist}"
    );

    // 4. PreparedCvvdpSpatial is Send + Sync and evaluate_shared works concurrently
    // across threads even after release_scratch().
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<cvvdp::zenpsy::PreparedCvvdp>();
    assert_send_sync::<cvvdp::zenpsy::PreparedCvvdpSpatial>();

    let def_sp_p1 = prep_sp
        .evaluate(&p1v, EvalOpts::new().with_map(MAP_KEY))
        .unwrap();
    prep_sp.release_scratch();
    std::thread::scope(|scope| {
        let sp_ref = &prep_sp;
        let bv_ref = &bv;
        let p1v_ref = &p1v;
        let h1 = scope.spawn(move || {
            sp_ref
                .evaluate_shared(bv_ref, EvalOpts::new().with_map(MAP_KEY))
                .unwrap()
        });
        let h2 = scope.spawn(move || {
            sp_ref
                .evaluate_shared(
                    p1v_ref,
                    EvalOpts::new()
                        .with_map(MAP_KEY)
                        .with_max_threads(NonZeroUsize::MIN),
                )
                .unwrap()
        });
        let g1 = h1.join().unwrap();
        let g2 = h2.join().unwrap();
        assert_eq!(
            g1.score(SCORE_KEY).unwrap().value.to_bits(),
            def_sp.score(SCORE_KEY).unwrap().value.to_bits()
        );
        assert_eq!(
            g1.score(DISTORTION_KEY).unwrap().value.to_bits(),
            def_sp.score(DISTORTION_KEY).unwrap().value.to_bits()
        );
        assert_eq!(
            g2.score(SCORE_KEY).unwrap().value.to_bits(),
            def_sp_p1.score(SCORE_KEY).unwrap().value.to_bits()
        );
        assert_eq!(
            g2.score(DISTORTION_KEY).unwrap().value.to_bits(),
            def_sp_p1.score(DISTORTION_KEY).unwrap().value.to_bits()
        );
    });

    // 5. stage_patch unwind safety preserves both committed and prior staged state.
    let mut sess_stage_unwind = raw_prep.warm_patch_session(&bv, EvalOpts::new()).unwrap();
    let expected_after_p1 = sess_stage_unwind
        .probe_patch(rect, &patch1, EvalOpts::new())
        .unwrap();
    sess_stage_unwind
        .stage_patch(rect, &patch1, EvalOpts::new(), &mut |_| {
            Ok(StageDecision::KeepAsBest)
        })
        .unwrap();
    let panicked_stage = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = sess_stage_unwind.stage_patch(rect, &patch2, EvalOpts::new(), &mut |_| {
            panic!("simulated stage_patch decide unwind");
        });
    }));
    assert!(panicked_stage.is_err());
    assert!(sess_stage_unwind.has_staged());
    sess_stage_unwind.commit_staged().unwrap();
    sess_stage_unwind
        .with_current(&mut |e| {
            assert_eq!(
                e.score(SCORE_KEY).unwrap().value.to_bits(),
                expected_after_p1.score(SCORE_KEY).unwrap().value.to_bits()
            );
            assert_eq!(
                e.score(DISTORTION_KEY).unwrap().value.to_bits(),
                expected_after_p1
                    .score(DISTORTION_KEY)
                    .unwrap()
                    .value
                    .to_bits()
            );
            Ok(())
        })
        .unwrap();

    // 6. CvvdpSpatial::evaluate_shared peak heap stays within plan_eval upper bound
    // across sizes, thread caps, and map settings, and concurrency > 1 raises estimate.
    for (tw, th) in [(64u32, 64u32), (128u32, 96u32)] {
        let mk_sz = |seed: u32| -> [Vec<f32>; 3] {
            core::array::from_fn(|c| {
                (0..(tw * th) as usize)
                    .map(|i| {
                        let v = ((i as u32)
                            .wrapping_mul(2_654_435_761)
                            .wrapping_add(seed * 97 + c as u32 * 31)
                            >> 24) as f32
                            / 255.0;
                        0.05 + 0.9 * v
                    })
                    .collect()
            })
        };
        let ra = mk_sz(11);
        let rb = mk_sz(12);
        let rav = mk_frame(&ra, tw, th);
        let rbv = mk_frame(&rb, tw, th);
        let prep_check = spatial.warm_reference(&rav, EvalOpts::new()).unwrap();
        let spec_sz = FrameSpec::from_frame(&rbv);

        // Concurrency > 1 raises the WarmEvaluate estimate above concurrency == 1.
        let q_c1 = ResourceQuery::new(spec_sz.clone()).with_max_threads(NonZeroUsize::MIN);
        let q_c4 = ResourceQuery::new(spec_sz.clone())
            .with_max_threads(NonZeroUsize::MIN)
            .with_concurrency(NonZeroUsize::new(4).unwrap());
        let plan_c1 = prep_check.plan_eval(&q_c1).unwrap();
        let plan_c4 = prep_check.plan_eval(&q_c4).unwrap();
        assert!(
            plan_c4.eval_scratch().host().estimate_bytes().unwrap()
                > plan_c1.eval_scratch().host().estimate_bytes().unwrap(),
            "concurrency=4 estimate must include shared candidate buffers"
        );
        assert_eq!(
            plan_c4.eval_scratch().host().upper_bound_bytes(),
            plan_c1.eval_scratch().host().upper_bound_bytes(),
        );

        for want_map in [false, true] {
            for cap in [None, Some(1usize), Some(2usize)] {
                let mut q = ResourceQuery::new(spec_sz.clone());
                let mut opts = EvalOpts::new();
                if want_map {
                    q = q.with_map(MAP_KEY);
                    opts = opts.with_map(MAP_KEY);
                }
                if let Some(n) = cap {
                    let nz = NonZeroUsize::new(n).unwrap();
                    q = q.with_max_threads(nz);
                    opts = opts.with_max_threads(nz);
                }
                let plan = prep_check.plan_eval(&q).unwrap();
                if cap.is_some() {
                    assert_eq!(plan.max_scaling_threads(), 1);
                }
                let budget = plan.eval_scratch().host().upper_bound_bytes().unwrap()
                    + plan.output().host().upper_bound_bytes().unwrap();
                let info = allocation_counter::measure(|| {
                    let out = prep_check.evaluate_shared(&rbv, opts).unwrap();
                    core::hint::black_box(out);
                });
                assert!(
                    (info.bytes_max as u64) <= budget,
                    "CvvdpSpatial::evaluate_shared {tw}x{th} map={want_map} cap={cap:?} peak {} > plan budget {budget}",
                    info.bytes_max
                );
            }
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn cvvdp_spatial_max_threads_two_never_spawns_extra_workers() {
    use core::num::NonZeroUsize;
    const CHILD_ENV: &str = "CVVDP_SPATIAL_MAX_THREADS_2_CHILD";
    if std::env::var_os(CHILD_ENV).is_some() {
        let read_threads = || -> usize {
            std::fs::read_to_string("/proc/self/status")
                .unwrap()
                .lines()
                .find_map(|l| l.strip_prefix("Threads:"))
                .unwrap()
                .trim()
                .parse()
                .unwrap()
        };
        let (w, h) = (256u32, 256u32);
        let mk = |bias: f32| -> [Vec<f32>; 3] {
            core::array::from_fn(|c| vec![bias + c as f32 * 0.05; (w * h) as usize])
        };
        let ra = mk(0.2);
        let rb = mk(0.3);
        let rav = mk_frame(&ra, w, h);
        let rbv = mk_frame(&rb, w, h);
        let before = read_threads();
        let mut spatial = CvvdpSpatial::new(DisplayPreset::Standard4k);
        let opts = EvalOpts::new().with_max_threads(NonZeroUsize::new(2).unwrap());
        let out = spatial.evaluate(&rav, &rbv, opts).unwrap();
        assert!(out.score(SCORE_KEY).unwrap().value.is_finite());
        let after = read_threads();
        assert_eq!(
            after,
            before,
            "CvvdpSpatial with max_threads(2) spawned {} extra thread(s) (before={before}, after={after})",
            after.saturating_sub(before)
        );
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "cvvdp_spatial_max_threads_two_never_spawns_extra_workers",
            "--test-threads=1",
        ])
        .env_remove("RAYON_NUM_THREADS")
        .env(CHILD_ENV, "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child process failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}
