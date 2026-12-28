use super::*;
use api::zenpixels::*;
use how_far::{AsStopReason, Pulse, Report, Stop, StopReason};
use std::sync::atomic::{AtomicUsize, Ordering};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_erased_resource_plan, check_map_semantics,
    check_max_threads_one, check_metric, check_prepare_region, check_prepared,
    check_prepared_resource_plan, check_region_resource_plan, check_regions, check_resource_plan,
    pulse,
};
fn packed(data: &[u8], w: usize, h: usize) -> FrameView<'_> {
    FrameView::Packed(PixelView::new(data, w as u32, h as u32, w * 3, &formats::RGB8_SRGB).unwrap())
}
fn planar(p: &[Vec<f32>; 3], w: usize, h: usize, strides: [usize; 3]) -> FrameView<'_> {
    let planes = [0, 1, 2].map(|c| {
        PlaneView::from_samples_strided(
            &p[c],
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
    FrameView::Planar(
        PlanarView::new(w as u32, h as u32, &planes)
            .unwrap()
            .with_color(ColorSpace::LINEAR_SRGB),
    )
}
fn values(a: &impl Evaluation) -> Vec<(String, f64)> {
    a.scores().map(|s| (s.spec.key().into(), s.value)).collect()
}
fn kind<T>(r: MetricResult<T>) -> ErrorKind {
    match r {
        Err(e) => {
            assert_eq!(e.error().metric(), Some(FAMILY));
            e.error().kind()
        }
        Ok(_) => panic!("expected error"),
    }
}
#[test]
fn packed_and_independently_strided_planar_match_native_and_owned_cache() {
    let (w, h) = (33, 153);
    let (a, pa) = crate::rdo::tests::fixture(w, h, 0);
    let (b, pb) = crate::rdo::tests::fixture(w, h, 1);
    let pads = |p: &[Vec<f32>; 3]| {
        std::array::from_fn(|c| {
            let mut data = vec![f32::NAN; (w + c + 2) * h];
            for y in 0..h {
                data[y * (w + c + 2)..y * (w + c + 2) + w]
                    .copy_from_slice(&p[c][y * w..(y + 1) * w]);
            }
            data
        })
    };
    let aa = pads(&pa);
    let bb = pads(&pb);
    let mut metric = MargarineMetric::default();
    let opts = EvalOpts::new().with_map("diffmap");
    let cold = api::score(&mut metric, &packed(&a, w, h), &packed(&b, w, h), opts).unwrap();
    let plan = api::score(
        &mut metric,
        &planar(&aa, w, h, [w + 2, w + 3, w + 4]),
        &planar(&bb, w, h, [w + 2, w + 3, w + 4]),
        opts,
    )
    .unwrap();
    assert_eq!(values(&cold), values(&plan));
    assert_eq!(
        values(&cold)
            .iter()
            .map(|s| s.0.as_str())
            .collect::<Vec<_>>(),
        ["max", "p1", "p2", "p3", "p6"]
    );
    for y in 0..h {
        assert_eq!(
            cold.maps().next().unwrap().f32_row(y as u32),
            plan.maps().next().unwrap().f32_row(y as u32)
        );
    }
    let mut prepared = {
        let factory = MargarineMetric::default();
        let source = a.clone();
        api::prepare_reference(&factory, &packed(&source, w, h), EvalOpts::new()).unwrap()
    };
    assert!(prepared.is_deterministic());
    let score = prepared.score(&packed(&b, w, h), EvalOpts::new()).unwrap();
    assert_eq!(values(&score), values(&cold));
    assert_eq!(score.maps().count(), 0);
    prepared.release_scratch();
    assert_eq!(
        values(&prepared.score(&packed(&b, w, h), opts).unwrap()),
        values(&cold)
    );
    let estimate = metric.reference_memory(w as u32, h as u32).unwrap();
    let owned = metric
        .warm_reference(&packed(&a, w, h), EvalOpts::new())
        .unwrap();
    assert!(estimate.persistent_bytes >= owned.reference.memory_bytes() as u64);
    assert!(estimate.eval_scratch_bytes.is_none());
}
#[test]
fn adapter_regions_borrow_parent_and_match_native_region_scores() {
    let (w, h) = (65, 77);
    let (a, _) = crate::rdo::tests::fixture(w, h, 0);
    let factory = MargarineMetric::default();
    let parent = factory
        .warm_reference(&packed(&a, w, h), EvalOpts::new())
        .unwrap();
    let r = Rect {
        x: 2,
        y: 4,
        width: 17,
        height: 19,
    };
    let (b, _) = crate::rdo::tests::fixture(r.width, r.height, 1);
    let mut region = parent
        .warm_region(PixelRect::new(2, 4, 17, 19), EvalOpts::new())
        .unwrap();
    assert!(std::ptr::eq(region.parent, &parent.reference));
    let got = region
        .evaluate(
            &packed(&b, r.width, r.height),
            EvalOpts::new().with_map("diffmap"),
        )
        .unwrap();
    let native = with_input(&packed(&b, r.width, r.height), EvalOpts::new(), |input| {
        parent
            .reference
            .compare_region(
                r,
                input,
                &mut MargarineScratch::default(),
                NativeMaps::Diffmap,
            )
            .map_err(super::native)
    })
    .unwrap();
    assert_eq!(values(&got), values(&assessment(native, false).unwrap()));
    assert_eq!(
        kind(parent.warm_region(PixelRect::new(1, 0, 17, 19), EvalOpts::new())),
        ErrorKind::InvalidInput
    );
    assert_eq!(
        kind(parent.warm_region(PixelRect::new(u32::MAX, 0, 17, 19), EvalOpts::new())),
        ErrorKind::InvalidInput
    );
    let checked = api::prepare_reference(&factory, &packed(&a, w, h), EvalOpts::new()).unwrap();
    let mut child = checked
        .prepare_region(PixelRect::new(2, 4, 17, 19), EvalOpts::new())
        .unwrap();
    assert_eq!(
        values(&child.score(&packed(&b, 17, 19), EvalOpts::new()).unwrap()),
        values(&got)
    );
    assert_eq!(
        parent.region_memory(17, 19).unwrap().persistent_bytes,
        std::mem::size_of::<MargarineRegion<'_>>() as u64
    );
}
// Generic admission, maps, owned preparation and lending contracts live in
// the shared testkit; keep only Margarine-specific error detail here.
#[test]
fn native_nonfinite_error_keeps_family_detail_and_trace() {
    let (_, mut p) = crate::rdo::tests::fixture(8, 8, 0);
    p[1][7] = f32::NAN;
    let err = MargarineMetric::default()
        .warm_reference(&planar(&p, 8, 8, [8; 3]), EvalOpts::new())
        .err()
        .unwrap();
    assert_eq!(err.error().kind(), ErrorKind::InvalidInput);
    assert_eq!(err.error().metric(), Some(FAMILY));
    assert!(err.error().detail().is_some());
    assert!(err.frames().next().is_some());
}
fn profile() -> MetricProfile {
    MetricProfile::new()
        .with_min_size((8, 8))
        .with_inputs(true, true, true)
        .with_primary_map(Some("diffmap"))
        .with_scalar_keys(&["max", "p1", "p2", "p3", "p6"])
        .with_max_threads(Some(true))
        .with_deterministic(true)
        .with_sample_size((128, 96))
        .with_regions(vec![
            PixelRect::new(0, 0, 128, 96),
            PixelRect::new(2, 4, 17, 19),
            PixelRect::new(120, 88, 8, 8),
        ])
        .with_invalid_regions(vec![
            PixelRect::new(1, 0, 17, 19),
            PixelRect::new(0, 1, 17, 19),
        ])
}
#[test]
fn shared_metric_preparation_and_region_contracts() {
    let mut metric = MargarineMetric::default();
    assert_eq!(
        metric.preferred_input_format(),
        InputFormatPreference::LinearRgbF32Planar
    );
    let p = profile();
    assert_conformance(check_metric(&mut metric, &p));
    assert_conformance(check_max_threads_one(&mut metric, &p));
    assert_conformance(check_map_semantics(&mut metric, &p));
    assert_conformance(check_prepared(&mut metric, &p));
    assert_conformance(check_regions(&metric, &p));
    assert_conformance(check_prepare_region(&metric, &p));
    assert_conformance(check_resource_plan(&metric, &p));
    assert_conformance(check_prepared_resource_plan(&metric, &p));
    assert_conformance(check_region_resource_plan(&metric, &p));
    assert_conformance(check_erased_resource_plan(
        &zenpsy_api::Erased::new(metric),
        &p,
    ));
}
#[test]
fn shared_pulse_contracts_require_real_progress_at_every_checkpoint() {
    // Tall enough to exercise multiple row checkpoints, with a half scale and
    // a non-multiple-of-32 tail. Every discovered checkpoint is swept, unsampled.
    let p = profile()
        .with_sample_size((33, 73))
        .with_regions(vec![PixelRect::new(2, 4, 17, 19)]);
    let limits = pulse::Limits::new(512, 4096).with_require_progress(true);
    assert_conformance(pulse::check_metric_pulse(
        MargarineMetric::default,
        &p,
        limits,
    ));
    assert_conformance(pulse::check_prepare_and_score_pulse(
        MargarineMetric::default,
        &p,
        limits,
    ));
    assert_conformance(pulse::check_region_pulse(
        MargarineMetric::default,
        &p,
        limits,
    ));
}
#[test]
fn native_row_totals_and_stop_sweeps_include_each_active_scale() {
    let (_, a) = crate::rdo::tests::fixture(33, 73, 0);
    let (_, b) = crate::rdo::tests::fixture(33, 73, 1);
    let input = |p| JxlInput::jxlrgb(Planes::new(p, 33, 73, [33; 3]).unwrap());
    let (_, crop) = crate::rdo::tests::fixture(17, 19, 1);
    let crop =
        JxlInput::jxlrgb(Planes::new(crop.each_ref().map(Vec::as_slice), 17, 19, [17; 3]).unwrap());
    for single in [false, true] {
        let config = RdoConfig {
            single_resolution: single,
            ..RdoConfig::default()
        };
        let parent = MargarineRef::new(input(a.each_ref().map(Vec::as_slice)), config).unwrap();
        for (operation, maps) in [
            ("prepare", NativeMaps::None),
            ("score", NativeMaps::None),
            ("score", NativeMaps::Diffmap),
            ("region", NativeMaps::None),
            ("region", NativeMaps::Diffmap),
        ] {
            let height: u64 = if operation == "region" { 19 } else { 73 };
            let rows = height + if single { 0 } else { height.div_ceil(2) };
            let checkpoints = core::cell::Cell::new(0);
            assert_conformance(pulse::check_checkpoints(
                pulse::Limits::new(512, 4096).with_require_progress(true),
                |p| match operation {
                    "prepare" => MargarineRef::new_with_pulse(
                        input(a.each_ref().map(Vec::as_slice)),
                        config,
                        p,
                    )
                    .map(|_| ()),
                    "score" => parent
                        .compare_with_pulse(
                            Rect {
                                x: 0,
                                y: 0,
                                width: 33,
                                height: 73,
                            },
                            input(b.each_ref().map(Vec::as_slice)),
                            &mut MargarineScratch::default(),
                            maps,
                            p,
                        )
                        .map(|_| ()),
                    _ => parent
                        .compare_with_pulse(
                            Rect {
                                x: 2,
                                y: 4,
                                width: 17,
                                height: 19,
                            },
                            crop,
                            &mut MargarineScratch::default(),
                            maps,
                            p,
                        )
                        .map(|_| ()),
                },
                AsStopReason::as_stop_reason,
                |case, trace| {
                    match case {
                        pulse::Case::Uninterrupted => {
                            let mut pending = vec![trace.progress.as_ref().unwrap()];
                            let mut leaves = Vec::new();
                            while let Some(node) = pending.pop() {
                                if node.children.is_empty() {
                                    leaves.push(node);
                                } else {
                                    pending.extend(&node.children);
                                }
                            }
                            assert_eq!(leaves.len(), 1);
                            assert_eq!(leaves[0].total, how_far::Total::Exact(rows));
                            assert_eq!(leaves[0].completed, rows);
                        }
                        pulse::Case::StopAt { checkpoint, .. } => {
                            checkpoints.set(checkpoints.get().max(checkpoint + 1));
                            if operation == "prepare" && checkpoint == 2 {
                                // This stop must happen in the frequency row walk,
                                // after the first batch, before all 73 rows finish.
                                assert_eq!(
                                    trace.progress.as_ref().unwrap().children[0].completed,
                                    32
                                );
                            }
                        }
                        _ => {}
                    }
                    Ok(())
                },
            ));
            eprintln!(
                "native {operation} {maps:?} single_resolution={single}: {} discovered checkpoints; {rows} exact row units",
                checkpoints.get()
            );
        }
    }
}
/// Stop-only sentinel: any phase planning by library/adapter-owned code panics.
struct SilentPulse {
    calls: AtomicUsize,
    stop_at: Option<(usize, StopReason)>,
}
impl Stop for SilentPulse {
    fn check(&self) -> Result<(), StopReason> {
        let index = self.calls.fetch_add(1, Ordering::Relaxed);
        match self.stop_at {
            Some((at, reason)) if at == index => Err(reason),
            _ => Ok(()),
        }
    }
}
impl Report for SilentPulse {
    fn advance(&self, _: u64) {}
    fn may_report(&self) -> bool {
        false
    }
}
impl Pulse for SilentPulse {
    fn split(
        &self,
        _: how_far::Execution,
        _: &[how_far::PhaseSpec<'_>],
    ) -> Result<Vec<how_far::Child<'_>>, how_far::PlanError> {
        panic!("non-reporting pulse must never plan phases");
    }
}
fn sweep_silent<E: core::fmt::Debug>(
    name: &str,
    mut run: impl FnMut(&dyn Pulse) -> Result<(), E>,
    classify: impl Fn(&E) -> Option<StopReason>,
) {
    let quiet = SilentPulse {
        calls: AtomicUsize::new(0),
        stop_at: None,
    };
    run(&quiet).unwrap();
    let count = quiet.calls.load(Ordering::Relaxed);
    assert!(count > 0);
    for at in 0..count {
        for reason in [StopReason::Cancelled, StopReason::TimedOut] {
            let quiet = SilentPulse {
                calls: AtomicUsize::new(0),
                stop_at: Some((at, reason)),
            };
            let result = run(&quiet);
            let err = result.expect_err("injected stop must propagate");
            assert_eq!(classify(&err), Some(reason), "{name} checkpoint {at}");
        }
    }
    eprintln!("non-reporting {name}: {count} discovered checkpoints, no phase planning");
}
#[test]
fn non_reporting_pulse_never_plans_and_keeps_both_stop_reasons() {
    let (a, pa) = crate::rdo::tests::fixture(33, 73, 0);
    let (b, pb) = crate::rdo::tests::fixture(33, 73, 1);
    let (_, crop) = crate::rdo::tests::fixture(17, 19, 1);
    let inp = |p| JxlInput::jxlrgb(Planes::new(p, 33, 73, [33; 3]).unwrap());
    let r = Rect {
        x: 2,
        y: 4,
        width: 17,
        height: 19,
    };
    let native =
        MargarineRef::new(inp(pa.each_ref().map(Vec::as_slice)), RdoConfig::default()).unwrap();
    sweep_silent(
        "native prepare",
        |pulse| {
            MargarineRef::new_with_pulse(
                inp(pa.each_ref().map(Vec::as_slice)),
                RdoConfig::default(),
                pulse,
            )
            .map(|_| ())
        },
        AsStopReason::as_stop_reason,
    );
    for maps in [NativeMaps::None, NativeMaps::Diffmap] {
        sweep_silent(
            "native full",
            |pulse| {
                native
                    .compare_with_pulse(
                        Rect {
                            x: 0,
                            y: 0,
                            width: 33,
                            height: 73,
                        },
                        inp(pb.each_ref().map(Vec::as_slice)),
                        &mut MargarineScratch::default(),
                        maps,
                        pulse,
                    )
                    .map(|_| ())
            },
            AsStopReason::as_stop_reason,
        );
        sweep_silent(
            "native region",
            |pulse| {
                native
                    .compare_with_pulse(
                        r,
                        JxlInput::jxlrgb(
                            Planes::new(crop.each_ref().map(Vec::as_slice), 17, 19, [17; 3])
                                .unwrap(),
                        ),
                        &mut MargarineScratch::default(),
                        maps,
                        pulse,
                    )
                    .map(|_| ())
            },
            AsStopReason::as_stop_reason,
        );
    }
    let factory = MargarineMetric::default();
    sweep_silent(
        "adapter prepare",
        |pulse| {
            factory
                .warm_reference(&packed(&a, 33, 73), EvalOpts::new().with_pulse(pulse))
                .map(|_| ())
        },
        api::stop_reason,
    );
    for opts in [EvalOpts::new(), EvalOpts::new().with_map("diffmap")] {
        sweep_silent(
            "adapter one-shot",
            |pulse| {
                MargarineMetric::default()
                    .evaluate(
                        &packed(&a, 33, 73),
                        &packed(&b, 33, 73),
                        opts.with_pulse(pulse),
                    )
                    .map(|_| ())
            },
            api::stop_reason,
        );
        let mut parent = factory
            .warm_reference(&packed(&a, 33, 73), EvalOpts::new())
            .unwrap();
        sweep_silent(
            "adapter full",
            |pulse| {
                parent
                    .evaluate(&packed(&b, 33, 73), opts.with_pulse(pulse))
                    .map(|_| ())
            },
            api::stop_reason,
        );
        let (region_b, _) = crate::rdo::tests::fixture(17, 19, 1);
        sweep_silent(
            "adapter region",
            |pulse| {
                let mut region =
                    parent.warm_region(PixelRect::new(2, 4, 17, 19), opts.with_pulse(pulse))?;
                region
                    .evaluate(&packed(&region_b, 17, 19), opts.with_pulse(pulse))
                    .map(|_| ())
            },
            api::stop_reason,
        );
    }
}

#[test]
fn closed_form_resource_plans_exact_retained_regions_and_modes() {
    let (w, h) = (128usize, 96usize);
    let (_, pa) = crate::rdo::tests::fixture(w, h, 0);
    let frame = planar(&pa, w, h, [w; 3]);
    let spec = FrameSpec::from_frame(&frame);

    for single_resolution in [false, true] {
        let metric = MargarineMetric {
            config: RdoConfig {
                single_resolution,
                ..RdoConfig::default()
            },
        };
        let pplan = metric
            .plan_prepare(&ResourceQuery::new(spec.clone()))
            .unwrap();
        if cfg!(feature = "rayon") {
            assert!(pplan.context_init().host().estimate_bytes().unwrap() > 0);
        } else {
            assert_eq!(pplan.context_init().host().estimate_bytes(), Some(0));
            assert_eq!(
                pplan.context_init().host().upper_bound_bytes(),
                Some(if cfg!(target_family = "wasm") {
                    0
                } else {
                    2 * 1024 * 1024
                })
            );
        }
        let prep = metric.warm_reference(&frame, EvalOpts::new()).unwrap();
        let expected_ret =
            (prep.reference.memory_bytes() - core::mem::size_of::<MargarineRef>()) as u64;
        assert_eq!(pplan.retained().host(), MemoryAmount::Exact(expected_ret));
        assert!(pplan.prepare_peak().host().estimate_bytes().unwrap() >= expected_ret);

        let rplan = prep
            .plan_region(
                PixelRect::new(0, 0, 8, 8),
                &ResourceQuery::new(spec.clone()),
            )
            .unwrap();
        assert_eq!(rplan.retained().host(), MemoryAmount::ZERO);
        assert_eq!(rplan.prepare_peak().host(), MemoryAmount::ZERO);

        let own = prep
            .plan_eval(
                &ResourceQuery::new(spec.clone())
                    .with_map("diffmap")
                    .with_delivery(OutputDelivery::Owned),
            )
            .unwrap();
        let expected_map_out = (w * h * 4
            + size_of::<helpers::MapData>()
            + SPECS.len() * size_of::<(ScoreSpec, f64)>()) as u64;
        assert_eq!(own.output().host(), MemoryAmount::Exact(expected_map_out));

        let lend = prep
            .plan_eval(
                &ResourceQuery::new(spec.clone())
                    .with_map("diffmap")
                    .with_delivery(OutputDelivery::Lending),
            )
            .unwrap();
        assert_eq!(lend.output().host(), MemoryAmount::ZERO);
    }

    // 8x8 region on a dual-scale parent inherits parent half-scale, so its
    // WarmRegionEvaluate plan strictly exceeds an 8x8 region on a single-scale parent.
    let dual_parent = MargarineMetric::default()
        .warm_reference(&frame, EvalOpts::new())
        .unwrap();
    let single_parent = MargarineMetric {
        config: RdoConfig {
            single_resolution: true,
            ..RdoConfig::default()
        },
    }
    .warm_reference(&frame, EvalOpts::new())
    .unwrap();
    let reg_spec = spec.with_size(8, 8);
    let dual_reg = dual_parent
        .warm_region(PixelRect::new(0, 0, 8, 8), EvalOpts::new())
        .unwrap();
    let single_reg = single_parent
        .warm_region(PixelRect::new(0, 0, 8, 8), EvalOpts::new())
        .unwrap();
    let dual_est = dual_reg
        .plan_eval(&ResourceQuery::new(reg_spec.clone()))
        .unwrap()
        .eval_scratch()
        .host()
        .estimate_bytes()
        .unwrap();
    let single_est = single_reg
        .plan_eval(&ResourceQuery::new(reg_spec))
        .unwrap()
        .eval_scratch()
        .host()
        .estimate_bytes()
        .unwrap();
    assert!(dual_est > single_est);
}

#[test]
fn margarine_declares_perceptual_distance_and_density_map_semantics() {
    let m = MargarineMetric::default();
    let scores = m.score_specs();
    assert_eq!(scores.len(), 5);
    let expected = [
        ("max", SpatialPooling::Max),
        ("p1", SpatialPooling::Mean),
        ("p2", SpatialPooling::Lp(2)),
        ("p3", SpatialPooling::Lp(3)),
        ("p6", SpatialPooling::Lp(6)),
    ];
    for (spec, (key, pooling)) in scores.iter().zip(expected) {
        assert_eq!(spec.key(), key);
        assert_eq!(spec.direction(), Direction::Lower);
        assert_eq!(spec.perfect(), Some(0.0));
        assert_eq!(spec.scale(), ScoreScale::PerceptualDistance);
        assert_eq!(spec.spatial_pooling(), pooling);
    }

    let maps = m.map_specs();
    assert_eq!(maps.len(), 1);
    assert_eq!(maps[0].key(), "diffmap");
    assert_eq!(maps[0].direction(), Direction::Lower);
    assert_eq!(maps[0].perfect(), Some(0.0));
    assert_eq!(maps[0].scale(), ScoreScale::PerceptualDistance);
    assert_eq!(maps[0].map_normalization(), MapNormalization::Density);
    assert_eq!(maps[0].spatial_pooling(), SpatialPooling::Max);
    assert_eq!(m.primary_map_key(), Some("diffmap"));
    assert_eq!(m.min_size(), Some((8, 8)));

    let (w, h) = (32usize, 32usize);
    let (_, pa) = crate::rdo::tests::fixture(w, h, 0);
    let (_, pb) = crate::rdo::tests::fixture(w, h, 1);
    let ref_v = planar(&pa, w, h, [w; 3]);
    let cand_v = planar(&pb, w, h, [w; 3]);

    let mut prepared = api::prepare_reference(&m, &ref_v, EvalOpts::new()).unwrap();
    assert_eq!(prepared.score_specs(), scores);
    assert_eq!(prepared.map_specs(), maps);

    let reg = prepared
        .prepare_region(PixelRect::new(0, 0, 16, 16), EvalOpts::new())
        .unwrap();
    assert_eq!(reg.score_specs(), scores);
    assert_eq!(reg.map_specs(), maps);

    let eval = prepared
        .score(&cand_v, EvalOpts::new().with_map("diffmap"))
        .unwrap();
    let max_score = eval.score("max").unwrap().value;
    let map = eval.map("diffmap").expect("diffmap");
    let full = PixelRect::new(0, 0, w as u32, h as u32);
    let max_density = map.max_rect_density(full).unwrap();
    assert!(
        (max_density - max_score).abs() <= 1e-6 * max_score.abs().max(1.0),
        "Density max_rect_density {max_density} vs max score {max_score}"
    );
}

#[test]
fn margarine_named_set_and_skip_scores_preserve_bit_exact_diffmap() {
    fn map_bits(e: &impl Evaluation) -> Vec<u32> {
        let m = e.map("diffmap").unwrap();
        (0..m.values.height())
            .flat_map(|y| m.f32_row(y).unwrap().iter().copied())
            .map(f32::to_bits)
            .collect()
    }
    let (_, pa) = crate::rdo::tests::fixture(33, 25, 0);
    let (_, pb) = crate::rdo::tests::fixture(33, 25, 1);
    let (_, pc) = crate::rdo::tests::fixture(17, 15, 2);
    let (rf, cf, rcf) = (
        planar(&pa, 33, 25, [33; 3]),
        planar(&pb, 33, 25, [33; 3]),
        planar(&pc, 17, 15, [17; 3]),
    );
    let keys = ["diffmap"];
    let mut m = MargarineMetric::default();
    let base = m
        .evaluate(&rf, &cf, EvalOpts::new().with_map("diffmap"))
        .unwrap();
    let expected = map_bits(&base);
    let ns = m
        .evaluate(&rf, &cf, EvalOpts::new().with_maps(&keys))
        .unwrap();
    assert_eq!(
        (values(&ns), map_bits(&ns)),
        (values(&base), expected.clone())
    );

    let mut warm = m.warm_reference(&rf, EvalOpts::new()).unwrap();
    for opts in [
        EvalOpts::new().with_map_only("diffmap"),
        EvalOpts::new().with_maps_only(&keys),
        EvalOpts::new().with_native_map_only(),
    ] {
        let out = api::score(&mut m, &rf, &cf, opts).unwrap();
        let wout = warm.evaluate(&cf, opts).unwrap();
        assert_eq!((out.scores().count(), wout.scores().count()), (0, 0));
        assert_eq!(
            (map_bits(&out), map_bits(&wout)),
            (expected.clone(), expected.clone())
        );
    }
    let mut reg = warm
        .warm_region(PixelRect::new(2, 4, 17, 15), EvalOpts::new())
        .unwrap();
    let rb = reg
        .evaluate(&rcf, EvalOpts::new().with_native_map())
        .unwrap();
    let rmo = reg
        .evaluate(&rcf, EvalOpts::new().with_maps_only(&keys))
        .unwrap();
    assert_eq!(rmo.scores().count(), 0);
    assert_eq!(map_bits(&rmo), map_bits(&rb));

    let spec = FrameSpec::from_frame(&rf);
    let q = |ks| ResourceQuery::new(spec.clone()).with_maps(ks);
    let p1 = m
        .plan_resources(&ResourceQuery::new(spec.clone()).with_map("diffmap"))
        .unwrap();
    assert_eq!(m.plan_resources(&q(&keys)).unwrap().output(), p1.output());
    assert_eq!(kind(m.plan_resources(&q(&[]))), ErrorKind::InvalidConfig);
    assert_eq!(
        kind(m.plan_resources(&q(&["diffmap", "nope"]))),
        ErrorKind::NoMap
    );
    assert_eq!(
        kind(warm.evaluate(&cf, EvalOpts::new().with_skip_scores(true))),
        ErrorKind::InvalidConfig
    );
}

#[test]
fn margarine_sdr_wide_gamut_and_rgb16_match_zenpixels_convert_and_fail_closed() {
    use zenpixels_convert::{ConvertExt, ConvertPolicy};

    let (w, h) = (32usize, 24usize);
    let n = w * h;
    let mk_u8 = |bias: i32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 3);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 7 + y * 5 + 30) as i32 + bias).clamp(0, 255) as u8;
                let g = ((x * 3 + y * 9 + 60) as i32 - bias / 2).clamp(0, 255) as u8;
                let b = ((x * 11 + y * 4 + 20) as i32 + bias / 3).clamp(0, 255) as u8;
                out.extend_from_slice(&[r, g, b]);
            }
        }
        out
    };
    let mk_u16 = |bias: i32| -> Vec<u16> {
        let mut out = Vec::with_capacity(n * 3);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 1800 + y * 1300 + 8000) as i32 + bias).clamp(0, 65535) as u16;
                let g = ((x * 900 + y * 2200 + 14000) as i32 - bias / 2).clamp(0, 65535) as u16;
                let b = ((x * 2600 + y * 1000 + 6000) as i32 + bias / 3).clamp(0, 65535) as u16;
                out.extend_from_slice(&[r, g, b]);
            }
        }
        out
    };
    let mk_f32 = |bias: f32| -> Vec<f32> {
        let mut out = Vec::with_capacity(n * 3);
        for y in 0..h {
            for x in 0..w {
                let r = (((x * 7 + y * 5) as f32 / 360.0) + 0.15 + bias).clamp(0.0, 1.0);
                let g = (((x * 3 + y * 9) as f32 / 360.0) + 0.22 - bias * 0.5).clamp(0.0, 1.0);
                let b = (((x * 11 + y * 4) as f32 / 460.0) + 0.10 + bias * 0.3).clamp(0.0, 1.0);
                out.extend_from_slice(&[r, g, b]);
            }
        }
        out
    };
    let u16_bytes = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_ne_bytes()).collect() };
    let to_planes = |v: &[f32]| -> [Vec<f32>; 3] {
        let mut ps = [
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        ];
        for px in v.as_chunks::<3>().0 {
            ps[0].push(px[0]);
            ps[1].push(px[1]);
            ps[2].push(px[2]);
        }
        ps
    };
    let policy = ConvertPolicy::working_linear();
    let mut metric = MargarineMetric::default();

    let assert_oracle_parity = |m: &mut MargarineMetric,
                                label: &str,
                                ref_view: &PixelView<'_>,
                                cand_view: &PixelView<'_>| {
        let ref_lin = ref_view
            .convert_to(&formats::RGBF32_LINEAR, &policy)
            .unwrap();
        let cand_lin = cand_view
            .convert_to(&formats::RGBF32_LINEAR, &policy)
            .unwrap();
        let rf = FrameView::Packed(ref_view.clone());
        let cf = FrameView::Packed(cand_view.clone());
        let expected = api::score(
            m,
            &FrameView::Packed(ref_lin.as_view()),
            &FrameView::Packed(cand_lin.as_view()),
            EvalOpts::new(),
        )
        .unwrap();
        let got = api::score(m, &rf, &cf, EvalOpts::new()).unwrap();
        for (e, g) in expected.scores().zip(got.scores()) {
            let tol = 2e-4 * e.value.abs().max(1.0);
            assert!(
                (e.value - g.value).abs() <= tol,
                "{label} {}: got={} vs zenpixels-convert oracle={}",
                e.spec.key(),
                g.value,
                e.value
            );
        }
        // Resource planning admits the same format and reports non-zero scratch.
        let plan = m
            .plan_resources(&ResourceQuery::new(FrameSpec::from_frame(&rf)))
            .unwrap();
        assert!(plan.eval_scratch().host().estimate_bytes().unwrap() > 0);
        // WarmReference + PrepareRegion agree with cold evaluation.
        let mut warm = m.warm_reference(&rf, EvalOpts::new()).unwrap();
        assert_eq!(
            values(&warm.evaluate(&cf, EvalOpts::new()).unwrap()),
            values(&got)
        );
        let region = PixelRect::new(4, 4, 16, 12);
        let mut reg = warm.warm_region(region, EvalOpts::new()).unwrap();
        let crop_cf = cf.crop(region).unwrap();
        let reg_got = reg.evaluate(&crop_cf, EvalOpts::new()).unwrap();
        let reg_oracle = m
            .warm_reference(&FrameView::Packed(ref_lin.as_view()), EvalOpts::new())
            .unwrap()
            .warm_region(region, EvalOpts::new())
            .unwrap()
            .evaluate(
                &FrameView::Packed(cand_lin.as_view()).crop(region).unwrap(),
                EvalOpts::new(),
            )
            .unwrap();
        for (e, g) in reg_oracle.scores().zip(reg_got.scores()) {
            let tol = 2e-4 * e.value.abs().max(1.0);
            assert!(
                (e.value - g.value).abs() <= tol,
                "{label} region {}: got={} vs oracle={}",
                e.spec.key(),
                g.value,
                e.value
            );
        }
    };

    let r8 = mk_u8(0);
    let d8 = mk_u8(12);
    let r16 = mk_u16(0);
    let d16 = mk_u16(1800);
    let rf32 = mk_f32(0.0);
    let df32 = mk_f32(0.06);

    for (pname, prim) in [
        ("bt709", Primaries::Bt709),
        ("p3", Primaries::DisplayP3),
        ("bt2020", Primaries::Bt2020),
    ] {
        let cs_srgb = ColorSpace::rgb(
            prim,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        );
        let cs_lin = ColorSpace::rgb(
            prim,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            None,
        );
        let f_u8 = PixelFormat::new(SampleLayout::RGB8, cs_srgb.clone()).unwrap();
        let f_u16 = PixelFormat::new(SampleLayout::RGB16, cs_srgb.clone()).unwrap();
        let f_f32s = PixelFormat::new(SampleLayout::RGBF32, cs_srgb).unwrap();
        let f_f32l = PixelFormat::new(SampleLayout::RGBF32, cs_lin.clone()).unwrap();

        let rb8 = PixelBuf::from_bytes(r8.clone(), w as u32, h as u32, f_u8.clone()).unwrap();
        let db8 = PixelBuf::from_bytes(d8.clone(), w as u32, h as u32, f_u8).unwrap();
        assert_oracle_parity(
            &mut metric,
            &format!("{pname}_rgb8"),
            &rb8.as_view(),
            &db8.as_view(),
        );

        let rb16 =
            PixelBuf::from_bytes(u16_bytes(&r16), w as u32, h as u32, f_u16.clone()).unwrap();
        let db16 = PixelBuf::from_bytes(u16_bytes(&d16), w as u32, h as u32, f_u16).unwrap();
        assert_oracle_parity(
            &mut metric,
            &format!("{pname}_rgb16"),
            &rb16.as_view(),
            &db16.as_view(),
        );

        let rbs =
            PixelBuf::from_bytes(f32_bytes(&rf32), w as u32, h as u32, f_f32s.clone()).unwrap();
        let dbs = PixelBuf::from_bytes(f32_bytes(&df32), w as u32, h as u32, f_f32s).unwrap();
        assert_oracle_parity(
            &mut metric,
            &format!("{pname}_rgbf32_srgb"),
            &rbs.as_view(),
            &dbs.as_view(),
        );

        let rbl =
            PixelBuf::from_bytes(f32_bytes(&rf32), w as u32, h as u32, f_f32l.clone()).unwrap();
        let dbl = PixelBuf::from_bytes(f32_bytes(&df32), w as u32, h as u32, f_f32l).unwrap();
        assert_oracle_parity(
            &mut metric,
            &format!("{pname}_rgbf32_lin"),
            &rbl.as_view(),
            &dbl.as_view(),
        );

        // Strided planar F32 Linear matches packed RGBF32 Linear bit-for-bit.
        let r_ps = to_planes(&rf32);
        let d_ps = to_planes(&df32);
        let pad_planes = |ps: &[Vec<f32>; 3]| -> [Vec<f32>; 3] {
            core::array::from_fn(|c| {
                let stride = w + c + 1;
                let mut buf = vec![f32::NAN; stride * h];
                for y in 0..h {
                    buf[y * stride..y * stride + w].copy_from_slice(&ps[c][y * w..(y + 1) * w]);
                }
                buf
            })
        };
        let rp = pad_planes(&r_ps);
        let dp = pad_planes(&d_ps);
        fn mk_pv(ps: &[Vec<f32>; 3], w: usize, h: usize) -> [PlaneView<'_>; 3] {
            [0, 1, 2].map(|c| {
                PlaneView::from_samples_strided(
                    &ps[c],
                    w as u32,
                    h as u32,
                    SampleStride(w + c + 1),
                    PlaneFormat::new(
                        [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                        SampleType::F32,
                    ),
                )
                .unwrap()
            })
        }
        let r_pv = mk_pv(&rp, w, h);
        let d_pv = mk_pv(&dp, w, h);
        let r_pf = FrameView::Planar(
            PlanarView::new(w as u32, h as u32, &r_pv)
                .unwrap()
                .with_color(cs_lin.clone()),
        );
        let d_pf = FrameView::Planar(
            PlanarView::new(w as u32, h as u32, &d_pv)
                .unwrap()
                .with_color(cs_lin),
        );
        let packed_out = api::score(
            &mut metric,
            &FrameView::Packed(rbl.as_view()),
            &FrameView::Packed(dbl.as_view()),
            EvalOpts::new(),
        )
        .unwrap();
        let planar_out = api::score(&mut metric, &r_pf, &d_pf, EvalOpts::new()).unwrap();
        assert_eq!(
            values(&planar_out),
            values(&packed_out),
            "{pname} planar vs packed"
        );
    }

    // Wide-gamut Display P3 must NOT silently relabel as BT.709.
    let bt709_r8 =
        PixelBuf::from_bytes(r8.clone(), w as u32, h as u32, formats::RGB8_SRGB.clone()).unwrap();
    let bt709_d8 =
        PixelBuf::from_bytes(d8.clone(), w as u32, h as u32, formats::RGB8_SRGB.clone()).unwrap();
    let p3_fmt = PixelFormat::new(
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
    let p3_r8 = PixelBuf::from_bytes(r8, w as u32, h as u32, p3_fmt.clone()).unwrap();
    let p3_d8 = PixelBuf::from_bytes(d8, w as u32, h as u32, p3_fmt).unwrap();
    let s_709 = api::score(
        &mut metric,
        &FrameView::Packed(bt709_r8.as_view()),
        &FrameView::Packed(bt709_d8.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    let s_p3 = api::score(
        &mut metric,
        &FrameView::Packed(p3_r8.as_view()),
        &FrameView::Packed(p3_d8.as_view()),
        EvalOpts::new(),
    )
    .unwrap()
    .primary_score()
    .unwrap()
    .value;
    assert!(
        (s_709 - s_p3).abs() > 1e-4,
        "Display P3 must differ from BT.709: 709={s_709} p3={s_p3}"
    );

    // Finite gamut overflow (3.0e38 * 1.66 -> +inf) must fail InvalidInput on packed & planar.
    let mut ov = rf32.clone();
    ov[3] = 3.0e38;
    let bt2020_lin = ColorSpace::rgb(
        Primaries::Bt2020,
        Transfer::Linear,
        SignalRange::Full,
        AlphaMode::None,
        None,
    );
    let f_2020_lin = PixelFormat::new(SampleLayout::RGBF32, bt2020_lin.clone()).unwrap();
    let ok_2020 =
        PixelBuf::from_bytes(f32_bytes(&rf32), w as u32, h as u32, f_2020_lin.clone()).unwrap();
    let ov_2020 = PixelBuf::from_bytes(f32_bytes(&ov), w as u32, h as u32, f_2020_lin).unwrap();
    assert_eq!(
        kind(api::score(
            &mut metric,
            &FrameView::Packed(ok_2020.as_view()),
            &FrameView::Packed(ov_2020.as_view()),
            EvalOpts::new(),
        )),
        ErrorKind::InvalidInput
    );
    let ok_ps = to_planes(&rf32);
    let ov_ps = to_planes(&ov);
    fn mk_tight(ps: &[Vec<f32>; 3], w: usize, h: usize) -> [PlaneView<'_>; 3] {
        [0, 1, 2].map(|c| {
            PlaneView::from_samples(
                &ps[c],
                w as u32,
                h as u32,
                PlaneFormat::new(
                    [PlaneRole::R, PlaneRole::G, PlaneRole::B][c],
                    SampleType::F32,
                ),
            )
            .unwrap()
        })
    }
    let ok_pv = mk_tight(&ok_ps, w, h);
    let ov_pv = mk_tight(&ov_ps, w, h);
    assert_eq!(
        kind(api::score(
            &mut metric,
            &FrameView::Planar(
                PlanarView::new(w as u32, h as u32, &ok_pv)
                    .unwrap()
                    .with_color(bt2020_lin.clone()),
            ),
            &FrameView::Planar(
                PlanarView::new(w as u32, h as u32, &ov_pv)
                    .unwrap()
                    .with_color(bt2020_lin),
            ),
            EvalOpts::new(),
        )),
        ErrorKind::InvalidInput
    );

    // Fail-closed checks: PQ, HLG, HDR metadata, diffuse_white, alpha, narrow range, unknown primaries, orientation.
    let assert_unsupported = |m: &mut MargarineMetric, f: &FrameView<'_>, label: &str| {
        assert_eq!(
            kind(m.evaluate(f, f, EvalOpts::new())),
            ErrorKind::UnsupportedInput,
            "{label} evaluate"
        );
        assert_eq!(
            api::score(m, f, f, EvalOpts::new())
                .err()
                .unwrap()
                .error()
                .kind(),
            ErrorKind::UnsupportedInput,
            "{label} api::score"
        );
        assert_eq!(
            kind(m.plan_resources(&ResourceQuery::new(FrameSpec::from_frame(f)))),
            ErrorKind::UnsupportedInput,
            "{label} plan"
        );
    };
    let mk_buf = |layout: SampleLayout, cs: ColorSpace| {
        PixelBuf::new(w as u32, h as u32, PixelFormat::new(layout, cs).unwrap()).unwrap()
    };
    let pq = mk_buf(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Pq,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let hlg = mk_buf(
        SampleLayout::RGB16,
        ColorSpace::rgb(
            Primaries::Bt2020,
            Transfer::Hlg(HlgMode::Scene),
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let with_dw = mk_buf(
        SampleLayout::RGBF32,
        ColorSpace::rgb(
            Primaries::Bt709,
            Transfer::Linear,
            SignalRange::Full,
            AlphaMode::None,
            Some(DiffuseWhite::BT2408),
        ),
    );
    let with_alpha = mk_buf(
        SampleLayout::RGBA8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::Opaque,
            None,
        ),
    );
    let narrow = mk_buf(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::DisplayP3,
            Transfer::Srgb,
            SignalRange::Narrow,
            AlphaMode::None,
            None,
        ),
    );
    let unknown_p = mk_buf(
        SampleLayout::RGB8,
        ColorSpace::rgb(
            Primaries::Unknown,
            Transfer::Srgb,
            SignalRange::Full,
            AlphaMode::None,
            None,
        ),
    );
    let hdr_meta = HdrMetadata::new(Some(ContentLightLevel::new(1000, 400)), None);
    let with_hdr = bt709_r8.clone().with_hdr(hdr_meta);
    let rotated = bt709_r8.with_orientation(Orientation::Rotate90);
    for (buf, label) in [
        (&pq, "pq"),
        (&hlg, "hlg"),
        (&with_dw, "diffuse_white"),
        (&with_alpha, "alpha"),
        (&narrow, "narrow"),
        (&unknown_p, "unknown_primaries"),
        (&with_hdr, "hdr_metadata"),
        (&rotated, "orientation"),
    ] {
        assert_unsupported(&mut metric, &FrameView::Packed(buf.as_view()), label);
    }
}

#[test]
fn margarine_max_threads_one_and_evaluate_shared_match_default() {
    use core::num::NonZeroUsize;

    let (w, h) = (96usize, 64usize);
    let (_, pa) = crate::rdo::tests::fixture(w, h, 0);
    let (_, pb) = crate::rdo::tests::fixture(w, h, 1);
    let (_, pc) = crate::rdo::tests::fixture(w, h, 2);
    let fa = planar(&pa, w, h, [w; 3]);
    let fb = planar(&pb, w, h, [w; 3]);
    let fc = planar(&pc, w, h, [w; 3]);

    let metric = MargarineMetric::default();
    let mut prep = metric.warm_reference(&fa, EvalOpts::new()).unwrap();
    let default_eval = prep
        .evaluate(&fb, EvalOpts::new().with_map("diffmap"))
        .unwrap();
    let serial_opts = EvalOpts::new()
        .with_map("diffmap")
        .with_max_threads(NonZeroUsize::MIN);
    let serial_eval = prep.evaluate(&fb, serial_opts).unwrap();

    for (a, b) in default_eval.scores().zip(serial_eval.scores()) {
        assert_eq!(a.spec.key(), b.spec.key());
        assert_eq!(a.value.to_bits(), b.value.to_bits());
    }
    let dm_a = default_eval.map("diffmap").unwrap();
    let dm_b = serial_eval.map("diffmap").unwrap();
    for y in 0..h as u32 {
        assert_eq!(dm_a.f32_row(y).unwrap(), dm_b.f32_row(y).unwrap());
    }

    // Resource plan with max_threads=1 or max_threads=2 reports 1 scaling thread
    // and serial context_init (never starting the global Rayon pool).
    for limit in [1usize, 2] {
        let q = ResourceQuery::new(FrameSpec::from_frame(&fa))
            .with_max_threads(NonZeroUsize::new(limit).unwrap());
        let p = metric.plan_resources(&q).unwrap();
        assert_eq!(p.max_scaling_threads(), 1);
        assert_eq!(p.context_init().host().estimate_bytes(), Some(0));
    }

    // Concurrent evaluate_shared on PreparedMargarine and MargarineRegion matches exclusive.
    let exp_b = prep
        .evaluate(&fb, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value
        .to_bits();
    let exp_c = prep
        .evaluate(&fc, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value
        .to_bits();
    let tile = PixelRect::new(2, 4, 17, 19);
    let mut reg = prep.warm_region(tile, EvalOpts::new()).unwrap();
    let fb_crop = fb.crop(tile).unwrap();
    let fc_crop = fc.crop(tile).unwrap();
    let exp_rb = reg
        .evaluate(&fb_crop, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value
        .to_bits();
    let exp_rc = reg
        .evaluate(&fc_crop, EvalOpts::new())
        .unwrap()
        .primary_score()
        .unwrap()
        .value
        .to_bits();

    std::thread::scope(|scope| {
        let p_ref = &prep;
        let r_ref = &reg;
        let h1 = scope.spawn(move || {
            let s = p_ref
                .evaluate_shared(&fb, EvalOpts::new().with_max_threads(NonZeroUsize::MIN))
                .unwrap()
                .primary_score()
                .unwrap()
                .value
                .to_bits();
            let rs = r_ref
                .evaluate_shared(
                    &fb_crop,
                    EvalOpts::new().with_max_threads(NonZeroUsize::MIN),
                )
                .unwrap()
                .primary_score()
                .unwrap()
                .value
                .to_bits();
            (s, rs)
        });
        let h2 = scope.spawn(move || {
            let s = p_ref
                .evaluate_shared(&fc, EvalOpts::new())
                .unwrap()
                .primary_score()
                .unwrap()
                .value
                .to_bits();
            let rs = r_ref
                .evaluate_shared(&fc_crop, EvalOpts::new())
                .unwrap()
                .primary_score()
                .unwrap()
                .value
                .to_bits();
            (s, rs)
        });
        assert_eq!(h1.join().unwrap(), (exp_b, exp_rb));
        assert_eq!(h2.join().unwrap(), (exp_c, exp_rc));
    });
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn margarine_max_threads_two_never_spawns_extra_workers() {
    use core::num::NonZeroUsize;
    const CHILD_ENV: &str = "MARGARINE_MAX_THREADS_2_CHILD";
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
        let (w, h) = (256usize, 256usize);
        let pa: [Vec<f32>; 3] = core::array::from_fn(|c| vec![0.2 + c as f32 * 0.05; w * h]);
        let pb: [Vec<f32>; 3] = core::array::from_fn(|c| vec![0.3 + c as f32 * 0.05; w * h]);
        let fa = planar(&pa, w, h, [w; 3]);
        let fb = planar(&pb, w, h, [w; 3]);
        let before = read_threads();
        let mut metric = MargarineMetric::default();
        let opts = EvalOpts::new().with_max_threads(NonZeroUsize::new(2).unwrap());
        let out = metric.evaluate(&fa, &fb, opts).unwrap();
        assert!(out.primary_score().unwrap().value.is_finite());
        let after = read_threads();
        assert_eq!(
            after,
            before,
            "MargarineMetric with max_threads(2) spawned {} extra thread(s) (before={before}, after={after})",
            after.saturating_sub(before)
        );
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let output = std::process::Command::new(exe)
        .args([
            "--exact",
            "zenpsy::tests::margarine_max_threads_two_never_spawns_extra_workers",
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
