use super::*;
use api::how_far::{Stop, StopReason};
use api::zenpixels::*;
use std::sync::atomic::{AtomicUsize, Ordering};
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
    assert_eq!(values(&got), values(&assessment(native).unwrap()));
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
#[test]
fn exact_map_keys_orientation_resources_and_nonfinite_errors_keep_kinds_and_traces() {
    let (w, h) = (8, 8);
    let (a, mut p) = crate::rdo::tests::fixture(w, h, 0);
    let factory = MargarineMetric::default();
    assert_eq!(
        kind(factory.warm_reference(&packed(&a, w, h), EvalOpts::new().with_map("p3"))),
        ErrorKind::NoMap
    );
    assert_eq!(
        kind(factory.warm_reference(&packed(&a, w, h), EvalOpts::new().with_max_pixels(63))),
        ErrorKind::Resource
    );
    for orientation in Orientation::ALL.into_iter().skip(1) {
        for input in [packed(&a, w, h), planar(&p, w, h, [w; 3])] {
            let bad = match input {
                FrameView::Packed(v) => FrameView::Packed(v.with_orientation(orientation)),
                FrameView::Planar(v) => FrameView::Planar(v.with_orientation(orientation)),
                _ => unreachable!(),
            };
            assert_eq!(
                kind(factory.warm_reference(&bad, EvalOpts::new())),
                ErrorKind::UnsupportedInput
            );
        }
    }
    p[1][7] = f32::NAN;
    let err = match factory.warm_reference(&planar(&p, w, h, [w; 3]), EvalOpts::new()) {
        Err(e) => e,
        Ok(_) => panic!("nonfinite accepted"),
    };
    assert_eq!(err.error().kind(), ErrorKind::InvalidInput);
    assert!(err.error().detail().is_some());
    assert!(err.frames().next().is_some());
    let mut prepared = factory
        .warm_reference(&packed(&a, w, h), EvalOpts::new())
        .unwrap();
    assert_eq!(
        kind(prepared.evaluate(&packed(&a, w, h), EvalOpts::new().with_map("max"))),
        ErrorKind::NoMap
    );
    assert_eq!(
        prepared
            .evaluate(&packed(&a, w, h), EvalOpts::new())
            .unwrap()
            .scores()
            .next()
            .unwrap()
            .value,
        0.0
    );
    let error = whereat::at(MetricError::new(ErrorKind::Backend).with_message("consumer sentinel"));
    let expected = error.frames().next().unwrap().location().unwrap();
    let mut error = Some(error);
    let out = prepared.with_evaluation(&packed(&a, w, h), EvalOpts::new(), &mut |_| {
        Err(error.take().unwrap())
    });
    let e = out.err().unwrap();
    assert_eq!(e.error().kind(), ErrorKind::Backend);
    assert_eq!(e.frames().next().unwrap().location(), Some(expected));
}
struct Deadline {
    checks: AtomicUsize,
    after: usize,
}
impl Stop for Deadline {
    fn check(&self) -> Result<(), StopReason> {
        if self.checks.fetch_add(1, Ordering::Relaxed) >= self.after {
            Err(StopReason::TimedOut)
        } else {
            Ok(())
        }
    }
}

#[test]
fn cancellation_during_streaming_preserves_reason_and_reusable_state() {
    let (w, h) = (33, 277);
    let (a, _) = crate::rdo::tests::fixture(w, h, 0);
    let (b, _) = crate::rdo::tests::fixture(w, h, 1);
    let mut prepared = MargarineMetric::default()
        .warm_reference(&packed(&a, w, h), EvalOpts::new())
        .unwrap();
    let expected = values(
        &prepared
            .evaluate(&packed(&b, w, h), EvalOpts::new())
            .unwrap(),
    );
    let deadline = std::sync::Arc::new(Deadline {
        checks: AtomicUsize::new(0),
        after: 6,
    });
    let pulse = api::how_far::StopOnly::new(deadline.clone());
    let err = prepared
        .evaluate(&packed(&b, w, h), EvalOpts::new().with_pulse(&pulse))
        .err()
        .unwrap();
    assert_eq!(api::stop_reason(&err), Some(StopReason::TimedOut));
    assert!(deadline.checks.load(Ordering::Relaxed) > 6);
    assert_eq!(
        values(
            &prepared
                .evaluate(&packed(&b, w, h), EvalOpts::new())
                .unwrap()
        ),
        expected
    );
}
