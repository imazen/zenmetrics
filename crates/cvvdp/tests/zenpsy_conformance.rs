#![cfg(feature = "zenpsy")]

use cvvdp::display::DisplayPreset;
use cvvdp::zenpsy::{Cvvdp, DISTORTION_KEY, SCORE_KEY};
use zenpsy_api::zenpixels::{
    ColorSpace, PixelRect, PlanarView, PlaneFormat, PlaneRole, PlaneView, SampleType,
};
use zenpsy_api::{
    DynPrepareReference, Erased, EvalOpts, FrameView, PatchDecision, PatchSession,
    prepare_reference,
};
use zenpsy_testkit::{
    MetricProfile, assert_conformance, check_metric, check_patch_session, check_prepared,
    check_prepared_erased,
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
fn cvvdp_passes_full_zenpsy_testkit_and_patch_session_conformance() {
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
        assert_conformance(check_patch_session(&Cvvdp::new(preset), &profile, 1e-6));
    }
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
