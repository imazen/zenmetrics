//! `zenpixels::PixelView` integration smoke test.
//!
//! Only built under `--features pixels`. Verifies that scoring
//! through `Cvvdp::score_pixels` produces the same result as the
//! raw-bytes `Cvvdp::score` entry point.

#![cfg(feature = "pixels")]

use cvvdp::{Cvvdp, CvvdpParams};
use zenpixels::{PixelFormat, PixelView};

fn make_bytes(w: usize, h: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    let mut out = vec![0u8; w * h * 3];
    for v in out.iter_mut() {
        s = s.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = (s >> 16) as u8;
    }
    out
}

#[test]
fn score_pixels_matches_score_bytes() {
    let w = 64;
    let h = 64;
    let r = make_bytes(w, h, 17);
    let d = make_bytes(w, h, 18);

    let mut cv = Cvvdp::new(w as u32, h as u32, CvvdpParams::default()).unwrap();
    let jod_bytes = cv.score(&r, &d).unwrap();

    let row_bytes = (w as usize) * PixelFormat::RGB8_SRGB.layout().bytes_per_pixel();
    let r_slice = PixelView::new(&r, w as u32, h as u32, row_bytes, PixelFormat::RGB8_SRGB)
        .expect("ref slice");
    let d_slice = PixelView::new(&d, w as u32, h as u32, row_bytes, PixelFormat::RGB8_SRGB)
        .expect("dist slice");
    let mut cv2 = Cvvdp::new(w as u32, h as u32, CvvdpParams::default()).unwrap();
    let jod_pixels = cv2.score_pixels(r_slice, d_slice).unwrap();

    let diff = (jod_bytes - jod_pixels).abs();
    assert!(
        diff < 1e-5,
        "byte JOD {jod_bytes} vs pixels JOD {jod_pixels} diff {diff}"
    );
}

#[test]
fn score_pixels_converts_padded_bgr_without_changing_the_score() {
    let (width, height) = (64, 48);
    let packed = make_bytes(width, height, 31);
    let distorted = make_bytes(width, height, 32);
    let stride = width * 3 + 13;
    let bgr = |rgb: &[u8]| {
        let mut bytes = vec![255; stride * height];
        for (src, dst) in rgb
            .chunks_exact(width * 3)
            .zip(bytes.chunks_exact_mut(stride))
        {
            for (src, dst) in src
                .chunks_exact(3)
                .zip(dst[..width * 3].chunks_exact_mut(3))
            {
                dst.copy_from_slice(&[src[2], src[1], src[0]]);
            }
        }
        bytes
    };
    let reference_bgr = bgr(&packed);
    let distorted_bgr = bgr(&distorted);
    let reference = PixelView::new(
        &reference_bgr,
        width as u32,
        height as u32,
        stride,
        PixelFormat::BGR8_SRGB,
    )
    .unwrap();
    let candidate = PixelView::new(
        &distorted_bgr,
        width as u32,
        height as u32,
        stride,
        PixelFormat::BGR8_SRGB,
    )
    .unwrap();
    let mut metric = Cvvdp::new(width as u32, height as u32, CvvdpParams::default()).unwrap();
    let expected = metric.score(&packed, &distorted).unwrap();
    let actual = metric.score_pixels(reference, candidate).unwrap();
    assert_eq!(actual.to_bits(), expected.to_bits());
}
