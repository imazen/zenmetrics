// Shared metric kernels for the evaluation driver and Margarine command.
#[cfg(feature = "image-io")]
extern crate image as image_io;

#[path = "box_blur.rs"]
#[cfg(not(feature = "multirate"))]
mod blur;
#[path = "multirate_blur.rs"]
#[cfg(feature = "multirate")]
mod blur;

const CANDIDATE: &str = "simd-row-malta";
#[path = "vendor/butteraugli/consts.rs"]
#[allow(clippy::inconsistent_digit_grouping, clippy::excessive_precision)]
mod consts;
#[path = "vendor/butteraugli/diff.rs"]
mod diff;
#[path = "vendor/butteraugli/blur.rs"]
#[allow(clippy::implicit_saturating_sub, clippy::needless_range_loop)]
mod exact_blur;
#[path = "rdo_image.rs"]
mod image;
#[path = "vendor/butteraugli/malta.rs"]
#[allow(
    clippy::implicit_saturating_sub,
    clippy::needless_range_loop,
    clippy::too_many_arguments
)]
mod shared_malta;
#[cfg(not(any(
    feature = "compact4",
    feature = "sparse",
    feature = "lattice",
    feature = "physical"
)))]
use shared_malta as malta;
#[cfg(feature = "full-malta")]
mod full_malta;
#[cfg(feature = "physical")]
mod half_malta_bank;
#[cfg(all(feature = "full-malta", not(feature = "row-malta")))]
use full_malta as malta;
#[cfg(feature = "row-malta")]
mod malta {
    #[cfg(feature = "native-uhf")]
    pub(crate) use crate::full_malta::native_uhf_diff_map as malta_diff_map;
    #[cfg(not(feature = "native-uhf"))]
    pub(crate) use crate::full_malta::sampled_rows_diff_map as malta_diff_map;
}
#[cfg(all(
    feature = "compact4",
    not(any(feature = "sparse", feature = "lattice", feature = "physical"))
))]
#[path = "directional_malta.rs"]
mod malta;
#[cfg(all(
    any(feature = "sparse", feature = "lattice"),
    not(any(feature = "physical", feature = "full-malta"))
))]
#[path = "sparse_malta.rs"]
mod malta;
#[cfg(all(feature = "physical", not(feature = "full-malta")))]
#[path = "physical_malta.rs"]
mod malta;
#[cfg(any(feature = "sparse", feature = "lattice", feature = "physical"))]
mod malta_bank;
#[path = "vendor/butteraugli/mask.rs"]
mod mask;
#[path = "vendor/butteraugli/opsin.rs"]
#[allow(clippy::excessive_precision, clippy::needless_range_loop)]
mod opsin;
#[path = "vendor/butteraugli/psycho.rs"]
#[allow(clippy::excessive_precision, clippy::needless_range_loop)]
mod shared_psycho;
#[cfg(any(not(feature = "compact"), feature = "physical"))]
use shared_psycho as psycho;
#[cfg(all(feature = "compact", not(feature = "physical")))]
#[path = "compact_psycho.rs"]
mod psycho;

mod params;
use params::{ButteraugliError, ButteraugliParams};
use std::error::Error;

mod ingress;

// Same p/2p/4p aggregation as butteraugli/src/lib.rs::pnorm_slice. Iterate
// logical rows because this experiment's ImageF can contain padded storage.
fn pnorm(map: &image::ImageF, p: f64) -> f64 {
    let mut sums = [0.0f64; 3];
    for y in 0..map.height() {
        for &value in map.row(y) {
            let mut acc = f64::from(value).powf(p);
            sums[0] += acc;
            acc *= acc;
            sums[1] += acc;
            acc *= acc;
            sums[2] += acc;
        }
    }
    let inv = 1.0 / (map.width() * map.height()) as f64;
    sums.iter()
        .enumerate()
        .map(|(i, &s)| (inv * s).powf(1.0 / (p * f64::from(1u32 << i))))
        .sum::<f64>()
        / 3.0
}

#[cfg(feature = "bounded")]
mod bounded_diff;
#[cfg(feature = "simd-opsin")]
mod opsin_rows;
#[cfg(any(feature = "pooled", feature = "perceptual"))]
mod paired_pool;
#[cfg(feature = "perceptual")]
mod perceptual_pool;
#[cfg(feature = "refined")]
mod refined;
#[cfg(feature = "stream-blur")]
mod stream_blur;
mod strips;
#[cfg(feature = "tiles")]
mod tiles;

mod rdo;
#[cfg(feature = "row-psycho")]
mod row_psycho;
pub use rdo::*;
#[cfg(feature = "zenpsy")]
pub mod zenpsy;
