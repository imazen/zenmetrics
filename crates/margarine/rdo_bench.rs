//! Bounded, reproducible release experiment; zenbench measures actual elapsed time.
#![forbid(unsafe_code)]
#![allow(dead_code, deprecated)]
#![allow(clippy::manual_midpoint, clippy::chunks_exact_to_as_chunks)]
include!("kernel.rs");
use margarine::{
    JxlInput, MapRequest, MargarineRef, MargarineScratch, Norms, Planes, RdoConfig, XybMode,
};
use std::{io::Write, sync::Arc, time::Duration};
struct Fixture {
    rgb: Vec<u8>,
    linear: [Vec<f32>; 3],
    xyb: [Vec<f32>; 3],
    w: usize,
    h: usize,
}
impl Fixture {
    fn new(w: usize, h: usize, textured: bool, distortion: i32) -> Self {
        let mut rgb = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let hash = (x as u32).wrapping_mul(0x85ebca6b)
                        ^ (y as u32).wrapping_mul(0xc2b2ae35)
                        ^ (c as u32 * 193);
                    let hash = hash.wrapping_mul(hash ^ 0x27d4eb2d);
                    let v = if textured {
                        (hash >> 24) as i32
                    } else {
                        ((x * 193 / (w - 1) + y * 127 / (h - 1) + c * 29) % 256) as i32
                    };
                    let noise = (((hash >> 11) % 7) as i32 - 3) * distortion / 3;
                    rgb.push((v + noise).clamp(0, 255) as u8);
                }
            }
        }
        let linear: [Vec<f32>; 3] = std::array::from_fn(|c| {
            rgb.as_chunks::<3>()
                .0
                .iter()
                .map(|p| opsin::srgb_to_linear(p[c]))
                .collect()
        });
        let mut xyb: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(w * h));
        let bias = 0.003_793_073_3f32;
        let root = bias.cbrt();
        for ((r, g), b) in linear[0].iter().zip(&linear[1]).zip(&linear[2]) {
            let [r, g, b] = [*r, *g, *b];
            let l = (0.30 * r + 0.622 * g + 0.078 * b + bias).cbrt() - root;
            let m = (0.23 * r + 0.692 * g + 0.078 * b + bias).cbrt() - root;
            let s = (0.24342269 * r + 0.20476745 * g + 0.55180986 * b + bias).cbrt() - root;
            xyb[0].push((l - m) * 0.5);
            xyb[1].push((l + m) * 0.5);
            xyb[2].push(s);
        }
        Self {
            rgb,
            linear,
            xyb,
            w,
            h,
        }
    }
    fn source(&self, mode: usize) -> JxlInput<'_> {
        let p = if mode == 0 { &self.linear } else { &self.xyb };
        let p = Planes::new(p.each_ref().map(Vec::as_slice), self.w, self.h, [self.w; 3]).unwrap();
        if mode == 0 {
            JxlInput::jxlrgb(p)
        } else {
            JxlInput::jxl_xyb(
                p,
                255.0,
                80.0,
                if mode == 1 {
                    XybMode::Exact
                } else {
                    XybMode::ExperimentalLocal
                },
            )
            .unwrap()
        }
    }
}
fn canonical(a: &Fixture, b: &Fixture) -> Norms {
    let a = ingress::EncodedRows::new(ingress::Samples::U8(&a.rgb), a.w, a.h, a.w * 3, 3).unwrap();
    let b = ingress::EncodedRows::new(ingress::Samples::U8(&b.rgb), b.w, b.h, b.w * 3, 3).unwrap();
    let out =
        row_psycho::compute_geometry(&a, &b, 128, 512, &ButteraugliParams::default()).unwrap();
    let map = out.diffmap.as_ref().unwrap();
    Norms {
        max: out.score,
        p1: pnorm(map, 1.0),
        p2: pnorm(map, 2.0),
        p3: out.pnorm_3,
        p6: pnorm(map, 6.0),
    }
}
fn fields(n: Norms) -> [f64; 5] {
    [n.max, n.p1, n.p2, n.p3, n.p6]
}
fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let ma = a.iter().sum::<f64>() / a.len() as f64;
    let mb = b.iter().sum::<f64>() / b.len() as f64;
    let covariance = a
        .iter()
        .zip(b)
        .map(|(a, b)| (a - ma) * (b - mb))
        .sum::<f64>();
    covariance
        / (a.iter().map(|a| (a - ma).powi(2)).sum::<f64>()
            * b.iter().map(|b| (b - mb).powi(2)).sum::<f64>())
        .sqrt()
}
fn main() -> Result<(), Box<dyn Error>> {
    let out = std::env::args()
        .nth(1)
        .ok_or("usage: margarine-jxl-bench NEW_OUTPUT_DIRECTORY")?;
    std::fs::create_dir(&out)?;
    let mut timing = std::fs::File::create_new(format!("{out}/timing.csv"))?;
    let mut accuracy = std::fs::File::create_new(format!("{out}/accuracy.csv"))?;
    let mut samples = std::fs::File::create_new(format!("{out}/scores.csv"))?;
    writeln!(
        timing,
        "fixture,width,height,method,rounds,mean_ns,median_ns,ms_per_mp"
    )?;
    writeln!(
        accuracy,
        "fixture,width,height,method,norm,pairs,pearson,max_abs_error"
    )?;
    writeln!(
        samples,
        "fixture,width,height,distortion,method,max,p1,p2,p3,p6"
    )?;
    for (w, h) in [(64, 64), (256, 256), (1031, 769)] {
        for textured in [false, true] {
            let label = if textured { "textured" } else { "synthetic" };
            eprintln!("JXL-RDO: {label} {w}x{h}");
            let reference = Arc::new(Fixture::new(w, h, textured, 0));
            let warm: Vec<_> = (0..3)
                .map(|mode| {
                    Arc::new(
                        MargarineRef::new(reference.source(mode), RdoConfig::default()).unwrap(),
                    )
                })
                .collect();
            let mut all: [Vec<[f64; 5]>; 4] = std::array::from_fn(|_| Vec::new());
            for d in [1, 2, 4, 8, 16, 32] {
                let candidate = Fixture::new(w, h, textured, d);
                let n = fields(canonical(&reference, &candidate));
                all[0].push(n);
                writeln!(
                    samples,
                    "{label},{w},{h},{d},canonical,{},{},{},{},{}",
                    n[0], n[1], n[2], n[3], n[4]
                )?;
                for mode in 0..3 {
                    let n = fields(
                        warm[mode]
                            .compare(
                                candidate.source(mode),
                                &mut MargarineScratch::default(),
                                MapRequest::None,
                            )
                            .unwrap()
                            .norms,
                    );
                    all[mode + 1].push(n);
                    writeln!(
                        samples,
                        "{label},{w},{h},{d},{},{},{},{},{},{}",
                        ["jxlrgb", "cube+A", "cheap-local"][mode],
                        n[0],
                        n[1],
                        n[2],
                        n[3],
                        n[4]
                    )?;
                }
            }
            for mode in 0..3 {
                for (c, key) in ["max", "p1", "p2", "p3", "p6"].iter().enumerate() {
                    let a: Vec<_> = all[0].iter().map(|v| v[c]).collect();
                    let b: Vec<_> = all[mode + 1].iter().map(|v| v[c]).collect();
                    let error = a
                        .iter()
                        .zip(&b)
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    writeln!(
                        accuracy,
                        "{label},{w},{h},{},{key},6,{:.12},{error:.12}",
                        ["jxlrgb", "cube+A", "cheap-local"][mode],
                        pearson(&a, &b)
                    )?;
                }
            }
            let candidate = Arc::new(Fixture::new(w, h, textured, 8));
            let result = zenbench::run(|suite| {
                suite.group(format!("{label}-{w}x{h}"), |g| {
                    g.config()
                        .max_rounds(9)
                        .min_rounds(9)
                        .auto_rounds(false)
                        .warmup_time(Duration::from_millis(50))
                        .max_time(Duration::from_secs(30));
                    g.config().min_iterations = 1;
                    g.config().max_iterations = 1;
                    let a = reference.clone();
                    let b = candidate.clone();
                    g.bench("canonical", move |bencher| {
                        bencher.iter(|| canonical(&a, &b));
                    });
                    for (mode, warm_reference) in warm.iter().enumerate() {
                        let a = reference.clone();
                        let b = candidate.clone();
                        g.bench(
                            format!("{}-cold", ["jxlrgb", "cube+A", "cheap-local"][mode]),
                            move |bencher| {
                                bencher.iter(|| {
                                    margarine::compare_jxl(
                                        a.source(mode),
                                        b.source(mode),
                                        RdoConfig::default(),
                                        MapRequest::None,
                                    )
                                    .unwrap()
                                });
                            },
                        );
                        let parent = warm_reference.clone();
                        let b = candidate.clone();
                        let mut scratch = MargarineScratch::default();
                        g.bench(
                            format!("{}-warm", ["jxlrgb", "cube+A", "cheap-local"][mode]),
                            move |bencher| {
                                bencher.iter(|| {
                                    parent
                                        .compare(b.source(mode), &mut scratch, MapRequest::None)
                                        .unwrap()
                                });
                            },
                        );
                    }
                });
            });
            for group in result.comparisons {
                for b in group.benchmarks {
                    writeln!(
                        timing,
                        "{label},{w},{h},{},{},{:.3},{:.3},{:.6}",
                        b.name,
                        group.completed_rounds,
                        b.summary.mean,
                        b.summary.median,
                        b.summary.mean / (w * h) as f64
                    )?;
                }
            }
            timing.flush()?;
            accuracy.flush()?;
            samples.flush()?;
        }
    }
    Ok(())
}
