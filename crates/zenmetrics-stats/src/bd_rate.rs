//! Bjøntegaard Delta rate (`BD-rate`) and quality (`BD-quality`) with
//! Fritsch–Carlson monotone piecewise cubic Hermite interpolation (`PCHIP`,
//! matching MPEG/JVET JCTVC-B110 and `scipy.interpolate.PchipInterpolator`),
//! exact analytical segment integration, and source-clustered Student 95% CIs.
//!
//! Convention:
//! - Negative `bd_rate_pct` means `test` uses **fewer bits** than `reference`
//!   at equal quality (better compression).
//! - Positive `bd_quality` means `test` achieves **higher quality** (or lower
//!   distortion when [`QualityDirection::LowerIsBetter`]) at equal bitrate.

use crate::multiple::holm;
use crate::resample::{BootstrapConfig, Design, Interval, cluster_bootstrap};

/// Polarity of the quality metric on an RD curve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QualityDirection {
    /// Higher values mean better visual quality (e.g. SSIMULACRA2, CVVDP, Zensim, PSNR).
    HigherIsBetter,
    /// Lower values mean better visual quality (e.g. Butteraugli, JND distance, DSSIM).
    LowerIsBetter,
}

/// Interpolation model used for RD curve integration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum BdMethod {
    /// Monotone piecewise cubic Hermite interpolation (Fritsch–Carlson PCHIP,
    /// JCTVC-B110 standard; avoids polynomial overshoot).
    #[default]
    Pchip,
    /// Classic Bjøntegaard (2001) degree-3 polynomial least-squares fit.
    CubicPoly,
}

/// One operating point on a rate–distortion curve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RdPoint {
    /// Bitrate, bytes, or bits-per-pixel (must be finite and strictly positive).
    pub rate: f64,
    /// Metric score or distortion (must be finite).
    pub quality: f64,
}

impl RdPoint {
    /// Construct an operating point `(rate, quality)`.
    pub const fn new(rate: f64, quality: f64) -> Self {
        Self { rate, quality }
    }
}

/// Why a BD-rate or BD-quality computation could not proceed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BdError {
    /// Fewer than 2 valid operating points (or fewer than 4 for `CubicPoly`).
    TooFewPoints,
    /// Non-finite rate or quality encountered.
    NonFinite,
    /// Rate `<= 0.0` (logarithm undefined).
    NonPositiveRate,
    /// Two points share identical x-coordinates or quality decreases with rate.
    NonMonotonic,
    /// Reference and test curves do not overlap over a positive interval.
    InsufficientOverlap,
}

impl core::fmt::Display for BdError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::TooFewPoints => f.write_str("too few RD operating points"),
            Self::NonFinite => f.write_str("non-finite rate or quality"),
            Self::NonPositiveRate => f.write_str("rate must be strictly positive"),
            Self::NonMonotonic => f.write_str("RD curve is not strictly monotonic"),
            Self::InsufficientOverlap => f.write_str("curves have insufficient overlap"),
        }
    }
}

impl std::error::Error for BdError {}

/// Result of one curve-to-curve BD-rate calculation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BdRateResult {
    /// Percentage rate change: `100 * (exp(avg_log_diff) - 1)`. Negative = savings.
    pub bd_rate_pct: f64,
    /// Average `ln(rate_test) - ln(rate_ref)` over `[overlap_lo, overlap_hi]`.
    pub avg_log_diff: f64,
    /// Lower quality bound of integration (in oriented higher-is-better units).
    pub overlap_lo: f64,
    /// Upper quality bound of integration (in oriented higher-is-better units).
    pub overlap_hi: f64,
    /// Fraction of the reference quality span covered by the overlap (`0..=1`).
    pub ref_overlap_fraction: f64,
    /// Number of reference points inside `[overlap_lo, overlap_hi]`.
    pub ref_points_in_overlap: usize,
    /// Number of test points inside `[overlap_lo, overlap_hi]`.
    pub test_points_in_overlap: usize,
}

/// Result of one curve-to-curve BD-quality calculation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct BdQualityResult {
    /// Average quality improvement of `test` over `reference` in native quality units
    /// (positive = better quality for both `HigherIsBetter` and `LowerIsBetter`).
    pub bd_quality: f64,
    /// Lower `ln(rate)` integration bound.
    pub overlap_log_rate_lo: f64,
    /// Upper `ln(rate)` integration bound.
    pub overlap_log_rate_hi: f64,
}

/// Source-clustered summary of per-source BD-rates across a corpus.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct BdRatePanel {
    /// Total source pairs supplied.
    pub n_sources_total: usize,
    /// Sources with a valid finite BD-rate.
    pub n_sources_valid: usize,
    /// Count of sources rejected for non-monotonicity.
    pub n_non_monotonic: usize,
    /// Count of sources rejected for insufficient overlap.
    pub n_insufficient_overlap: usize,
    /// Unweighted mean BD-rate (%) across valid sources.
    pub mean_bd_rate_pct: f64,
    /// Median BD-rate (%) across valid sources.
    pub median_bd_rate_pct: f64,
    /// Interquartile range `(p25, p75)` of per-source BD-rate (%).
    pub iqr_bd_rate_pct: (f64, f64),
    /// Per-source BD-rate (%) in input order (`NaN` for invalid sources).
    pub per_source_bd_rate_pct: Vec<f64>,
    /// Source-clustered bootstrap interval of `mean_bd_rate_pct`.
    pub interval: Interval,
    /// Small-G Student interval `(lo, hi)` at `boot.level`, if `n_sources_valid >= 2`.
    pub student_ci: Option<(f64, f64)>,
}

/// One arm in a multi-arm Holm-adjusted BD-rate comparison.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct ArmBdRateSummary {
    /// Caller-supplied arm identifier.
    pub arm: String,
    /// Source-clustered BD-rate panel for this arm against baseline.
    pub panel: BdRatePanel,
    /// Holm step-down adjusted two-sided `p_zero` across all compared arms.
    pub holm_p_zero: f64,
}

fn orient_quality(q: f64, dir: QualityDirection) -> f64 {
    match dir {
        QualityDirection::HigherIsBetter => q,
        QualityDirection::LowerIsBetter => -q,
    }
}

/// Validate and sort RD points by `(x, y)` ascending, checking strict monotonicity in `x`.
fn prepare_xy(
    curve: &[RdPoint],
    dir: QualityDirection,
    x_is_quality: bool,
    min_points: usize,
) -> Result<(Vec<f64>, Vec<f64>), BdError> {
    if curve.len() < min_points {
        return Err(BdError::TooFewPoints);
    }
    let mut pairs = Vec::with_capacity(curve.len());
    for pt in curve {
        if !(pt.rate.is_finite() && pt.quality.is_finite()) {
            return Err(BdError::NonFinite);
        }
        if pt.rate <= 0.0 {
            return Err(BdError::NonPositiveRate);
        }
        let lr = pt.rate.ln();
        let q = orient_quality(pt.quality, dir);
        if x_is_quality {
            pairs.push((q, lr));
        } else {
            pairs.push((lr, q));
        }
    }
    // Sort by rate ascending first to verify RD monotonicity before re-checking x.
    if x_is_quality {
        pairs.sort_by(|a, b| a.1.total_cmp(&b.1));
    } else {
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    }
    for w in pairs.windows(2) {
        if w[1].0 <= w[0].0 || w[1].1 <= w[0].1 {
            return Err(BdError::NonMonotonic);
        }
    }
    let xs = pairs.iter().map(|&(x, _)| x).collect();
    let ys = pairs.iter().map(|&(_, y)| y).collect();
    Ok((xs, ys))
}

/// Fritsch–Carlson PCHIP slopes matching `scipy.interpolate.PchipInterpolator`.
fn pchip_slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let n = x.len();
    debug_assert!(n >= 2 && n == y.len());
    if n == 2 {
        let s = (y[1] - y[0]) / (x[1] - x[0]);
        return vec![s, s];
    }
    let mut h = Vec::with_capacity(n - 1);
    let mut delta = Vec::with_capacity(n - 1);
    for i in 0..n - 1 {
        let hi = x[i + 1] - x[i];
        h.push(hi);
        delta.push((y[i + 1] - y[i]) / hi);
    }
    let mut d = vec![0.0f64; n];
    // Interior points: weighted harmonic mean when adjacent slopes share sign.
    for k in 1..n - 1 {
        if delta[k - 1] == 0.0 || delta[k] == 0.0 || delta[k - 1].signum() != delta[k].signum() {
            d[k] = 0.0;
        } else {
            let w1 = 2.0 * h[k] + h[k - 1];
            let w2 = h[k] + 2.0 * h[k - 1];
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k]);
        }
    }
    // Endpoints: non-centered three-point formula with shape-preserving clamp (SciPy `_edge_case`).
    d[0] = pchip_edge_slope(h[0], h[1], delta[0], delta[1]);
    d[n - 1] = pchip_edge_slope(h[n - 2], h[n - 3], delta[n - 2], delta[n - 3]);
    d
}

fn pchip_edge_slope(h0: f64, h1: f64, m0: f64, m1: f64) -> f64 {
    let mut d = ((2.0 * h0 + h1) * m0 - h0 * m1) / (h0 + h1);
    if d.signum() != m0.signum() {
        d = 0.0;
    } else if m0.signum() != m1.signum() && d.abs() > 3.0 * m0.abs() {
        d = 3.0 * m0;
    }
    d
}

/// Exact analytical definite integral of the PCHIP interpolant over `[lo, hi]`.
fn integrate_pchip(x: &[f64], y: &[f64], lo: f64, hi: f64) -> f64 {
    let d = pchip_slopes(x, y);
    let mut total = 0.0f64;
    for i in 0..x.len() - 1 {
        let seg_lo = lo.max(x[i]);
        let seg_hi = hi.min(x[i + 1]);
        if seg_hi <= seg_lo {
            continue;
        }
        let h = x[i + 1] - x[i];
        let dy = (y[i + 1] - y[i]) / h;
        // Cubic in local coordinate t = u - x[i]:
        // p(t) = c0 + c1*t + c2*t^2 + c3*t^3
        let c0 = y[i];
        let c1 = d[i];
        let c2 = (3.0 * dy - 2.0 * d[i] - d[i + 1]) / h;
        let c3 = (d[i] + d[i + 1] - 2.0 * dy) / (h * h);
        let a = seg_lo - x[i];
        let b = seg_hi - x[i];
        let antideriv = |t: f64| {
            let t2 = t * t;
            c0 * t + 0.5 * c1 * t2 + (c2 / 3.0) * t2 * t + 0.25 * c3 * t2 * t2
        };
        total += antideriv(b) - antideriv(a);
    }
    total
}

/// Degree-3 least-squares polynomial fit `p(x) = a0 + a1*x + a2*x^2 + a3*x^3`
/// evaluated in centered/scaled coordinates for numerical stability, integrated over `[lo, hi]`.
fn integrate_cubic_poly(x: &[f64], y: &[f64], lo: f64, hi: f64) -> Result<f64, BdError> {
    let n = x.len();
    if n < 4 {
        return Err(BdError::TooFewPoints);
    }
    let x_mid = 0.5 * (x[0] + x[n - 1]);
    let x_half = (0.5 * (x[n - 1] - x[0])).max(1e-12);
    let mut ata = [[0.0f64; 4]; 4];
    let mut aty = [0.0f64; 4];
    for (&xi, &yi) in x.iter().zip(y) {
        let u = (xi - x_mid) / x_half;
        let p = [1.0, u, u * u, u * u * u];
        for r in 0..4 {
            aty[r] += p[r] * yi;
            for c in 0..4 {
                ata[r][c] += p[r] * p[c];
            }
        }
    }
    let coeffs = solve_4x4(ata, aty).ok_or(BdError::NonMonotonic)?;
    let ua = (lo - x_mid) / x_half;
    let ub = (hi - x_mid) / x_half;
    let antideriv = |u: f64| {
        let u2 = u * u;
        coeffs[0] * u
            + 0.5 * coeffs[1] * u2
            + (coeffs[2] / 3.0) * u2 * u
            + 0.25 * coeffs[3] * u2 * u2
    };
    Ok((antideriv(ub) - antideriv(ua)) * x_half)
}

fn solve_4x4(mut a: [[f64; 4]; 4], mut b: [f64; 4]) -> Option<[f64; 4]> {
    for col in 0..4 {
        let mut pivot = col;
        let mut max_val = a[col][col].abs();
        for row in col + 1..4 {
            let v = a[row][col].abs();
            if v > max_val {
                max_val = v;
                pivot = row;
            }
        }
        if max_val < 1e-15 {
            return None;
        }
        if pivot != col {
            a.swap(col, pivot);
            b.swap(col, pivot);
        }
        let diag = a[col][col];
        for row in col + 1..4 {
            let f = a[row][col] / diag;
            a[row][col] = 0.0;
            for k in col + 1..4 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f64; 4];
    for row in (0..4).rev() {
        let mut sum = b[row];
        for k in row + 1..4 {
            sum -= a[row][k] * x[k];
        }
        x[row] = sum / a[row][row];
    }
    x.iter().all(|v| v.is_finite()).then_some(x)
}

/// Compute Bjøntegaard Delta rate (`BD-rate`, %) of `test` relative to `reference`.
///
/// Negative values mean `test` saves bitrate at identical quality.
pub fn bd_rate(
    reference: &[RdPoint],
    test: &[RdPoint],
    direction: QualityDirection,
    method: BdMethod,
) -> Result<BdRateResult, BdError> {
    let min_pts = match method {
        BdMethod::Pchip => 2,
        BdMethod::CubicPoly => 4,
    };
    let (rq, rlr) = prepare_xy(reference, direction, true, min_pts)?;
    let (tq, tlr) = prepare_xy(test, direction, true, min_pts)?;

    let lo = rq[0].max(tq[0]);
    let hi = rq[rq.len() - 1].min(tq[tq.len() - 1]);
    if hi <= lo {
        return Err(BdError::InsufficientOverlap);
    }

    let (int_ref, int_test) = match method {
        BdMethod::Pchip => (
            integrate_pchip(&rq, &rlr, lo, hi),
            integrate_pchip(&tq, &tlr, lo, hi),
        ),
        BdMethod::CubicPoly => (
            integrate_cubic_poly(&rq, &rlr, lo, hi)?,
            integrate_cubic_poly(&tq, &tlr, lo, hi)?,
        ),
    };
    let avg_log_diff = (int_test - int_ref) / (hi - lo);
    let bd_rate_pct = 100.0 * (avg_log_diff.exp() - 1.0);
    if !bd_rate_pct.is_finite() {
        return Err(BdError::NonFinite);
    }

    let ref_span = (rq[rq.len() - 1] - rq[0]).max(1e-12);
    let ref_in = rq.iter().filter(|&&q| q >= lo && q <= hi).count();
    let test_in = tq.iter().filter(|&&q| q >= lo && q <= hi).count();
    Ok(BdRateResult {
        bd_rate_pct,
        avg_log_diff,
        overlap_lo: lo,
        overlap_hi: hi,
        ref_overlap_fraction: ((hi - lo) / ref_span).clamp(0.0, 1.0),
        ref_points_in_overlap: ref_in,
        test_points_in_overlap: test_in,
    })
}

/// Compute Bjøntegaard Delta quality (`BD-quality`) of `test` relative to `reference`
/// over the overlapping `ln(rate)` range. Positive = better quality for `test`.
pub fn bd_quality(
    reference: &[RdPoint],
    test: &[RdPoint],
    direction: QualityDirection,
    method: BdMethod,
) -> Result<BdQualityResult, BdError> {
    let min_pts = match method {
        BdMethod::Pchip => 2,
        BdMethod::CubicPoly => 4,
    };
    let (rlr, rq) = prepare_xy(reference, direction, false, min_pts)?;
    let (tlr, tq) = prepare_xy(test, direction, false, min_pts)?;

    let lo = rlr[0].max(tlr[0]);
    let hi = rlr[rlr.len() - 1].min(tlr[tlr.len() - 1]);
    if hi <= lo {
        return Err(BdError::InsufficientOverlap);
    }

    let (int_ref, int_test) = match method {
        BdMethod::Pchip => (
            integrate_pchip(&rlr, &rq, lo, hi),
            integrate_pchip(&tlr, &tq, lo, hi),
        ),
        BdMethod::CubicPoly => (
            integrate_cubic_poly(&rlr, &rq, lo, hi)?,
            integrate_cubic_poly(&tlr, &tq, lo, hi)?,
        ),
    };
    let delta = (int_test - int_ref) / (hi - lo);
    if !delta.is_finite() {
        return Err(BdError::NonFinite);
    }
    Ok(BdQualityResult {
        bd_quality: delta,
        overlap_log_rate_lo: lo,
        overlap_log_rate_hi: hi,
    })
}

fn quantile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Source-clustered BD-rate summary across a corpus of `(reference_curve, test_curve)` pairs.
pub fn bd_rate_panel(
    sources: &[(&[RdPoint], &[RdPoint])],
    direction: QualityDirection,
    method: BdMethod,
    boot: BootstrapConfig,
) -> BdRatePanel {
    let mut per_source = Vec::with_capacity(sources.len());
    let mut valid = Vec::new();
    let mut n_non_monotonic = 0usize;
    let mut n_insufficient_overlap = 0usize;

    for &(r, t) in sources {
        match bd_rate(r, t, direction, method) {
            Ok(res) => {
                per_source.push(res.bd_rate_pct);
                valid.push(res.bd_rate_pct);
            }
            Err(BdError::NonMonotonic) => {
                n_non_monotonic += 1;
                per_source.push(f64::NAN);
            }
            Err(BdError::InsufficientOverlap) => {
                n_insufficient_overlap += 1;
                per_source.push(f64::NAN);
            }
            Err(_) => {
                per_source.push(f64::NAN);
            }
        }
    }

    let n_valid = valid.len();
    if n_valid == 0 {
        let nan_iv = Interval {
            estimate: f64::NAN,
            lo: f64::NAN,
            hi: f64::NAN,
            se: f64::NAN,
            n_finite: 0,
            p_zero: f64::NAN,
            p_nonpositive: f64::NAN,
        };
        return BdRatePanel {
            n_sources_total: sources.len(),
            n_sources_valid: 0,
            n_non_monotonic,
            n_insufficient_overlap,
            mean_bd_rate_pct: f64::NAN,
            median_bd_rate_pct: f64::NAN,
            iqr_bd_rate_pct: (f64::NAN, f64::NAN),
            per_source_bd_rate_pct: per_source,
            interval: nan_iv,
            student_ci: None,
        };
    }

    let mean = valid.iter().sum::<f64>() / n_valid as f64;
    let mut sorted = valid.clone();
    sorted.sort_by(f64::total_cmp);
    let median = quantile_sorted(&sorted, 0.5);
    let iqr = (
        quantile_sorted(&sorted, 0.25),
        quantile_sorted(&sorted, 0.75),
    );

    let source_ids: Vec<u32> = (0..n_valid as u32).collect();
    let design = Design::OneWay(&source_ids);
    let interval = cluster_bootstrap(n_valid, &design, &boot, |draw| {
        let w = draw.row_weights();
        let mut sum = 0.0f64;
        let mut wtot = 0.0f64;
        for (&v, &wi) in valid.iter().zip(w) {
            if wi > 0.0 {
                sum += v * wi;
                wtot += wi;
            }
        }
        vec![if wtot > 0.0 { sum / wtot } else { f64::NAN }]
    })
    .ok()
    .and_then(|mut v| v.pop())
    .unwrap_or(Interval {
        estimate: mean,
        lo: mean,
        hi: mean,
        se: f64::NAN,
        n_finite: 0,
        p_zero: f64::NAN,
        p_nonpositive: f64::NAN,
    });
    let student_ci = interval.student(n_valid, boot.level);

    BdRatePanel {
        n_sources_total: sources.len(),
        n_sources_valid: n_valid,
        n_non_monotonic,
        n_insufficient_overlap,
        mean_bd_rate_pct: mean,
        median_bd_rate_pct: median,
        iqr_bd_rate_pct: iqr,
        per_source_bd_rate_pct: per_source,
        interval,
        student_ci,
    }
}

/// Compare multiple encoder arms against a shared baseline with Holm family-wise control.
pub fn compare_arms_bd_rate(
    arms: &[(&str, &[(&[RdPoint], &[RdPoint])])],
    direction: QualityDirection,
    method: BdMethod,
    boot: BootstrapConfig,
) -> Vec<ArmBdRateSummary> {
    let panels: Vec<(&str, BdRatePanel)> = arms
        .iter()
        .map(|&(name, pairs)| (name, bd_rate_panel(pairs, direction, method, boot)))
        .collect();
    let raw_p: Vec<f64> = panels.iter().map(|(_, p)| p.interval.p_zero).collect();
    let adj_p = holm(&raw_p);
    panels
        .into_iter()
        .zip(adj_p)
        .map(|((name, panel), holm_p_zero)| ArmBdRateSummary {
            arm: name.to_string(),
            panel,
            holm_p_zero,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_constant_rate_scaling_matches_closed_form() {
        // Test uses 0.90x the bitrate of reference at every quality → exact -10.0% BD-rate.
        let r = [
            RdPoint::new(100.0, 50.0),
            RdPoint::new(200.0, 65.0),
            RdPoint::new(400.0, 78.0),
            RdPoint::new(800.0, 88.0),
            RdPoint::new(1600.0, 94.0),
        ];
        let t: Vec<RdPoint> = r
            .iter()
            .map(|p| RdPoint::new(p.rate * 0.90, p.quality))
            .collect();
        for method in [BdMethod::Pchip, BdMethod::CubicPoly] {
            let res = bd_rate(&r, &t, QualityDirection::HigherIsBetter, method).unwrap();
            assert!(
                (res.bd_rate_pct - (-10.0)).abs() < 1e-10,
                "{method:?}: got {}",
                res.bd_rate_pct
            );
        }
    }

    #[test]
    fn lower_is_better_distance_metric_matches_higher_is_better() {
        // Butteraugli-like distance: lower = better quality as bitrate increases.
        let r = [
            RdPoint::new(100.0, 4.0),
            RdPoint::new(200.0, 2.5),
            RdPoint::new(400.0, 1.5),
            RdPoint::new(800.0, 0.9),
        ];
        let t: Vec<RdPoint> = r
            .iter()
            .map(|p| RdPoint::new(p.rate * 1.15, p.quality))
            .collect();
        let res = bd_rate(&r, &t, QualityDirection::LowerIsBetter, BdMethod::Pchip).unwrap();
        assert!(
            (res.bd_rate_pct - 15.0).abs() < 1e-10,
            "got {}",
            res.bd_rate_pct
        );
    }

    #[test]
    fn bd_quality_exact_constant_shift() {
        let r = [
            RdPoint::new(100.0, 60.0),
            RdPoint::new(250.0, 72.0),
            RdPoint::new(600.0, 83.0),
            RdPoint::new(1500.0, 91.0),
        ];
        let t: Vec<RdPoint> = r
            .iter()
            .map(|p| RdPoint::new(p.rate, p.quality + 2.5))
            .collect();
        let res = bd_quality(&r, &t, QualityDirection::HigherIsBetter, BdMethod::Pchip).unwrap();
        assert!(
            (res.bd_quality - 2.5).abs() < 1e-11,
            "got {}",
            res.bd_quality
        );
    }

    #[test]
    fn rejects_non_monotonic_and_disjoint_curves() {
        let non_mono = [
            RdPoint::new(100.0, 70.0),
            RdPoint::new(200.0, 65.0),
            RdPoint::new(400.0, 80.0),
        ];
        let good = [
            RdPoint::new(100.0, 60.0),
            RdPoint::new(200.0, 75.0),
            RdPoint::new(400.0, 88.0),
        ];
        assert_eq!(
            bd_rate(
                &non_mono,
                &good,
                QualityDirection::HigherIsBetter,
                BdMethod::Pchip
            ),
            Err(BdError::NonMonotonic)
        );
        let disjoint = [
            RdPoint::new(100.0, 90.0),
            RdPoint::new(200.0, 95.0),
            RdPoint::new(400.0, 99.0),
        ];
        assert_eq!(
            bd_rate(
                &good,
                &disjoint,
                QualityDirection::HigherIsBetter,
                BdMethod::Pchip
            ),
            Err(BdError::InsufficientOverlap)
        );
    }

    #[test]
    fn panel_and_holm_arm_comparison() {
        let base_curves: Vec<Vec<RdPoint>> = (0..12)
            .map(|s| {
                let off = s as f64 * 0.5;
                vec![
                    RdPoint::new(100.0, 50.0 + off),
                    RdPoint::new(220.0, 68.0 + off),
                    RdPoint::new(500.0, 82.0 + off),
                    RdPoint::new(1100.0, 91.0 + off),
                ]
            })
            .collect();
        let arm_good: Vec<Vec<RdPoint>> = base_curves
            .iter()
            .enumerate()
            .map(|(s, c)| {
                let scale = 0.94 + (s as f64 - 5.5) * 0.002;
                c.iter()
                    .map(|p| RdPoint::new(p.rate * scale, p.quality))
                    .collect()
            })
            .collect();
        let arm_flat: Vec<Vec<RdPoint>> = base_curves
            .iter()
            .enumerate()
            .map(|(s, c)| {
                let scale = 1.0 + if s % 2 == 0 { 0.005 } else { -0.005 };
                c.iter()
                    .map(|p| RdPoint::new(p.rate * scale, p.quality))
                    .collect()
            })
            .collect();
        let pairs_good: Vec<(&[RdPoint], &[RdPoint])> = base_curves
            .iter()
            .zip(&arm_good)
            .map(|(r, t)| (r.as_slice(), t.as_slice()))
            .collect();
        let pairs_flat: Vec<(&[RdPoint], &[RdPoint])> = base_curves
            .iter()
            .zip(&arm_flat)
            .map(|(r, t)| (r.as_slice(), t.as_slice()))
            .collect();
        let boot = BootstrapConfig {
            resamples: 500,
            seed: 42,
            level: 0.95,
        };
        let cmp = compare_arms_bd_rate(
            &[("good", &pairs_good), ("flat", &pairs_flat)],
            QualityDirection::HigherIsBetter,
            BdMethod::Pchip,
            boot,
        );
        assert_eq!(cmp.len(), 2);
        assert!(cmp[0].panel.mean_bd_rate_pct < -5.0);
        assert!(
            cmp[0].holm_p_zero < 0.02,
            "good arm should be significant: {}",
            cmp[0].holm_p_zero
        );
        assert!(
            cmp[1].holm_p_zero > 0.2,
            "flat arm should not be significant: {}",
            cmp[1].holm_p_zero
        );
    }

    #[test]
    fn matches_scipy_pchip_interpolator_oracle() {
        // Independent oracle computed via scipy.interpolate.PchipInterpolator.integrate.
        let r0 = [
            RdPoint::new(120.0, 42.1),
            RdPoint::new(260.0, 58.7),
            RdPoint::new(590.0, 74.3),
            RdPoint::new(1320.0, 86.2),
            RdPoint::new(2800.0, 93.4),
        ];
        let t0 = [
            RdPoint::new(110.0, 43.0),
            RdPoint::new(240.0, 60.2),
            RdPoint::new(510.0, 75.8),
            RdPoint::new(1180.0, 87.5),
            RdPoint::new(2550.0, 94.1),
        ];
        let res0 = bd_rate(&r0, &t0, QualityDirection::HigherIsBetter, BdMethod::Pchip).unwrap();
        assert!(
            (res0.bd_rate_pct - (-16.952659806137703)).abs() < 1e-11,
            "case 0 mismatch: {}",
            res0.bd_rate_pct
        );

        let r1 = [
            RdPoint::new(50.0, 28.4),
            RdPoint::new(140.0, 33.1),
            RdPoint::new(410.0, 37.9),
            RdPoint::new(980.0, 41.2),
        ];
        let t1 = [
            RdPoint::new(55.0, 29.1),
            RdPoint::new(160.0, 34.4),
            RdPoint::new(470.0, 39.2),
            RdPoint::new(1100.0, 42.5),
        ];
        let res1 = bd_rate(&r1, &t1, QualityDirection::HigherIsBetter, BdMethod::Pchip).unwrap();
        assert!(
            (res1.bd_rate_pct - (-13.897592642727229)).abs() < 1e-11,
            "case 1 mismatch: {}",
            res1.bd_rate_pct
        );
    }
}
