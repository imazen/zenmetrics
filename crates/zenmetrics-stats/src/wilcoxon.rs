//! Paired Wilcoxon signed-rank test on prediction errors or paired metric scores.
//!
//! Matches `scipy.stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")`:
//! - Drops exact zero differences `d_i = x_i - y_i == 0.0`.
//! - Ranks `|d_i|` with average tie ranks (`1..=n`).
//! - Uses exact dynamic-programming tail probability when `n_nonzero <= 25` and no ties
//!   exist; otherwise uses the normal approximation with tie-variance correction
//!   `Σ(t³ - t) / 48` and `0.5` continuity correction.

use crate::panel::{ranks, two_sided_p};

/// Result of a two-sided paired Wilcoxon signed-rank test.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct WilcoxonResult {
    /// Sum of ranks of strictly positive differences (`x_i > y_i`).
    pub w_plus: f64,
    /// Sum of ranks of strictly negative differences (`x_i < y_i`).
    pub w_minus: f64,
    /// Test statistic `min(w_plus, w_minus)`.
    pub statistic: f64,
    /// Standardized z-score (positive when `w_plus > w_minus`; `0.0` if degenerate).
    pub z: f64,
    /// Two-sided p-value in `[0, 1]` (`1.0` when all paired differences are zero).
    pub p_two_sided: f64,
    /// Number of non-zero finite pairs included in the test.
    pub n_nonzero: usize,
    /// Number of exact zero differences excluded (`zero_method="wilcox"`).
    pub n_zeros: usize,
    /// Mean paired difference `mean(x - y)` over finite pairs.
    pub mean_diff: f64,
    /// Median paired difference `median(x - y)` over finite pairs.
    pub median_diff: f64,
    /// Whether the exact DP null distribution was used (`false` = normal approx).
    pub exact: bool,
}

/// Errors returned by [`wilcoxon_signed_rank`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum WilcoxonError {
    /// Input slices have different lengths.
    LengthMismatch { a: usize, b: usize },
    /// No finite paired observations were present.
    Empty,
}

impl core::fmt::Display for WilcoxonError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch { a, b } => write!(f, "length mismatch: {a} vs {b}"),
            Self::Empty => write!(f, "no finite paired observations"),
        }
    }
}

impl std::error::Error for WilcoxonError {}

/// Exact two-sided p-value for `min(W+, W-) <= w_min` under `H0` with `n` untied pairs
/// via subset-sum DP over `{1, 2, ..., n}`.
fn exact_two_sided_p(n: usize, w_min: usize) -> f64 {
    let max_sum = n * (n + 1) / 2;
    let cap = w_min.min(max_sum);
    let mut dp = vec![0u64; cap + 1];
    dp[0] = 1;
    for k in 1..=n {
        for s in (k..=cap).rev() {
            dp[s] += dp[s - k];
        }
    }
    let tail: u64 = dp.iter().sum();
    let total = (1u64 << n) as f64;
    ((2.0 * tail as f64) / total).min(1.0)
}

/// Paired Wilcoxon signed-rank test on `x` vs `y` (tests whether `median(x - y) == 0`).
///
/// For paired error comparison (`abs_err_a` vs `abs_err_b`), a negative `z` / `mean_diff`
/// (`w_plus < w_minus`) indicates `a` has systematically smaller errors than `b`.
pub fn wilcoxon_signed_rank(x: &[f64], y: &[f64]) -> Result<WilcoxonResult, WilcoxonError> {
    if x.len() != y.len() {
        return Err(WilcoxonError::LengthMismatch {
            a: x.len(),
            b: y.len(),
        });
    }
    let mut diffs = Vec::with_capacity(x.len());
    for (&xi, &yi) in x.iter().zip(y) {
        if xi.is_finite() && yi.is_finite() {
            diffs.push(xi - yi);
        }
    }
    if diffs.is_empty() {
        return Err(WilcoxonError::Empty);
    }

    let mean_diff = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let mut sorted_d = diffs.clone();
    sorted_d.sort_by(f64::total_cmp);
    let mid = sorted_d.len() / 2;
    let median_diff = if sorted_d.len() % 2 == 1 {
        sorted_d[mid]
    } else {
        0.5 * (sorted_d[mid - 1] + sorted_d[mid])
    };

    let mut nz_diffs = Vec::with_capacity(diffs.len());
    let mut n_zeros = 0usize;
    for d in diffs {
        if d == 0.0 {
            n_zeros += 1;
        } else {
            nz_diffs.push(d);
        }
    }
    let n = nz_diffs.len();
    if n == 0 {
        return Ok(WilcoxonResult {
            w_plus: 0.0,
            w_minus: 0.0,
            statistic: 0.0,
            z: 0.0,
            p_two_sided: 1.0,
            n_nonzero: 0,
            n_zeros,
            mean_diff,
            median_diff,
            exact: true,
        });
    }

    let abs_d: Vec<f64> = nz_diffs.iter().map(|d| d.abs()).collect();
    // `ranks` returns 0-based average ranks; shift by +1 for 1..=n.
    let r: Vec<f64> = ranks(&abs_d).into_iter().map(|v| v + 1.0).collect();

    let mut w_plus = 0.0;
    let mut w_minus = 0.0;
    for (&d, &rk) in nz_diffs.iter().zip(&r) {
        if d > 0.0 {
            w_plus += rk;
        } else {
            w_minus += rk;
        }
    }
    let statistic = w_plus.min(w_minus);

    // Count ties in |d| for variance tie correction Σ(t³ - t)/48
    let mut abs_sorted = abs_d;
    abs_sorted.sort_by(f64::total_cmp);
    let mut tie_term = 0.0f64;
    let mut has_ties = false;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && abs_sorted[j] == abs_sorted[i] {
            j += 1;
        }
        let t = (j - i) as f64;
        if j - i > 1 {
            has_ties = true;
            tie_term += t * t * t - t;
        }
        i = j;
    }

    let nf = n as f64;
    let mean_w = nf * (nf + 1.0) / 4.0;
    let var_w = (nf * (nf + 1.0) * (2.0 * nf + 1.0) / 24.0) - (tie_term / 48.0);
    let z = if var_w > 0.0 {
        let diff_w = w_plus - mean_w;
        // Continuity correction shrinks magnitude by 0.5 toward 0.
        let cc = (diff_w.abs() - 0.5).max(0.0).copysign(diff_w);
        cc / var_w.sqrt()
    } else {
        0.0
    };

    let (p_two_sided, exact) = if !has_ties && n <= 25 {
        let w_int = statistic.round() as usize;
        (exact_two_sided_p(n, w_int), true)
    } else if var_w > 0.0 {
        (two_sided_p(z), false)
    } else {
        (1.0, false)
    };

    Ok(WilcoxonResult {
        w_plus,
        w_minus,
        statistic,
        z,
        p_two_sided,
        n_nonzero: n,
        n_zeros,
        mean_diff,
        median_diff,
        exact,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_matches_scipy_untied_small_sample() {
        // scipy.stats.wilcoxon([1.2, 2.5, 3.1, 4.0, 5.2, 6.1, 7.3, 8.9],
        //                      [1.0, 2.0, 2.8, 3.1, 4.5, 5.2, 6.2, 7.5])
        // All 8 diffs strictly positive => W- = 0, exact p = 2 / 2^8 = 0.0078125
        let a = [1.2, 2.5, 3.1, 4.0, 5.2, 6.1, 7.3, 8.9];
        let b = [1.0, 2.0, 2.8, 3.1, 4.5, 5.2, 6.2, 7.5];
        let res = wilcoxon_signed_rank(&a, &b).unwrap();
        assert!(res.exact);
        assert_eq!(res.n_nonzero, 8);
        assert_eq!(res.statistic, 0.0);
        assert!((res.p_two_sided - 0.0078125).abs() < 1e-12);
        assert!(res.z > 0.0);
    }

    #[test]
    fn normal_approx_with_ties_and_zeros() {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for i in 0..40 {
            a.push(i as f64 * 0.5 + if i % 4 == 0 { 0.0 } else { 0.3 });
            b.push(i as f64 * 0.5);
        }
        let res = wilcoxon_signed_rank(&a, &b).unwrap();
        assert!(!res.exact);
        assert_eq!(res.n_zeros, 10);
        assert_eq!(res.n_nonzero, 30);
        assert!(res.p_two_sided < 1e-5);
    }

    #[test]
    fn identical_inputs_return_p_one() {
        let a = [1.0, 2.0, 3.0];
        let res = wilcoxon_signed_rank(&a, &a).unwrap();
        assert_eq!(res.p_two_sided, 1.0);
        assert_eq!(res.n_nonzero, 0);
        assert_eq!(res.n_zeros, 3);
    }
}
