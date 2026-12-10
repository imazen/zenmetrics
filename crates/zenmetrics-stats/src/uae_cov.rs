//! Uncertainty-aware (UAE) and covariance-aware IQA evaluation criteria.
//!
//! Covers the JPEG AIC-4 evaluation criteria families:
//! - **UAE relative loss** ([`uae_relative_loss`]): inverse-uncertainty weighted loss
//!   normalized by the constant-mean null baseline, with explicit near-tie and
//!   single-pair weight concentration diagnostics (exposing `L'_relative` blowups on
//!   tied stimuli).
//! - **Covariance-aware `zRMSE` & relative loss** ([`covariance_eval`]): Mahalanobis
//!   quadratic form `rᵀ (Σ + λI)⁻¹ r` via pure-Rust Cholesky factorization, supporting
//!   both unregularized (`λ = 0`) and ridge-shrunk covariance (`λ > 0`) plus automatic
//!   null-baseline and numerical-rank diagnostics (surfacing singular/rank-deficient
//!   `Σ⁻¹` pathology where a constant zero predictor appears to beat real metrics).
//! - **Covariance-aware probabilistic pair comparison** ([`covariance_prob_pair_comparison`]):
//!   evaluates every stimulus pair `(i, j)` using exact 2×2 marginal difference variance
//!   `σ²_ij = Σ_ii + Σ_jj - 2 Σ_ij` and Thurstone preference probability
//!   `p_ij = Φ((μ_i - μ_j) / σ_ij)`. Immune to `n × n` covariance rank deficiency.

use crate::panel::phi;

/// Errors returned by UAE and covariance-aware evaluators.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum UaeCovError {
    /// Input arrays have mismatched lengths.
    LengthMismatch,
    /// Too few finite observations (`n < 2`).
    TooFewSamples { n: usize },
    /// Covariance matrix length does not equal `n * n`.
    BadCovarianceShape { expected: usize, got: usize },
    /// Non-finite value in inputs or covariance.
    NonFinite,
    /// Negative regularization parameter `ridge_lambda < 0`.
    NegativeRidge,
    /// Covariance matrix `(Σ + λI)` is not positive definite (rank deficient / singular).
    NotPositiveDefinite { pivot_index: usize },
}

impl core::fmt::Display for UaeCovError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch => write!(f, "input slices must have equal length"),
            Self::TooFewSamples { n } => write!(f, "need at least 2 samples, got {n}"),
            Self::BadCovarianceShape { expected, got } => {
                write!(f, "covariance length {got} != n*n ({expected})")
            }
            Self::NonFinite => write!(f, "non-finite value in input or covariance"),
            Self::NegativeRidge => write!(f, "ridge_lambda must be >= 0"),
            Self::NotPositiveDefinite { pivot_index } => write!(
                f,
                "covariance matrix not positive definite at pivot {pivot_index} (rank deficient)"
            ),
        }
    }
}

impl std::error::Error for UaeCovError {}

/// Uncertainty-aware evaluation (UAE) relative loss and stability diagnostics.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct UaeRelativeLoss {
    /// UAE relative loss: `weighted_mse / null_weighted_mse` (`0` = perfect, `1` = constant mean).
    pub relative_loss: f64,
    /// Inverse-variance weighted mean squared residual `Σ w_i (pred_i - target_i)² / Σ w_i`.
    pub weighted_mse: f64,
    /// Constant-mean null baseline weighted MSE.
    pub null_weighted_mse: f64,
    /// Pairwise relative-difference loss `L'_rel` (guarded by `min_delta`, `NaN` if unguarded ties exist).
    pub pairwise_relative_loss: f64,
    /// Number of pairs with `|target_i - target_j| < min_delta` (would divide by zero unguarded).
    pub n_near_tied_pairs: usize,
    /// Fraction of total pairwise weight concentrated in the top 1% most heavily weighted pairs.
    pub top1pct_pair_weight_share: f64,
}

/// Compute uncertainty-aware (UAE) relative loss on aligned predictions (`pred` already mapped
/// onto `target`'s scale, e.g. via [`crate::rescale_logistic`]) and per-stimulus standard
/// errors `sigma`.
///
/// `min_delta` guards the pairwise relative-difference denominator `max(|y_i - y_j|, min_delta)`.
pub fn uae_relative_loss(
    pred: &[f64],
    target: &[f64],
    sigma: &[f64],
    min_delta: f64,
) -> Result<UaeRelativeLoss, UaeCovError> {
    let n = target.len();
    if pred.len() != n || sigma.len() != n {
        return Err(UaeCovError::LengthMismatch);
    }
    if n < 2 {
        return Err(UaeCovError::TooFewSamples { n });
    }
    if !min_delta.is_finite() || min_delta <= 0.0 {
        return Err(UaeCovError::NonFinite);
    }
    let mut weights = Vec::with_capacity(n);
    let mut w_sum = 0.0;
    let mut y_wmean = 0.0;
    for i in 0..n {
        if !(pred[i].is_finite() && target[i].is_finite() && sigma[i].is_finite() && sigma[i] > 0.0)
        {
            return Err(UaeCovError::NonFinite);
        }
        let w = 1.0 / (sigma[i] * sigma[i]);
        weights.push(w);
        w_sum += w;
        y_wmean += w * target[i];
    }
    y_wmean /= w_sum;

    let mut num = 0.0;
    let mut den = 0.0;
    for i in 0..n {
        let e = pred[i] - target[i];
        let e0 = y_wmean - target[i];
        num += weights[i] * e * e;
        den += weights[i] * e0 * e0;
    }
    let weighted_mse = num / w_sum;
    let null_weighted_mse = den / w_sum;
    let relative_loss = if den > 0.0 { num / den } else { f64::NAN };

    // Pairwise relative-difference loss diagnostic (samples all pairs for n <= 600,
    // deterministic strided subset above 600 to remain fast).
    let stride = if n <= 600 { 1 } else { n / 600 };
    let mut pair_weights = Vec::new();
    let mut pair_loss_sum = 0.0;
    let mut pair_weight_sum = 0.0;
    let mut n_near_tied_pairs = 0usize;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n {
            let dy = (target[i] - target[j]).abs();
            let dp = (pred[i] - pred[j]).abs();
            if dy < min_delta {
                n_near_tied_pairs += 1;
            }
            let denom = dy.max(min_delta);
            let s2 = sigma[i] * sigma[i] + sigma[j] * sigma[j];
            let pw = 1.0 / (denom * denom + s2);
            let err = (dp - dy).abs() / denom;
            pair_weights.push(pw);
            pair_loss_sum += pw * err;
            pair_weight_sum += pw;
            j += stride;
        }
        i += stride;
    }
    let pairwise_relative_loss = if pair_weight_sum > 0.0 {
        pair_loss_sum / pair_weight_sum
    } else {
        f64::NAN
    };
    let top1pct_pair_weight_share = if !pair_weights.is_empty() && pair_weight_sum > 0.0 {
        pair_weights.sort_by(|a, b| b.total_cmp(a));
        let top_k = (pair_weights.len() / 100).max(1);
        pair_weights[..top_k].iter().sum::<f64>() / pair_weight_sum
    } else {
        0.0
    };

    Ok(UaeRelativeLoss {
        relative_loss,
        weighted_mse,
        null_weighted_mse,
        pairwise_relative_loss,
        n_near_tied_pairs,
        top1pct_pair_weight_share,
    })
}

/// Covariance-aware `zRMSE`, relative loss, and stability diagnostics.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CovarianceMetrics {
    /// Covariance-aware `zRMSE`: `sqrt((1 / n) * rᵀ (Σ + λI)⁻¹ r)`.
    pub cov_zrmse: f64,
    /// Covariance-aware relative loss: `rᵀ (Σ + λI)⁻¹ r / r₀ᵀ (Σ + λI)⁻¹ r₀` (`r₀` = constant mean).
    pub cov_relative_loss: f64,
    /// Constant-mean null baseline covariance-aware `zRMSE`.
    pub null_cov_zrmse: f64,
    /// Ridge regularization `λ` actually applied.
    pub ridge_lambda: f64,
    /// Smallest Cholesky diagonal pivot `min_i L_ii` (approaches 0 near rank deficiency).
    pub min_cholesky_pivot: f64,
    /// Whether the constant-mean null predictor beat `pred` (`cov_relative_loss > 1.0`).
    pub null_beats_model: bool,
}

/// Pure-Rust lower-triangular Cholesky factorization `A = L Lᵀ` for symmetric `n × n` matrix.
fn cholesky(a: &[f64], n: usize, ridge: f64) -> Result<(Vec<f64>, f64), UaeCovError> {
    let mut l = vec![0.0f64; n * n];
    let mut min_pivot = f64::INFINITY;
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            if i == j {
                sum += ridge;
            }
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-15 {
                    return Err(UaeCovError::NotPositiveDefinite { pivot_index: i });
                }
                let diag = sum.sqrt();
                min_pivot = min_pivot.min(diag);
                l[i * n + j] = diag;
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok((l, min_pivot))
}

/// Compute `rᵀ (L Lᵀ)⁻¹ r = ||L⁻¹ r||₂²` via forward substitution.
fn quad_form_from_chol(l: &[f64], n: usize, r: &[f64]) -> f64 {
    let mut y = vec![0.0f64; n];
    for i in 0..n {
        let mut s = r[i];
        let row = i * n;
        for k in 0..i {
            s -= l[row + k] * y[k];
        }
        y[i] = s / l[row + i];
    }
    y.iter().map(|v| v * v).sum()
}

/// Evaluate covariance-aware `zRMSE` and covariance-aware relative loss given an `n × n`
/// row-major subjective score covariance matrix `cov` and ridge parameter `ridge_lambda >= 0`.
///
/// Passing `ridge_lambda = 0.0` tests the unregularized inverse `Σ⁻¹` (returning
/// [`UaeCovError::NotPositiveDefinite`] if `Σ` is rank-deficient). Passing a positive
/// `ridge_lambda` (e.g. `1e-2 * mean_diag(Σ)`) evaluates the shrinkage-stabilized form.
pub fn covariance_eval(
    pred: &[f64],
    target: &[f64],
    cov: &[f64],
    ridge_lambda: f64,
) -> Result<CovarianceMetrics, UaeCovError> {
    let n = target.len();
    if pred.len() != n {
        return Err(UaeCovError::LengthMismatch);
    }
    if n < 2 {
        return Err(UaeCovError::TooFewSamples { n });
    }
    if cov.len() != n * n {
        return Err(UaeCovError::BadCovarianceShape {
            expected: n * n,
            got: cov.len(),
        });
    }
    if !ridge_lambda.is_finite() || ridge_lambda < 0.0 {
        return Err(UaeCovError::NegativeRidge);
    }
    if pred.iter().any(|v| !v.is_finite())
        || target.iter().any(|v| !v.is_finite())
        || cov.iter().any(|v| !v.is_finite())
    {
        return Err(UaeCovError::NonFinite);
    }

    let (l, min_pivot) = cholesky(cov, n, ridge_lambda)?;
    let r: Vec<f64> = pred.iter().zip(target).map(|(p, t)| p - t).collect();
    let mean_t = target.iter().sum::<f64>() / n as f64;
    let r0: Vec<f64> = target.iter().map(|t| mean_t - t).collect();

    let q_model = quad_form_from_chol(&l, n, &r);
    let q_null = quad_form_from_chol(&l, n, &r0);
    let cov_zrmse = (q_model / n as f64).sqrt();
    let null_cov_zrmse = (q_null / n as f64).sqrt();
    let cov_relative_loss = if q_null > 0.0 {
        q_model / q_null
    } else {
        f64::NAN
    };

    Ok(CovarianceMetrics {
        cov_zrmse,
        cov_relative_loss,
        null_cov_zrmse,
        ridge_lambda,
        min_cholesky_pivot: min_pivot,
        null_beats_model: cov_relative_loss > 1.0,
    })
}

/// Covariance-aware probabilistic pair-comparison result (2×2 marginal variance, immune to
/// `n × n` covariance rank deficiency).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct CovProbPairResult {
    /// Expected observer concordance `mean_{i<j} [p_ij if pred orders i>j, 1-p_ij if opposite, 0.5 if tie]`.
    pub concordance: f64,
    /// Ideal observer ceiling `mean_{i<j} max(p_ij, 1 - p_ij)`.
    pub observer_ceiling: f64,
    /// Gap below ideal observer ceiling (`observer_ceiling - concordance`, lower is better).
    pub ceiling_gap: f64,
    /// Brier score against Thurstone pairwise preference probabilities `p_ij`.
    pub brier_score: f64,
    /// Number of unordered pairs evaluated.
    pub n_pairs: usize,
}

/// Covariance-aware probabilistic pair comparison using exact pairwise difference variance
/// `σ²_ij = max(Σ_ii + Σ_jj - 2 Σ_ij, 1e-12)` and `p_ij = Φ((target_i - target_j) / σ_ij)`.
///
/// Higher `pred` is assumed to correspond to higher `target`; orient distance-shaped metrics
/// by negation before calling (or pass `higher_is_better = false`).
pub fn covariance_prob_pair_comparison(
    pred: &[f64],
    target: &[f64],
    cov: &[f64],
    higher_is_better: bool,
) -> Result<CovProbPairResult, UaeCovError> {
    let n = target.len();
    if pred.len() != n {
        return Err(UaeCovError::LengthMismatch);
    }
    if n < 2 {
        return Err(UaeCovError::TooFewSamples { n });
    }
    if cov.len() != n * n {
        return Err(UaeCovError::BadCovarianceShape {
            expected: n * n,
            got: cov.len(),
        });
    }
    if pred.iter().any(|v| !v.is_finite())
        || target.iter().any(|v| !v.is_finite())
        || cov.iter().any(|v| !v.is_finite())
    {
        return Err(UaeCovError::NonFinite);
    }

    let sign = if higher_is_better { 1.0 } else { -1.0 };
    let mut conc_sum = 0.0;
    let mut ceil_sum = 0.0;
    let mut brier_sum = 0.0;
    let mut n_pairs = 0usize;

    for i in 0..n {
        let sii = cov[i * n + i];
        for j in (i + 1)..n {
            let sjj = cov[j * n + j];
            let sij = cov[i * n + j];
            let var_ij = (sii + sjj - 2.0 * sij).max(1e-12);
            let p_ij = phi((target[i] - target[j]) / var_ij.sqrt());
            let d_pred = sign * (pred[i] - pred[j]);
            let q_ij = if d_pred > 0.0 {
                1.0
            } else if d_pred < 0.0 {
                0.0
            } else {
                0.5
            };
            conc_sum += q_ij * p_ij + (1.0 - q_ij) * (1.0 - p_ij);
            ceil_sum += p_ij.max(1.0 - p_ij);
            let e = q_ij - p_ij;
            brier_sum += e * e;
            n_pairs += 1;
        }
    }

    let nf = n_pairs as f64;
    let concordance = conc_sum / nf;
    let observer_ceiling = ceil_sum / nf;
    Ok(CovProbPairResult {
        concordance,
        observer_ceiling,
        ceiling_gap: (observer_ceiling - concordance).max(0.0),
        brier_score: brier_sum / nf,
        n_pairs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diagonal_covariance_matches_zrmse_and_detects_rank_deficiency() {
        let target = [0.0, 1.0, 2.0, 3.0];
        let pred = [0.1, 0.9, 2.2, 2.8];
        let sigma = [0.5, 0.5, 1.0, 1.0];
        let mut cov = vec![0.0; 16];
        for i in 0..4 {
            cov[i * 4 + i] = sigma[i] * sigma[i];
        }
        let cm = covariance_eval(&pred, &target, &cov, 0.0).unwrap();
        let manual_zrmse = (target
            .iter()
            .zip(&pred)
            .zip(&sigma)
            .map(|((t, p), s)| ((p - t) / s).powi(2))
            .sum::<f64>()
            / 4.0)
            .sqrt();
        assert!((cm.cov_zrmse - manual_zrmse).abs() < 1e-12);
        assert!(cm.cov_relative_loss < 0.05);
        assert!(!cm.null_beats_model);

        // Rank-1 singular covariance must error when ridge=0, succeed with ridge>0
        let singular = vec![1.0; 16];
        assert!(matches!(
            covariance_eval(&pred, &target, &singular, 0.0),
            Err(UaeCovError::NotPositiveDefinite { .. })
        ));
        let reg = covariance_eval(&pred, &target, &singular, 0.1).unwrap();
        assert!(reg.cov_zrmse.is_finite());

        // Probabilistic pair comparison still succeeds cleanly even on singular rank-1 cov!
        let pp = covariance_prob_pair_comparison(&pred, &target, &singular, true).unwrap();
        assert!((pp.concordance - pp.observer_ceiling).abs() < 1e-12);
    }

    #[test]
    fn uae_surfaces_tied_pairs_and_beats_null() {
        let target = [0.0, 0.0, 1.5, 3.0, 4.5];
        let pred = [0.05, -0.02, 1.6, 2.9, 4.4];
        let sigma = [0.2, 0.2, 0.3, 0.3, 0.4];
        let u = uae_relative_loss(&pred, &target, &sigma, 1e-3).unwrap();
        assert!(u.relative_loss < 0.01);
        assert_eq!(u.n_near_tied_pairs, 1);
    }
}
