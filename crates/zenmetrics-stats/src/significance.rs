//! Pairwise statistical significance matrices (`+1` superior / `0` non-significant / `-1` inferior)
//! across IQA metrics under three testing paradigms:
//!
//! 1. **Meng–Rosenthal–Rubin (MRR)** dependent correlation z-test ([`pairwise_mrr_matrix`]).
//! 2. **Wilcoxon signed-rank** test on paired prediction errors ([`pairwise_wilcoxon_matrix`]).
//! 3. **Source-clustered bootstrap + Holm–Bonferroni** ([`pairwise_cluster_bootstrap_matrix`]),
//!    preventing replicate-level p-value inflation when multiple distortions share reference images.

use crate::multiple::holm;
use crate::panel::{mrr_h, pearson, spearman, two_sided_p};
use crate::resample::{BootstrapConfig, Design, cluster_bootstrap};
use crate::special::student_t_upper_tail;
use crate::wilcoxon::wilcoxon_signed_rank;

/// Qualitative outcome of comparing row metric `i` against column metric `j`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SigOutcome {
    /// Row metric `i` is statistically significantly better than column metric `j` (`+1`).
    Superior,
    /// No statistically significant difference at level `alpha` (`0`).
    NotSignificant,
    /// Row metric `i` is statistically significantly worse than column metric `j` (`-1`).
    Inferior,
}

impl SigOutcome {
    /// Signed integer code (`+1`, `0`, `-1`) for matrix serialization and heatmaps.
    pub fn code(self) -> i8 {
        match self {
            Self::Superior => 1,
            Self::NotSignificant => 0,
            Self::Inferior => -1,
        }
    }
}

/// One cell `(i, j)` in a pairwise significance matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct PairwiseCell {
    /// Directional outcome for metric `i` vs metric `j`.
    pub outcome: SigOutcome,
    /// Signed effect size (`score_i - score_j`, oriented so positive favors `i`).
    pub delta: f64,
    /// Unadjusted two-sided p-value (`1.0` on diagonal).
    pub p_raw: f64,
    /// Holm–Bonferroni adjusted p-value across all `M*(M-1)/2` unordered pairs
    /// (equal to `p_raw` when `apply_holm == false`).
    pub p_holm: f64,
}

/// Full `M × M` pairwise statistical significance matrix.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct SignificanceMatrix {
    /// Number of metrics `M`.
    pub n_metrics: usize,
    /// Family-wise / nominal significance threshold `alpha`.
    pub alpha: f64,
    /// Whether Holm–Bonferroni step-down adjustment was applied across all pairs.
    pub holm_applied: bool,
    /// Row-major `M × M` matrix (`cells[i][j]` compares metric `i` vs metric `j`).
    pub cells: Vec<Vec<PairwiseCell>>,
    /// Number of significant wins (`+1`) for each metric.
    pub wins: Vec<usize>,
    /// Number of significant losses (`-1`) for each metric.
    pub losses: Vec<usize>,
    /// Number of non-significant ties (`0`, excluding diagonal) for each metric.
    pub ties: Vec<usize>,
    /// Total significant unordered pairs out of `M*(M-1)/2`.
    pub n_significant_pairs: usize,
}

fn finalize_matrix(
    m: usize,
    alpha: f64,
    apply_holm: bool,
    upper: &[(usize, usize, f64, f64)],
) -> SignificanceMatrix {
    let raw_ps: Vec<f64> = upper.iter().map(|t| t.3).collect();
    let adj_ps = if apply_holm { holm(&raw_ps) } else { raw_ps };

    let diag = PairwiseCell {
        outcome: SigOutcome::NotSignificant,
        delta: 0.0,
        p_raw: 1.0,
        p_holm: 1.0,
    };
    let mut cells = vec![vec![diag; m]; m];
    let mut wins = vec![0usize; m];
    let mut losses = vec![0usize; m];
    let mut ties = vec![0usize; m];
    let mut n_sig = 0usize;

    for (&(i, j, delta, p_raw), &p_holm) in upper.iter().zip(&adj_ps) {
        let p_test = if apply_holm { p_holm } else { p_raw };
        let sig = p_test.is_finite() && p_test <= alpha && delta.is_finite() && delta != 0.0;
        let (out_ij, out_ji) = if sig {
            n_sig += 1;
            if delta > 0.0 {
                wins[i] += 1;
                losses[j] += 1;
                (SigOutcome::Superior, SigOutcome::Inferior)
            } else {
                wins[j] += 1;
                losses[i] += 1;
                (SigOutcome::Inferior, SigOutcome::Superior)
            }
        } else {
            ties[i] += 1;
            ties[j] += 1;
            (SigOutcome::NotSignificant, SigOutcome::NotSignificant)
        };
        cells[i][j] = PairwiseCell {
            outcome: out_ij,
            delta,
            p_raw,
            p_holm,
        };
        cells[j][i] = PairwiseCell {
            outcome: out_ji,
            delta: -delta,
            p_raw,
            p_holm,
        };
    }

    SignificanceMatrix {
        n_metrics: m,
        alpha,
        holm_applied: apply_holm,
        cells,
        wins,
        losses,
        ties,
        n_significant_pairs: n_sig,
    }
}

/// Pairwise Meng–Rosenthal–Rubin (MRR) dependent correlation significance matrix across `M` metrics.
///
/// Uses `|SROCC|` when `use_spearman == true`, else `|PLCC|`. Polarity-invariant (orients each
/// metric internally so `r_ab` matches the sign of correlation with `target`).
pub fn pairwise_mrr_matrix(
    preds: &[&[f64]],
    target: &[f64],
    use_spearman: bool,
    alpha: f64,
    apply_holm: bool,
) -> SignificanceMatrix {
    let m = preds.len();
    let n = target.len();
    let corr = |x: &[f64], y: &[f64]| {
        if use_spearman {
            spearman(x, y)
        } else {
            pearson(x, y)
        }
    };

    // Orient every metric positively with target so r_ab has consistent sign
    let oriented: Vec<Vec<f64>> = preds
        .iter()
        .map(|p| {
            let r = corr(p, target);
            if r < 0.0 {
                p.iter().map(|v| -v).collect()
            } else {
                p.to_vec()
            }
        })
        .collect();
    let r_z: Vec<f64> = oriented.iter().map(|p| corr(p, target).abs()).collect();

    let mut upper = Vec::with_capacity(m * m.saturating_sub(1) / 2);
    for i in 0..m {
        for j in (i + 1)..m {
            let r_ab = corr(&oriented[i], &oriented[j]);
            let h = mrr_h(r_z[i], r_z[j], r_ab, n);
            let p = if h.is_finite() { two_sided_p(h) } else { 1.0 };
            upper.push((i, j, r_z[i] - r_z[j], p));
        }
    }
    finalize_matrix(m, alpha, apply_holm, &upper)
}

/// Pairwise Wilcoxon signed-rank significance matrix on paired absolute prediction errors
/// (lower error is better; positive `delta = mean(err_j - err_i)` favors row metric `i`).
pub fn pairwise_wilcoxon_matrix(
    abs_errors: &[&[f64]],
    alpha: f64,
    apply_holm: bool,
) -> SignificanceMatrix {
    let m = abs_errors.len();
    let mut upper = Vec::with_capacity(m * m.saturating_sub(1) / 2);
    for i in 0..m {
        for j in (i + 1)..m {
            match wilcoxon_signed_rank(abs_errors[j], abs_errors[i]) {
                Ok(w) => {
                    // `x = err_j, y = err_i`: positive mean_diff means err_j > err_i (metric i better)
                    upper.push((i, j, w.mean_diff, w.p_two_sided));
                }
                Err(_) => upper.push((i, j, 0.0, 1.0)),
            }
        }
    }
    finalize_matrix(m, alpha, apply_holm, &upper)
}

/// Pairwise source-clustered bootstrap significance matrix on `|SROCC|` with optional
/// Holm–Bonferroni correction across all `M*(M-1)/2` unordered pairs.
pub fn pairwise_cluster_bootstrap_matrix(
    preds: &[&[f64]],
    target: &[f64],
    source_ids: &[u32],
    boot: BootstrapConfig,
    alpha: f64,
    apply_holm: bool,
) -> SignificanceMatrix {
    let m = preds.len();
    let n = target.len();
    let design = Design::OneWay(source_ids);
    let mut pairs = Vec::with_capacity(m * m.saturating_sub(1) / 2);
    for i in 0..m {
        for j in (i + 1)..m {
            pairs.push((i, j));
        }
    }
    if pairs.is_empty() || n < 3 {
        return finalize_matrix(m, alpha, apply_holm, &[]);
    }

    let intervals = cluster_bootstrap(n, &design, &boot, |draw| {
        let mut yt = Vec::with_capacity(n);
        let mut idxs = Vec::with_capacity(n);
        for (idx, &w) in draw.row_weights().iter().enumerate() {
            let c = w.round() as usize;
            for _ in 0..c {
                idxs.push(idx);
                yt.push(target[idx]);
            }
        }
        let sroccs: Vec<f64> = preds
            .iter()
            .map(|p| {
                let xp: Vec<f64> = idxs.iter().map(|&k| p[k]).collect();
                spearman(&xp, &yt).abs()
            })
            .collect();
        pairs.iter().map(|&(i, j)| sroccs[i] - sroccs[j]).collect()
    })
    .unwrap_or_default();

    let mut uniq_src = source_ids.to_vec();
    uniq_src.sort_unstable();
    uniq_src.dedup();
    let n_clusters = uniq_src.len();

    let mut upper = Vec::with_capacity(pairs.len());
    for (&(i, j), iv) in pairs.iter().zip(&intervals) {
        let p = if n_clusters >= 2 && iv.se.is_finite() && iv.se > 0.0 {
            let t = (iv.estimate / iv.se).abs();
            (2.0 * student_t_upper_tail(t, (n_clusters - 1) as f64)).clamp(0.0, 1.0)
        } else {
            iv.p_zero
        };
        upper.push((i, j, iv.estimate, p));
    }
    finalize_matrix(m, alpha, apply_holm, &upper)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrr_and_wilcoxon_matrices_rank_clean_better_than_noisy() {
        let target: Vec<f64> = (0..80).map(|i| i as f64 / 10.0).collect();
        let good: Vec<f64> = target
            .iter()
            .enumerate()
            .map(|(i, &t)| t + 0.30 * ((i as f64) * 1.7).sin())
            .collect();
        let mid: Vec<f64> = target
            .iter()
            .enumerate()
            .map(|(i, &t)| t + 0.85 * ((i as f64) * 2.3).cos())
            .collect();
        let bad: Vec<f64> = target
            .iter()
            .enumerate()
            .map(|(i, &t)| t + 2.40 * ((i as f64) * 3.1).sin())
            .collect();

        let mrr = pairwise_mrr_matrix(&[&good, &mid, &bad], &target, true, 0.05, true);
        assert_eq!(mrr.cells[0][2].outcome, SigOutcome::Superior);
        assert_eq!(mrr.cells[2][0].outcome, SigOutcome::Inferior);
        assert_eq!(mrr.wins[0], 2);

        let e_good: Vec<f64> = good
            .iter()
            .zip(&target)
            .map(|(p, t)| (p - t).abs())
            .collect();
        let e_mid: Vec<f64> = mid
            .iter()
            .zip(&target)
            .map(|(p, t)| (p - t).abs())
            .collect();
        let e_bad: Vec<f64> = bad
            .iter()
            .zip(&target)
            .map(|(p, t)| (p - t).abs())
            .collect();
        let wilc = pairwise_wilcoxon_matrix(&[&e_good, &e_mid, &e_bad], 0.05, true);
        assert_eq!(wilc.cells[0][1].outcome, SigOutcome::Superior);
        assert_eq!(wilc.cells[0][2].outcome, SigOutcome::Superior);
        assert_eq!(wilc.wins[0], 2);
    }
}
