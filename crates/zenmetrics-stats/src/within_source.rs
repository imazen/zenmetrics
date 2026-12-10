//! Within-source correlation panels and statistical hygiene warnings.
//!
//! Many IQA benchmarks (AIC-2026, AIC-HDR2025, CID22) report both **global**
//! correlation across all distorted images and **within-source** correlation
//! (per source image, then averaged across sources with source-clustered
//! Student 95% confidence intervals). This module provides that canonical
//! aggregator alongside [`PanelWarnings`] for catching common statistical
//! failure modes (small cluster count, tie saturation, constant predictions,
//! non-finite drops, and RD curve hygiene).

use std::collections::BTreeMap;

use crate::panel::{kendall_tau, pearson, spearman};
use crate::resample::{BootstrapConfig, Design, Interval, cluster_bootstrap};

/// Statistical hygiene warnings surfaced alongside panel and BD-rate reports.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct PanelWarnings {
    /// Set when the number of resampled clusters `G < 10` (Student CIs become wide/descriptive).
    pub small_cluster_count: Option<usize>,
    /// Fraction of predictions participating in ties (`|Δ| < 1e-12`).
    pub tie_fraction: f64,
    /// `true` when `tie_fraction > 0.05` (rank correlation may be distorted by clipping/quantization).
    pub tie_saturation: bool,
    /// `true` when predicted values have zero variance (`max - min < 1e-12`).
    pub constant_prediction: bool,
    /// Number of input rows dropped because predicted or target was non-finite.
    pub non_finite_dropped: usize,
    /// Number of sources omitted for having fewer than `min_per_source` finite rows.
    pub undersized_sources_dropped: usize,
    /// Number of RD curves rejected for non-monotonicity (when used with BD-rate panels).
    pub non_monotonic_curves: usize,
    /// Number of RD curves rejected for insufficient overlap (when used with BD-rate panels).
    pub insufficient_overlap_curves: usize,
}

impl PanelWarnings {
    /// Whether any warning condition fired.
    pub fn has_warnings(&self) -> bool {
        self.small_cluster_count.is_some()
            || self.tie_saturation
            || self.constant_prediction
            || self.non_finite_dropped > 0
            || self.undersized_sources_dropped > 0
            || self.non_monotonic_curves > 0
            || self.insufficient_overlap_curves > 0
    }

    /// Human-readable warning messages suitable for CLI or dashboard banners.
    pub fn messages(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Some(g) = self.small_cluster_count {
            out.push(format!(
                "small cluster count (G={g} < 10): treat Student 95% intervals as descriptive"
            ));
        }
        if self.constant_prediction {
            out.push("constant predictions detected (zero spread)".to_string());
        } else if self.tie_saturation {
            out.push(format!(
                "high prediction tie fraction ({:.1}% > 5%): check clipping/quantization",
                self.tie_fraction * 100.0
            ));
        }
        if self.non_finite_dropped > 0 {
            out.push(format!(
                "dropped {} non-finite observation(s)",
                self.non_finite_dropped
            ));
        }
        if self.undersized_sources_dropped > 0 {
            out.push(format!(
                "omitted {} source(s) below min_per_source threshold",
                self.undersized_sources_dropped
            ));
        }
        if self.non_monotonic_curves > 0 {
            out.push(format!(
                "{} RD curve(s) failed monotonicity check",
                self.non_monotonic_curves
            ));
        }
        if self.insufficient_overlap_curves > 0 {
            out.push(format!(
                "{} RD curve(s) had insufficient overlap",
                self.insufficient_overlap_curves
            ));
        }
        out
    }
}

/// Inspect raw `(predicted, target)` vectors for tie saturation, constant output, and non-finite entries.
pub fn diagnose_panel_warnings(
    predicted: &[f64],
    target: &[f64],
    cluster_count: Option<usize>,
) -> PanelWarnings {
    let mut finite_pred = Vec::with_capacity(predicted.len());
    let mut non_finite_dropped = 0usize;
    for (&p, &t) in predicted.iter().zip(target) {
        if p.is_finite() && t.is_finite() {
            finite_pred.push(p);
        } else {
            non_finite_dropped += 1;
        }
    }
    let (constant_prediction, tie_fraction) = if finite_pred.len() < 2 {
        (true, 1.0)
    } else {
        finite_pred.sort_by(f64::total_cmp);
        let spread = finite_pred[finite_pred.len() - 1] - finite_pred[0];
        let mut tied = 0usize;
        let mut i = 0;
        while i < finite_pred.len() {
            let mut j = i + 1;
            while j < finite_pred.len() && (finite_pred[j] - finite_pred[i]).abs() < 1e-12 {
                j += 1;
            }
            if j - i > 1 {
                tied += j - i;
            }
            i = j;
        }
        (spread < 1e-12, tied as f64 / finite_pred.len() as f64)
    };
    PanelWarnings {
        small_cluster_count: cluster_count.filter(|&g| g < 10),
        tie_fraction,
        tie_saturation: tie_fraction > 0.05,
        constant_prediction,
        non_finite_dropped,
        undersized_sources_dropped: 0,
        non_monotonic_curves: 0,
        insufficient_overlap_curves: 0,
    }
}

/// Per-source correlation readout.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceCorrelation {
    /// Source cluster label.
    pub source_id: u32,
    /// Number of finite rows in this source.
    pub n: usize,
    /// Unsigned (`|srocc|`) Spearman rank correlation within this source.
    pub srocc: f64,
    /// Signed Spearman rank correlation within this source (for polarity checks).
    pub signed_srocc: f64,
    /// Unsigned (`|plcc|`) linear Pearson correlation within this source.
    pub plcc: f64,
    /// Unsigned (`|krocc|`) Kendall's tau-b within this source.
    pub krocc: f64,
}

/// Within-source correlation summary across a corpus with source-clustered CIs.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct WithinSourcePanel {
    /// Total distinct source IDs present in the input.
    pub n_sources_total: usize,
    /// Distinct sources meeting `min_per_source`.
    pub n_sources_used: usize,
    /// Minimum finite rows required per source.
    pub min_per_source: usize,
    /// Mean `|SROCC|` across used sources.
    pub mean_srocc: f64,
    /// Median `|SROCC|` across used sources.
    pub median_srocc: f64,
    /// Interquartile range `(p25, p75)` of within-source `|SROCC|`.
    pub iqr_srocc: (f64, f64),
    /// Mean `|PLCC|` across used sources.
    pub mean_plcc: f64,
    /// Mean `|KROCC|` across used sources.
    pub mean_krocc: f64,
    /// Source-clustered bootstrap interval of `mean_srocc`.
    pub srocc_interval: Interval,
    /// Small-G Student interval `(lo, hi)` of `mean_srocc` at `boot.level`.
    pub srocc_student_ci: Option<(f64, f64)>,
    /// Per-source correlations sorted by `source_id`.
    pub per_source: Vec<SourceCorrelation>,
    /// Statistical hygiene warnings.
    pub warnings: PanelWarnings,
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

/// Compute within-source correlations grouped by `source_ids` (`predicted`, `target`, and
/// `source_ids` must have equal length; `min_per_source` is clamped to at least 3).
pub fn within_source_panel(
    predicted: &[f64],
    target: &[f64],
    source_ids: &[u32],
    min_per_source: usize,
    boot: BootstrapConfig,
) -> WithinSourcePanel {
    assert_eq!(predicted.len(), target.len());
    assert_eq!(predicted.len(), source_ids.len());
    let min_n = min_per_source.max(3);

    let mut by_source: BTreeMap<u32, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for ((&p, &t), &sid) in predicted.iter().zip(target).zip(source_ids) {
        let entry = by_source.entry(sid).or_default();
        if p.is_finite() && t.is_finite() {
            entry.0.push(p);
            entry.1.push(t);
        }
    }

    let n_total = by_source.len();
    let mut per_source = Vec::new();
    let mut undersized = 0usize;
    for (sid, (ps, ts)) in &by_source {
        if ps.len() < min_n {
            undersized += 1;
            continue;
        }
        let sr = spearman(ps, ts);
        let pl = pearson(ps, ts).abs();
        let kr = kendall_tau(ps, ts).abs();
        per_source.push(SourceCorrelation {
            source_id: *sid,
            n: ps.len(),
            srocc: sr.abs(),
            signed_srocc: sr,
            plcc: pl,
            krocc: kr,
        });
    }

    let n_used = per_source.len();
    let mut warnings = diagnose_panel_warnings(predicted, target, Some(n_used));
    warnings.undersized_sources_dropped = undersized;

    if n_used == 0 {
        let nan_iv = Interval {
            estimate: f64::NAN,
            lo: f64::NAN,
            hi: f64::NAN,
            se: f64::NAN,
            n_finite: 0,
            p_zero: f64::NAN,
            p_nonpositive: f64::NAN,
        };
        return WithinSourcePanel {
            n_sources_total: n_total,
            n_sources_used: 0,
            min_per_source: min_n,
            mean_srocc: f64::NAN,
            median_srocc: f64::NAN,
            iqr_srocc: (f64::NAN, f64::NAN),
            mean_plcc: f64::NAN,
            mean_krocc: f64::NAN,
            srocc_interval: nan_iv,
            srocc_student_ci: None,
            per_source,
            warnings,
        };
    }

    let sroccs: Vec<f64> = per_source.iter().map(|s| s.srocc).collect();
    let mean_srocc = sroccs.iter().sum::<f64>() / n_used as f64;
    let mean_plcc = per_source.iter().map(|s| s.plcc).sum::<f64>() / n_used as f64;
    let mean_krocc = per_source.iter().map(|s| s.krocc).sum::<f64>() / n_used as f64;
    let mut sorted = sroccs.clone();
    sorted.sort_by(f64::total_cmp);
    let median_srocc = quantile_sorted(&sorted, 0.5);
    let iqr_srocc = (
        quantile_sorted(&sorted, 0.25),
        quantile_sorted(&sorted, 0.75),
    );

    let cluster_ids: Vec<u32> = (0..n_used as u32).collect();
    let design = Design::OneWay(&cluster_ids);
    let srocc_interval = cluster_bootstrap(n_used, &design, &boot, |draw| {
        let w = draw.row_weights();
        let mut sum = 0.0f64;
        let mut wtot = 0.0f64;
        for (&v, &wi) in sroccs.iter().zip(w) {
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
        estimate: mean_srocc,
        lo: mean_srocc,
        hi: mean_srocc,
        se: f64::NAN,
        n_finite: 0,
        p_zero: f64::NAN,
        p_nonpositive: f64::NAN,
    });
    let srocc_student_ci = srocc_interval.student(n_used, boot.level);

    WithinSourcePanel {
        n_sources_total: n_total,
        n_sources_used: n_used,
        min_per_source: min_n,
        mean_srocc,
        median_srocc,
        iqr_srocc,
        mean_plcc,
        mean_krocc,
        srocc_interval,
        srocc_student_ci,
        per_source,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn within_source_computes_exact_mean_and_flags_small_g() {
        let mut pred = Vec::new();
        let mut targ = Vec::new();
        let mut sids = Vec::new();
        // 5 sources: perfect correlation within each source, despite different offsets across sources.
        for s in 0..5u32 {
            for k in 0..6 {
                pred.push(100.0 * s as f64 + k as f64);
                targ.push(k as f64);
                sids.push(s);
            }
        }
        // Plus one undersized source (only 2 rows).
        pred.extend([1.0, 2.0]);
        targ.extend([1.0, 2.0]);
        sids.extend([99, 99]);

        let panel = within_source_panel(&pred, &targ, &sids, 3, BootstrapConfig::default());
        assert_eq!(panel.n_sources_total, 6);
        assert_eq!(panel.n_sources_used, 5);
        assert!((panel.mean_srocc - 1.0).abs() < 1e-12);
        assert_eq!(panel.warnings.small_cluster_count, Some(5));
        assert_eq!(panel.warnings.undersized_sources_dropped, 1);
        assert!(panel.warnings.has_warnings());
    }

    #[test]
    fn diagnoses_tie_saturation_and_constant_predictions() {
        let constant = diagnose_panel_warnings(
            &[1.0; 20],
            &(0..20).map(|i| i as f64).collect::<Vec<_>>(),
            Some(12),
        );
        assert!(constant.constant_prediction);
        assert!(constant.tie_saturation);
        assert!(!constant.messages().is_empty());
    }
}
