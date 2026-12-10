//! # zenmetrics-stats — paper-correct IQA statistics (named `zenstats` until 2026-10-11)
//!
//! Canonical home for the statistical panel used across imazen's zen
//! image-quality stack. Implements the **exact** definitions from
//! Mohammadi 2025 *"Evaluation of Objective Image Quality Metrics for
//! High-Fidelity Image Compression"* (IEEE Access, DOI
//! `10.1109/ACCESS.2026.3669417`), including its source paper for
//! PWRC (Wu et al. 2017 *"A Perceptually Weighted Rank Correlation
//! Indicator for Objective Image Quality Assessment,"*
//! `arXiv:1705.05126`).
//!
//! ## What's here
//!
//! * **Rank-based correlation primitives** — `ranks`, `spearman`,
//!   `pearson`, `kendall_tau`. Average-tie ranks (panel-canonical
//!   convention, not numpy's `argsort(argsort)`).
//! * **Outlier Ratio (Mohammadi Eq 2-4 / ITU-T P.1401 § C.4)** —
//!   `outlier_ratio` (corpus σ on target) and `outlier_ratio_per_sample`
//!   (per-stimulus σᵢ, the form used when bootstrap σ is available
//!   per AIC-3 / CID22 / KonJND). Both expect `predicted` already on
//!   `target`'s scale (use after `rescale_logistic`).
//! * **PWRC (Mohammadi § VII SA-ST AUC)** — `pwrc_sa_st_auc` (the
//!   canonical [0, 1] AUC), `sa_st_curve` (the curve points for
//!   plotting), `pwrc_proxy_weighted_rank` (the pre-2026-05-26
//!   panel.rs body, preserved for forensic comparison).
//! * **Z-RMSE (Mohammadi Eq 6)** — `z_rmse` (corpus σ) and
//!   `z_rmse_per_sample` (per-stimulus σᵢ).
//! * **4-parameter logistic rescale (Mohammadi § IV-A)** —
//!   `rescale_logistic` with a 13-start Levenberg-Marquardt under the
//!   hood; `rescale_affine` as the fallback when the LM fails to
//!   converge.
//! * **Panel aggregator** — `compute_panel` (full 6-stat,
//!   release-grade) and `compute_light_panel` (3-stat,
//!   `O(n log n)` for per-epoch checkpoint selection).
//! * **MRR (Meng-Rosenthal-Rubin) paired-correlation z-test** —
//!   `mrr_h`, `phi`, `two_sided_p`, plus `polarity_factor`,
//!   `bootstrap_ci_delta`, and `decisive` for ship-grade A-vs-B
//!   comparison gates per *PSYCHOVISUAL_LEARNINGS_FOR_ZENSIM.md* § A.9.
//!
//! * **Evaluation methods for any metric** (added 2026-10-11) —
//!   [`resample`] (source- and codec-clustered bootstrap intervals,
//!   including Owen's two-way pigeonhole bootstrap), [`pairs`] (agreement
//!   split into same-ladder, cross-codec and cross-source pairs, plus
//!   expected observer agreement against a ceiling), [`jnd`] (declared
//!   mapping families, out-of-fold maps grouped by source, RMSE, τ̂ excess
//!   error and P.1401 rmse*), [`forced_choice`] (raw 2AFC/triplet agreement
//!   and held-out log-likelihood against the observer ceiling) and
//!   [`multiple`] (Holm adjustment). See `docs/EVALUATION_METHODS.md`.
//!
//! ## Polarity convention
//!
//! Bake / metric outputs may be either **distance-shaped** (low =
//! high quality) or **score-shaped** (high = high quality). All
//! callers should treat `compute_panel` as polarity-tolerant:
//! SROCC / KROCC are taken `.abs()`, and PLCC / OR / PWRC / Z-RMSE
//! are computed on the 4-param-logistic-rescaled prediction which
//! absorbs both polarity AND saturation. Passing raw distance-shaped
//! values directly into `outlier_ratio` or `pwrc_sa_st_auc` will
//! give a spurious 100 % OR and PWRC ≈ 0.
//!
//! ## History
//!
//! Extracted on 2026-05-26 from zensim's
//! `zensim-validate/src/panel.rs` — the prior pre-2026-05-26 panel
//! shipped a two-level z-score-residual OR and a weighted-rank-Pearson
//! PWRC proxy that did **not** match the paper definitions; both were
//! replaced in the same session in which the crate was carved out.
//! See `imazen/zensim`'s CHANGELOG.md for the BREAKING semantics
//! migration note.

pub mod bd_rate;
pub mod consensus;
pub mod forced_choice;
pub mod jnd;
pub mod multiple;
pub mod pairs;
pub mod panel;
pub mod resample;
pub mod scatter;
pub mod significance;
mod special;
pub mod uae_cov;
pub mod wilcoxon;
pub mod within_source;

pub use bd_rate::{
    ArmBdRateSummary, BdError, BdMethod, BdQualityResult, BdRatePanel, BdRateResult,
    QualityDirection, RdPoint, bd_quality, bd_rate, bd_rate_panel, compare_arms_bd_rate,
};
pub use consensus::{
    Better, Consensus, ConsensusError, CriterionAgreement, ParetoRanking, WeightedConsensus,
    consensus, criterion_agreement_matrix, family_balanced_rank, pareto_rank, ranks_best_first,
    weighted_rank_aggregation,
};
pub use panel::{
    Decision, DecisiveOutcome, LightPanel, PanelStats, ValAggregate, bootstrap_ci_delta,
    compute_light_panel, compute_panel, decisive, kendall_tau, mrr_h, outlier_ratio,
    outlier_ratio_per_sample, pearson, phi, polarity_factor, pwrc_proxy_weighted_rank,
    pwrc_sa_st_auc, ranks, rescale_logistic, sa_st_curve, spearman, two_sided_p, z_rmse,
    z_rmse_per_sample,
};
pub use significance::{
    PairwiseCell, SigOutcome, SignificanceMatrix, pairwise_cluster_bootstrap_matrix,
    pairwise_mrr_matrix, pairwise_wilcoxon_matrix,
};
pub use special::{student_t_quantile, student_t_upper_tail};
pub use uae_cov::{
    CovProbPairResult, CovarianceMetrics, UaeCovError, UaeRelativeLoss, covariance_eval,
    covariance_prob_pair_comparison, uae_relative_loss,
};
pub use wilcoxon::{WilcoxonError, WilcoxonResult, wilcoxon_signed_rank};
pub use within_source::{
    PanelWarnings, SourceCorrelation, WithinSourcePanel, diagnose_panel_warnings,
    within_source_panel,
};
