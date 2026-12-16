# Run and record held-out evaluations

Use the training split for fits and calibration, and validation for metric
choice, hyperparameters, early stopping, and report development. Reserve a
final test split for a frozen candidate and analysis plan. Freeze the dataset,
labels and split revisions, candidate and scorer, native-pixel preparation,
metrics, and the allowed result before opening the test scope.

Check reference families across datasets and releases, including crops,
distortions and alternate label views. Keep official roles. If a test result
or related inspection informs a change to the candidate, thresholds, or report,
record that use as development for the affected candidate lineage. Use an
independent split for the resulting confirmatory claim. A public diagnostic
can still be reported with its prior exposure and purpose.

## Follow the run from input to result

1. Resolve the authorized immutable dataset revision at the runner boundary.
   Use IMI for archive reads, decode, and input backpressure, and use the
   metric's declared native SDR or HDR ingress. Pass one reference group at a
   time where the metric supports prepared-reference reuse. Keep the
   [archive policy](https://github.com/imazen/imi/blob/main/imij-set/FORMAT.md#governed-held-out-scopes)
   with all image and table reads.
2. For a governed test, obtain host approval and a durable receipt before
   releasing protected bytes. Run with bounded memory and score-only output.
   Keep encoded bytes, decoded frames, labels, features, and per-pair results
   out of persistent caches, outputs, and logs. Finish the planned coverage
   or mark the attempt incomplete. Release only the approved summary.
3. For ordinary development data, use the current `score-pairs` and
   [zenfleet](RUNNING_JOBS.md) workflows when their persistence fits the
   dataset policy. `score-pairs` writes per-pair score sidecars, and
   regular fleet jobs can persist inputs and results. Use a purpose-built
   governed executor for protected runs. The governed executor and shared
   exposure ledger described here are proposed integrations.

For IQA, keep the viewing protocol, target scale and direction, codec or
distortion strata, and the reference grouping in the report definition.
Report in-place JND fidelity and side-by-side opinion scores on their own
terms. Freeze groups before opening test data. If estimating uncertainty by
resampling, resample reference families to retain within-family dependence.

## Keep one shared exposure ledger

Use a controlled audit service that writes append-only, metadata-only events
to a private store such as R2. Maintain a shared view across researchers,
LLM sessions, and job retries. Researchers and their LLMs can keep working
notes and use them to declare out-of-band inspections or result sharing.
Submit those declarations to the shared ledger with their source. Privileged
data access and result release should produce their own machine-written events.

Record the following at run or scope granularity.

| Record | What it records |
| --- | --- |
| Access decision | Server time and event ID, authenticated actor, study and run ID, requested purpose, exact dataset/split/label revisions and scope, frozen candidate and analysis revision, decision, and approval receipt for a grant. |
| Protected read starts | Scope and receipt before the first protected payload is served. A start is evidence of possible delivery. Retain failed or incomplete attempts. |
| Run closes | Run ID, outcome and coverage counts. Bind the metric configuration, ingress, and released report revision to the run. |
| Results released | Scope, approved output granularity and artifact identity, and audience. An aggregate seen by a model developer can influence later selection. |
| Exposure declared | Known out-of-band read, inspection, or shared result, source of the declaration, and affected study or candidate lineage. Append a correction if details change. |

Keep raw scores, examples, signed URLs, credentials, and full prompts out of
the audit records. Use opaque IDs where needed and restrict who can query
the ledger. Treat missing records and incomplete historical lineage as
unknown. A grant alone records authorization, and a release records what the
system made available to an audience.

The service should acknowledge grants only after durable storage. Use a
stable event ID and create-only writes so an interrupted client can retry
without overwriting an event. Reuse the receipt for the same authenticated
request. Stop the protected path if auditing is unavailable. Record a release
decision before making a result visible and reconcile an interrupted delivery
as uncertain. Give workers access to their scope and run only, and keep
ledger mutation privileges with the service. Keep the existing execution
ledger for job status and link receipts to it. Its completion rows do not
capture human or agent exposure.

## Why log exposure and limit feedback

Adaptive holdout research shows how feedback can influence subsequent
hypotheses and describes mechanisms that limit the information released.
A trace of exposure supports investigation and reporting, while validity
depends on the study design and feedback policy. Empirical work on Kaggle
observed little severe overfitting in the competitions studied, so treat
exposure history as evidence about a particular workflow rather than an
estimate of bias. [Holdout reuse](https://proceedings.neurips.cc/paper/2015/hash/bad5f33780c42f2588878a9d07405083-Abstract.html) ·
[The Ladder](https://proceedings.mlr.press/v37/blum15.html) ·
[Kaggle meta-analysis](https://papers.nips.cc/paper_files/paper/2019/hash/ee39e503b6bedf0c98c388b7e8589aca-Abstract.html)

Use a dataset manifest for intended uses and lineage, and use events for
actual access, runs, and releases. The ledger model follows the distinction
between artifacts, activities, and responsible agents in provenance work.
A reusable holdout needs an explicit feedback mechanism and its own
statistical justification. [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) ·
[W3C PROV data model](https://www.w3.org/TR/prov-dm/)

## Integrate with zenmetrics

Add an admitted dataset source at the input boundary of the existing scoring
pipeline. Reuse per-reference scoring and native HDR preparation. Keep
governed execution separate from the ordinary row-sidecar writer and attach a
release-controlled aggregate sink. Prototype with a single frozen dataset
runner before adding governed fleet dispatch. Pin the model, metric,
preparation, and calibration revisions in the result record. Prove exact
scores against a local oracle, rejection of training and warm-cache access,
and restart behavior with no governed disk artifacts.

For unrestricted tables, start with projected Parquet and internal Zstd.
Separate narrow labels and uncertainty summaries from wide features or
bootstrap replicates, and partition by access policy. Compare complete table
size, cold range reads, memory, and first-batch time before choosing an
alternative encoding. Keep raw numeric types, score directions, and null
masks consistent across storage experiments.
