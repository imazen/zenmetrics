# Running jobs on the zen job system

A practical, end-to-end guide to declaring work, bringing up a heterogeneous fleet (including your
**persistent on-prem box**), running it, reading results, and tearing down. It is honest about what is
production-proven versus what you supply (the **executor** for real encode/score work).

See [held-out evaluation](HELD_OUT_EVALUATION.md) for split admission,
exposure logging, and output rules for protected datasets.

---

## 1. The mental model — one queue, many interchangeable workers

```
  you ──declare──▶  manifest (DesiredJob[])  ──▶  R2 lease-queue  ◀── workers claim & execute
   (zenfleet-ctl)         ▲                          (one bucket)         (local / on-prem / burst)
                        │                               │                       │
                   coverage ◀── Parquet ledger ◀────────┴── content-addressed ──┘
                   (catalog)     (the truth)                blobs/<sha256>
```

- **Jobs are content-addressed.** A `JobId` is `sha256(kind + sorted inputs)`. Declaring the same work
  twice is a structural no-op — there is no "did I already run this?" bookkeeping.
- **The ledger is the truth, not the queue.** Every finished job writes a row to a columnar Parquet
  ledger in R2 (latest-wins on `(job_id, ts)`). Coverage, the dashboard, and the reconciler all read
  the ledger. A worker/box/queue/dashboard can die at any point and the run converges on restart.
- **The queue is an R2 conditional-write lease.** A worker claims a job by `PutObject` with
  `If-None-Match: *` on `claims/<job_id>` — exactly one worker wins, so no double execution.
- **Workers are interchangeable and provider-agnostic.** Adding or removing a tier never touches job
  logic. Workers are **pull-based**: outbound HTTPS to R2 only, so a NAT'd on-prem box is a
  first-class tier with no inbound ports.

### Job kinds (`zenfleet_core::JobKind`)
`Encode {codec,q,knobs}` · `Metric {metric}` · `ScoreFile {metrics, hdr, hdr_transfer}` ·
`Feature {regime}` · `FitCell {program_sha,data_sha,argv_sha,argv}` · `Diffmap {metric}` ·
`Resample {kernel,w,h}` · `Bake {view}`. Each has a
`profile()` giving its **resource class** (`CpuLight/CpuHeavy/CpuArm/Gpu/HighRam` — for capability
routing) and **GC regenerability** (expensive encodes are kept; cheap re-scores are an LRU cache).

`ScoreFile` is the no-re-encode whole-file scorer: one job = one source file + N pre-encoded
variant content-shas (`inputs`) + M metrics; the executor decodes the reference ONCE and scores
every metric for every variant (the `SourceSha` grouping made concrete). Manifests are built by
`scripts/jobsys/build_scorefile_manifest.py` / `build_scorefile_from_pairs.py`; write-back via
`scripts/jobsys/writeback_scores.py`. For HDR corpora see "HDR ScoreFile" below.

### Fit cells (Rev4 feature-potential transport)

`FitCell` carries the SHA-256 of a baked program archive (including the fit
executor, scripts and Rust binaries), a content-addressed data archive, and
the canonical JSON argv bytes. All three hashes enter the
job ID. `zenfleet-ctl declare-fits --spec <spec.json> --out <manifest.json>`
validates those hashes, rejects duplicate work, and attaches the
`fit-cell-v1` capability so an older executor cannot claim a fit. The worker,
store, and ledger handle these jobs exactly like other kinds; the executor
returns a tarred cell directory with `result.json`, the selected checkpoint,
and `fleet_receipt.json` containing per-file hashes. The fit image is a new
tag of the canonical `zenfleet-worker` package. The executor removes a cell's
scratch fit directory only after it has assembled the complete output bytes;
the worker then persists those bytes in the content-addressed store. The
verified input archive remains cached between cells. The image is built through
`scripts/jobsys/build_executor_image.sh` with `FIT_CELL_IMAGE=1`,
`ZEN_FIT_PROGRAM_TAR`, `ZEN_FIT_PROGRAM_SHA`, and `ZEN_WORKER_BIN` set.
Python, Rust binaries, and the fit program are present at image build time. The fit image is
Ubuntu 26.04 (glibc 2.43, the workers' userland) with glibc-dynamic fit binaries; results are
bit-identical across non-AVX-512 workers but differ from AVX-512 hosts (see the fleet-fits
prereg amendment).
`write_fit_build_meta.py` verifies every git-sourced crate against fetched
main/master commits and records workspace commits plus registry checksums.
The worker performs no boot-time installation. `scripts/jobsys/build_fit_spec.py`
adapts the registered P0 grid, and `pack_fit_data.py` archives only explicitly
named admitted input sets. A held-out set's byte-level packaging must be
entered in the owning exposure ledger before use.
Fit cells use the measured scheduling cost (400 s for H32, 1600 s for H128 cells; the hint is only
a packing estimate) and a fixed 24 h per-cell watchdog (`cell_deadline_secs`), because a fit's wall
time varies ~8x across worker CPUs (a P0 H128 cell is 9,010 s alone on one worker and 6-10 h under
contention). Set `ZEN_PASS_TIMEOUT` well above that (production used 30 days); a value such as 9000
would kill a running H128 cell.

**Leases.** A fit chunk is one multi-hour cell, so the worker renews the chunk's claim on a timer
(every `ZEN_CLAIM_TTL_SECS / 3`, only while the pending work contains a `FitCell`; the beat re-reads
the claim and writes only if it still names this worker, conditional on the ETag). The default TTL
(600 s) is therefore correct for fits: a live cell is never stolen, and a dead worker's cell requeues
after one TTL. `ZEN_CLAIM_TTL_SECS` / `ZEN_STALE_CLAIM_SEC` (forwarded by `lan_score_launch.sh`) still
set that dead-worker window. A requeue needs a worker that still serves the jobset.

Worker claim ownership also governs shutdown and progress writes: SIGTERM/SIGINT
release first reads the claim and deletes only when its second token names this
worker. Progress renewal checks that same owner and uses the read ETag with
`put_update`, just like the timer heartbeat. A failed CAS re-reads the claim
once: if it still names this worker, the lease remains held/in-flight and later
heartbeats continue. The colliding update does not publish its progress. A foreign
or missing owner on re-read disarms both the held lease and its matching in-flight
chunk; finishing a chunk disarms it too. A late result for an older chunk cannot
clear a newer in-flight chunk. Execution already in progress is not cancelled by this change.
Release uses a best-effort GET-then-DELETE protocol. Storage errors fall back
to TTL reclaim. Release also validates the timestamp as u64. The ownership check
and DELETE are separate storage operations: a steal between them can still be
deleted.

For an already stopped allocation, `release_owned_claim` exposes that same native
ownership guard as an operator tool. Set `ZEN_WORKER` to its unique identity and
use `just stopped-claim-release-build`, then run the built example with
`--run <run> --key <chunk-SHA> --expected-worker "$ZEN_WORKER" --confirm-stopped
--all-workers-quiesced`. The endpoint comes from `ZEN_R2_ENDPOINT` or `EP` and
credentials remain in the environment. Inspect the stopped container and exact
claim owner immediately beforehand, and quiesce every claimer for that run: the
existing release protocol is best-effort GET-then-DELETE, not conditional DELETE.
Verify disappearance afterward. This removes only the lease; it preserves all
ledger history, including failed attempts, and does not reset the retry limit.

**Drain caveat.** `drain: true` only stops workers from *starting* new passes; a pass that is already
running keeps claiming cells (fit jobsets that were drained still produced new DONE cells). To move
work to a newer jobset, declare the remaining cells there and let the old jobset's workers finish, and
never leave a claimed cell in a drained jobset: nothing will re-claim it. Run
`scripts/jobsys/fit_grid_coverage.py` (below) before declaring a grid finished.

**Tier cap on AVX-512 hosts.** Fit programs built before zensim main `322514dc` (tier parity) give
different bits on AVX-512 than on AVX2. `fit_cell_exec.py` refuses to run on a CPU with `avx512f`
unless `ZENSIM_MAX_TIER=v3` is set (unless the program sha is listed in `TIER_PARITY_PROGRAMS`), and it
records the effective tier in `fleet_receipt.json`; `harvest_fit_cells.py` rejects a recorded non-AVX2
tier for a program without tier parity. Receipts written before the tier was recorded are accepted and
reported as `unrecorded`.

**Harvest and coverage.** `harvest_fit_cells.py` verifies every DONE blob (blob sha, receipt, file
hashes, checkpoint, importance binding), reports jobs with more than one DONE row, and installs one copy
per cell: a local original is rescued, an installed fleet copy is never replaced, and a duplicate fleet
copy from another jobset must agree on the science fields or the install aborts.
`fit_grid_coverage.py --grid-manifest <registered grid> --jobset ...` proves the union of DONE cells
across jobsets equals the grid (960 P0 / 960 P2 / 210 D2) and lists every missing cell with its claim
owner and age, marking cells that no served jobset can run as STRANDED (with `--live-workers FILE`, a cell held by a running worker is IN_FLIGHT and a claim by a worker that is not running does not count; a cell with a failed ledger row that no served jobset can retry is FAILED: its claim reads done/total, so it needs re-declaration or an eligible native retry after stopped-owner release). Its exit 0 is the precondition
for the fleet-fits DONE report. `test_fit_tools.py` holds the negative controls for both scripts.
### By-construction TRAIN cells

The `byc` program profile pins the zensim script commit, source-file hashes,
columns and six prebuilt binaries. `pack_fit_data_v2.py --byc-root ROOT
--byc-score-root TRAIN_ROOT --byc-label ARM --out ARCHIVE` preserves both
frozen roots and their original absolute aliases; it does not rewrite receipts.
The regular FitCell executor calls `byc_cells.py run` with exactly one fold,
seed and worker thread, caps the SIMD tier to v3, and retains `refit/`,
`pred_*.tsv`, `byc_record.json`, `result.json`, label-read and exclusion ledgers.
Receipt verification checks the prediction hashes and fixed epoch-119 budget.

Before declaring scientific arms, replay a completed cell and compare prediction
bytes and checkpoint bytes after removing only `zentrain.repro` with the pinned
`bake_dial_refit strip` command. Harvest with `--byc-install-root STUDY/cells`;
local cells are never replaced. A compatibility alias keeps worker-side result
paths valid after installation. The `byc-fit-harvest` recipe stages beside the
study cells so the installer's atomic rename stays on the destination filesystem.
Each container serves one fixed root/jobset; its shared verified input cache can
be reused by other containers. Assign cell ownership before declaring work,
and check remaining work before any worker launch. `just byc-fit-check` runs
the transport refusal controls and existing fit-tool regressions.

Byc verification refuses an existing staging directory. A repeated verification
uses a fresh `--scratch` directory, preserving the previous files. Keep every
cell's `refit/` bakes for later evaluation; retain result blobs and staged
outputs through verified installation, and retain installed cells.

Fit subprocess bytecode caches are namespaced by program SHA. Program archives
fix source mtimes, so a shared timestamp cache can execute an earlier script
after an equal-length edit. The negative control reproduces that collision and
checks that a different program SHA executes the new source. Existing caches
are retained.

The dated by-construction replay evidence is indexed in
[`benchmarks/byc_fleet_2026-10-25.pointer.md`](../benchmarks/byc_fleet_2026-10-25.pointer.md).

### HDR ScoreFile (persisted-pairs HDR corpora, e.g. kadis-hdr)

`ScoreFile { hdr: true, hdr_transfer }` scores an HDR corpus through the job system instead of an
ad-hoc `score-pairs --hdr` chunk fleet. The executor decodes the reference and every variant to
**absolute-luminance nits** (PQ-PNG / PQ-JXL / PQ-AVIF / EXR via `hdr::decode_to_nits`) and applies
the exact per-metric feeding `zenmetrics score-pairs --hdr` uses (the shared layer in
`crates/zenmetrics-cli/src/hdr.rs` — one implementation, both callers):

| metric | HDR feeding |
|---|---|
| `cvvdp-gpu` | faithful linear planes, `DisplayTarget::hdr(1000)` |
| `butteraugli-gpu` | faithful umbrella `HdrScorer` (intensity_target = peak) |
| `cvvdp` (native CPU) | `to_cvvdp_rgb8` per-image-peak u8 |
| `zensim` / `zensim-gpu` | PU21 u8 shell + the **v1 u8-shell** feature row (372 `with-iw` on GPU) |
| `ssim2(-gpu)` / `iwssim(-gpu)` / CPU `butteraugli` | PU21/PQ u8 shell → `run_metric` |
| `dssim(-gpu)` | REFUSED loudly — no HDR path by design (external dssim-core transform) |

Declare a persisted-pairs HDR corpus with `scripts/jobsys/build_scorefile_hdr_pairs.py
<corpus_prefix_s3> <run_id>` (refs/ + dist/ + pairs.tsv layout → `jobs/<run>/{variants.tar,
variant_index.tsv, manifest.json[.gz], dist_sha_map.tsv}`; the sha map rejoins JSONL rows —
keyed `encode_sha` — to the corpus pairs rows and their per-cell q/knob identity). Launch
with `ZEN_CORPUS_PREFIX=<corpus prefix>` plus the usual `ZEN_VARIANTS_TAR_URI` /
`ZEN_VARIANT_INDEX_URI`. Verified end-to-end 2026-07-14 (EXR smoke corpus, CUDA box):
1 job × 2 variants × 5 metrics → 12 rows, all finite, 372-feature rows, zero errors.

Rules and gotchas:

- **Job identity**: `hdr`/`hdr_transfer` are `#[serde(default, skip_serializing_if)]` — SDR jobs
  serialize byte-identically to the pre-HDR schema (existing ledgers/ids untouched), while
  `hdr: true` correctly yields a DIFFERENT content-addressed id (different work).
- **`hdr_transfer`** is optional; absent = `pu-rescale` (the validated fleet setting). `"pq"` is
  the other accepted value.
- **Executor version gate** ⚠️: an executor image from before this feature (or built without the
  `hdr` cargo feature) doesn't know the flag. The new executor REFUSES `hdr: true` without its
  `hdr` feature; an *old* binary would silently score SDR — pin the executor image ≥ the version
  shipping the HDR arm before declaring HDR manifests.
- **Variant extensions matter in HDR** (`decode_to_nits` dispatches on extension): use a 4-column
  `variant_index.tsv` (sha, offset, size, **name**) so the executor can name range-GET temps with
  the member's real extension; persisted-pairs cells carry a distortion label (not a codec) in
  `cell.codec`.
- **Output rows** carry `"hdr": true` for provenance; zensim emits its metric row AND a `feature`
  row from the same u8-shell call, matching the SDR arm's shape (write-back unchanged).
- **Build**: while the codec siblings are mid-refactor, the executor builds codec-free via the
  lean `jobexec` feature: `cargo build --release -p zenmetrics-cli --no-default-features
  --features jobexec,hdr,cpu-metrics,gpu,gpu-cuda,gpu-cpu` (PQ-PNG decode additionally needs the
  `png` feature once zenpng settles; EXR works in every `hdr` build). `sweep` implies `jobexec`.
- **Parity**: `crates/zenmetrics-cli/tests/hdr_pair_parity.rs` + `jobexec::hdr_tests` lock the executor's values to the
  `score-pairs --hdr` feeding bit-exactly (CPU metrics; the GPU faithful paths reuse the same
  score-pairs primitives verbatim; live GPU parity measured 2026-07-14 — deltas 0 everywhere,
  cvvdp-gpu 4.8e-7 from atomic-f32 pooling order).
- **Decode-ahead**: the HDR variant loop prefetches + decodes variant *i+1* on a thread while
  scoring variant *i* (bounded to one nits buffer of readahead). Verified to emit byte-identical
  rows to the serial loop.

---

## 2. The executor contract  ⚠️ read this before running real work

The orchestration (declare → queue → claim → content-address → ledger → coverage → fleet → GC) is
**production-proven**. The thing that does the *actual* encode/score is a separate program you point
the worker at with `ZEN_EXEC`. The worker speaks one tiny contract per job
(`crates/zenfleet-worker/src/lib.rs::exec_command`):

| direction | payload |
|-----------|---------|
| **stdin** → executor | the `DesiredJob` as one JSON object, then EOF |
| executor → **stdout** | the job's **output bytes** (these are content-addressed to `blobs/<sha256>`) |
| exit code | `0` = success · non-zero = deterministic FAILED row (with `error_class`) · spawn failure = transient (retried) |

A `DesiredJob` on stdin looks like:
```json
{"kind": {"kind": "metric", "metric": "cvvdp"},
 "inputs": ["aa43…sha256…", "bb91…sha256…"],
 "cell": {"image_path": "corpus/img-00001.png", "codec": "zenjpeg", "q": 80, "knob_tuple_json": "{}"}}
```

**What ships today:** the synthetic executor `ZEN_EXEC=/bin/cat` honors the contract trivially (echoes
the job JSON back as the "output"). It proves the whole pipeline end-to-end — declare, claim,
content-address, ledger, coverage, multi-provider concurrency — **without doing real work**. Every
live proof in this repo (including the 3-provider run) used it.

**The real executor now ships: `zenmetrics jobexec`.** It honors the contract: reads the `DesiredJob`
on stdin, resolves the source (local / `s3://` / `$ZEN_CORPUS_PREFIX` via s5cmd), and for an `encode`
job emits the encoded bytes, for a `metric` job re-encodes the cell + scores it (`run_metric`) and
emits a JSON score row. Codecs: zenpng/zenjpeg/zenwebp/zenavif/zenjxl. Metrics: CPU ssim2/butteraugli/
zensim today (GPU metrics return a clear "needs a GPU build" error — they want a GPU build + tier).
Proven end-to-end through the real worker (encode + score → content-addressed blob, blob sha == output_sha).

**It is baked into a ready image: `ghcr.io/imazen/zenfleet-worker:exec`** (the worker base +
`zenmetrics` + the `zenfleet-exec` shim; `ZEN_EXEC` defaults to the real executor). Set
`ZEN_WORKER_IMAGE=ghcr.io/imazen/zenfleet-worker:exec` on any tier to run real jobs — or better, source
`scripts/jobsys/fleet.env` and use `$ZEN_FLEET_IMAGE_CPU` (the single source of truth). ⚠️ The
deprecated splinter name `zenfleet-worker-exec` is BANNED by the ghcr guard — variants are TAGS on the
canonical `zenfleet-worker` package (`:exec`, `:exec-gpu`), never new package names (see
`docs/GHCR_PACKAGES.md`). Ensure `zenfleet-worker` is public (GitHub → imazen packages → visibility →
Public) so fleet boxes pull credential-less. Rebuild with `scripts/jobsys/build_executor_image.sh` after
changing the executor. `scripts/jobsys/example_executor.py` remains a template if you'd rather write your own.

---

## 2b. Choosing the object store: `ZEN_STORE` (the LAN store is the DEFAULT)

Everything above says "R2", but the job system is store-agnostic: any S3-compatible
endpoint that supports conditional `PUT If-None-Match: *` (the claim lease) works. The
operator-side selection is resolved by `scripts/lib/s3env.sh` (shell) /
`scripts/lib/zen_s3env.py` (Python) — the single owner of endpoint+credential
resolution; never re-derive an endpoint in a new script:

| selection | store | credentials |
|---|---|---|
| **nothing set (DEFAULT)** | **the LAN store** | `ZEN_S3_ACCESS_KEY_ID`/`ZEN_S3_SECRET_ACCESS_KEY`, or `~/.config/zen/lanstore.env` (override path with `ZEN_S3_ENV`) |
| `ZEN_STORE=r2` | Cloudflare R2 (derived from `~/.config/cloudflare/r2-credentials`) | R2 creds, scoped temp mints for workers |
| `ZEN_S3_ENDPOINT=<url>` | that endpoint verbatim | as the LAN row |

**The default INVERTED on 2026-08-10 (user directive): it used to be R2.** Consequences
you must internalize:

- **A script that selects nothing now writes to the LAN store.** Anything that launches or
  feeds CLOUD boxes must pass `ZEN_STORE=r2` — cloud boxes cannot route to the LAN.
  `ZEN_STORE=r2` deliberately outranks an ambient `ZEN_S3_ENDPOINT`, so it is a reliable
  one-liner escape hatch: `ZEN_STORE=r2 bash scripts/jobsys/launch_fleet.sh …`.
- **Never gate on "is `ZEN_S3_ENDPOINT` set" again.** That test silently inverted when the
  default flipped — under the new default the variable is empty while `EP` points at the
  LAN. The resolver exports `ZEN_S3_STORE` (`lan`|`r2`|`explicit`) and
  `ZEN_S3_CLOUD_REACHABLE` (`1`|`0`); **branch on those.** `launch_fleet.sh` and
  `pool_launch.sh` were converted; set `ZEN_S3_CLOUD_REACHABLE=1` only once the LAN store
  is genuinely published to the internet.
- **A cron or long-lived wave pinned to one store must SAY so.** The `refresh_snapshots.sh`
  cron is pinned `ZEN_STORE=r2` while its pools are R2-based — a LAN snapshot for an R2 pool
  is unreadable to its workers. Flip it with the pools' next generation, not before.
- **Non-interactive shells do NOT inherit the shell profile.** `~/.bashrc` exports
  `ZEN_STORE=tower` + the lanstore env for interactive use, but cron and `bash -c` skip
  `.bashrc` entirely. The resolver's own built-in default still yields the LAN store there;
  the ~20 scripts that inline `os.environ.get("ZEN_S3_ENDPOINT") or <R2 fallback>` instead
  of calling the resolver will still fall back to R2 in those contexts. Converting them to
  the resolver is the outstanding work — see the tracking note in
  `docs/status/lan-storage-2026-08.md`.

Rules:

- **Default-unset = zero behavior change.** In-flight runs and their creds are untouched;
  cutover applies to NEW declares only.
- **Workers are already endpoint-agnostic** — they receive `ZEN_R2_ENDPOINT` + `AWS_*` by
  injection at launch. Launchers that source `s3env.sh` inject the resolved `$EP`, so the
  fleet follows the operator's selection with no worker-side changes.
- **Cloud tiers cannot use a LAN store** (it is not reachable from Hetzner/vast/Salad and
  never will be — no inbound ports to the LAN, by design). `launch_fleet.sh` refuses loud
  if `ZEN_S3_ENDPOINT` is set while cloud tiers are requested; the cloud-only launchers
  (`pool_launch.sh`, `hetzner_*`, `gpu_*` vast launchers, `loo_fleet.sh`,
  `launch_backfill.sh`) stay pinned to R2 regardless of the env, so a stray operator
  variable can never strand a paid fleet. Choose per RUN: LAN-resident fleets (household
  boxes + local) on the LAN store; cloud-burst fleets on R2.
- On a LAN store there is no temp-cred mint (that API is R2-only): LAN workers receive
  the store credential directly (trusted segment), and `ZEN_CORPUS_AWS_*` stays unset —
  corpus reads fall back to the ambient cred, which covers all buckets there.
- Bucket names are identical on every store (`zentrain` / `codec-corpus` / `zenfuzz`),
  so `s3://…` paths are portable; only the endpoint swaps.

## 3. Prerequisites (one-time)

- **Built CLIs on the workstation:** `cargo build --release -p zenfleet-worker -p zenfleet-ctl`
  (gives `target/release/zenfleet-ctl`, `zenfleet-worker`, `zenfleet-gc`).
- **R2 root credentials** at `~/.config/cloudflare/r2-credentials` (used only on the workstation to
  mint scoped creds + upload the manifest — never shipped to a worker box).
- **The public worker image** `ghcr.io/imazen/zenfleet-worker:latest` (multi-arch amd64+arm64, built by
  `.github/workflows/jobworker-image.yml`). Pulls credential-less.
- For burst tiers: `hcloud` (Hetzner), `vastai`, or the Salad key at `~/.config/salad/credentials`.
- `aws` CLI v2 + `s5cmd` on the workstation (for manifest upload + ledger reads).

---

## 4. Declare the work

A spec is items × metrics. Each item is one (source image, codec, quality, knobs) cell plus the
`encode_sha` (content id of the encoded variant). `zenfleet-ctl declare` expands it into a manifest.

```bash
cat > /tmp/spec.json <<'JSON'
{ "items": [
    {"image_path":"corpus/img-00001.png","codec":"zenjpeg","q":80,"knob_tuple_json":"{}",
     "encode_sha":"<sha256 of the encoded variant>"},
    {"image_path":"corpus/img-00002.png","codec":"zenjpeg","q":80,"knob_tuple_json":"{}",
     "encode_sha":"<sha256>"}
  ],
  "metrics": ["cvvdp"] }
JSON

target/release/zenfleet-ctl declare --spec /tmp/spec.json --out /tmp/manifest.json
```

- Declaring is **idempotent** — re-declaring already-done work expands to the same `JobId`s, which the
  ledger reports as `done` (zero new work).
- `q5–q60` matter as much as `q60–q100` for web-focused codecs — sweep the low-q range with equal
  density (repo rule).

### 4b. Plan-driven sweeps: declare from the codec's planner

All five zen codecs own their sweep spaces (zenjpeg `zenjpeg::encode::sweep`, zenavif
`zenavif::sweep`, zenjxl `zenjxl::sweep`, zenwebp `zenwebp::sweep`, zenpng `zenpng::sweep` —
curated provenance-stamped axes, resolved-state fingerprint dedup, validity filtering,
main-effects-first ordering, budget ladder; zenpng is all-lossless and rides the q=0 sentinel).
Cross-codec contract + per-codec axis/scalar inventory: **`docs/PLAN_SWEEPS.md`**. There are
TWO ways to execute a plan (plus the vast.ai chunk-fleet path, which carries the same per-cell
identity in plan-mode input parquets — PLAN_SWEEPS.md §3); choosing the wrong one re-creates
the "100k AVIF encodes never finish" problem:

| | chunk mode | job-system mode |
|---|---|---|
| entry | `zenmetrics sweep --codec zenjpeg --plan rd_core\|modes_full` | `--plan … --dry-run --emit-cells cells.jsonl` → `zenfleet_ctl::declare_encodes` |
| unit of retry | (image × whole plan) | one cell (content-addressed `JobId`) |
| completion | chunk bookkeeping; a dead box redoes its chunk | declare → gap → run → re-reconcile; converges across any number of partial passes |
| right for | GPU-metric fleet runs that finish in one pass | big/expensive sweeps (AVIF-class) that will not |

Both carry the SAME per-cell identity — `{"cell":"<stratum-id>","fp":"<fingerprint>","plan":"<name>"}`
in the TSV/parquet `knob_tuple_json` column and in `JobKind::Encode.knobs` (hashed into the `JobId`).

```bash
# Emit the declare manifest (no encodes run; q must be integer-valued — CellId.q is i64):
zenmetrics sweep --codec zenjpeg --sources corpus/ --q-grid 5,10,...,95 \
  --plan modes_full --plan-budget 1824 --dry-run \
  --emit-cells /tmp/cells.jsonl --output /tmp/plan.tsv
# -> /tmp/plan.plan.json   (audit manifest: alias merges, invalid strata, budget drops)
# -> /tmp/cells.jsonl      (one EncodeDeclareItem per source × cell)
# Then declare: zenfleet_ctl::parse_emit_cells + declare_encodes -> DesiredJob[] -> gap -> manifest.
```

**The executor contract for a plan cell** (`zenmetrics jobexec` AND the sweep runner's
plan-identity tuple path, knobs JSON containing `"plan"`):

1. Parse `{cell, fp, plan}` from the cell's `knob_tuple_json`.
2. Reconstruct the config from the **self-describing** stratum id (per codec:
   `config_from_cell_id` for zenjpeg/zenavif, `variant_from_cell_id` for
   zenjxl/zenwebp/zenpng — lossless grammar, documented at each function); no plan spec,
   budget, or q-grid is needed to re-execute a stored job years later.
3. Verify `fingerprint(&config) == fp` (`sweep::plan::resolve_verified`). Mismatch = deterministic
   FAILED row — the id-grammar drift tripwire; never a silently wrong encode.
4. Encode; stdout = the encoded bytes (content-addressed to `blobs/<sha256>` by the worker).
   `metric` jobs on plan cells work the same way (they re-encode via the same path, then score).

The grammar is additive-only (see `config_from_cell_id` docs in zenjpeg); its roundtrip test
enforces that every id the planner emits parses back fingerprint-exact. The two documented
non-self-describing cases (`custom` table bytes, content-hashed boundary-RD knobs) are rejected at
declare time, not discovered at execute time.

---

## 5. Bring up the fleet

`scripts/jobsys/launch_fleet.sh` brings up any mix of tiers on one queue. It mints scoped temp creds,
uploads the manifest, and (this is the trick) starts the run **paused**, brings every tier up, then
**resumes** so they race from a standing start — and gives each worker a **per-worker shuffled
manifest** so the lowest-latency node doesn't monopolize the lease-queue.

```bash
# args: N_JOBS  HETZNER_X86  VAST  HETZNER_ARM  SALAD          (SPENDS MONEY on the paid tiers)
bash scripts/jobsys/launch_fleet.sh 120 1 0 0 1   # local + Hetzner-x86 + Salad = 3 providers
```

This is exactly the configuration proven on 2026-05-30: ledger DONE rows
`{local: 69, hetzner: 27, salad: 24}` = 120, exactly-once, fast node pulling more. Drop any tier to
`0`; the local tier always runs.

For **real work** set `ZEN_EXEC` to your baked executor before launching (default is `/bin/cat`).

### 5b. Epoch-sharded claiming (opt-in; kills claim contention + the stale-view re-work tax)

For a dedicated single-run fleet, set `ZEN_CLAIM_MODE=epoch-sharded` on every worker (or write
`{"claim_mode":"epoch_sharded"}` into the run's RunControl object — the control object overrides
worker config fleet-wide, which is also the safe way to flip an already-running fleet). Instead of
racing R2 leases, workers then re-shard the remaining gap at every wall-clock boundary
(`ZEN_EPOCH_LEN_SECS`, default 600): each pulls the ledger snapshot, reads the alive roster (tiny
per-epoch heartbeats under `claims/hb/`), and computes its own disjoint shard by rendezvous
hashing — deterministic, coordinator-free, and **zero claim traffic in steady state**. Leases stay
as the seam guard: cells whose ownership just moved (a box joined/died) are still claimed
per-cell, a not-yet-rostered joiner runs one lease-mode pass, and a worker that exhausts its shard
tail-steals peers' remaining cells lease-guarded (`--no-tail-steal` to have it drain out instead).
Exactly-once remains ledger-enforced exactly as in lease mode. Requirements: the chunked path
(default), `--claims-r2-bucket` (heartbeat + seam-lease namespace), NTP-sane clocks, and **one
mode per run** — mixed modes stay correct but re-introduce the duplicate-work tax (the avifgen
encode run measured 3.6× under lease claiming with empty views). POOL mode keeps lease claiming
(sporadic per-run visits never build a stable roster). Gates: `zenfleet-core::epoch` unit tests +
`crates/zenfleet-sim/tests/epoch_shard.rs` (steady state = total work exactly == distinct cells, zero
leases; boundary takeover of a killed worker; steal-vs-owner duplicate bounds).

**Registered speed handicaps (weighted sharding).** Boxes are not interchangeable (the avifgen
attribution audit measured a ~5× per-box encode spread), so shards are sized by **registered
weights**: `fleet/handicaps.toml` — committed, measured, never auto-tuned — gives each worker
per-mode multipliers (`encode` keyed **per encoder type** with a `default` fallback, because
per-encode concurrency re-ranks boxes per type; `metric` for CPU-bound scoring; `gpu_metric`
for the card). Ownership becomes weighted rendezvous hashing (`−w/ln(u)` over the frozen pair
hash, pure-Rust `libm` so mixed x86/ARM fleets agree bit-for-bit): shares ∝ weight, a weight
edit moves only the delta share, `0.0` excludes a box from a mode entirely (role
specialization — it also blocks tail-steal for those cells), and a weightless/all-1.0 fleet
keeps the exact unweighted ownership. The registry is baked into the worker binary; precedence
is campaign `RunControl.worker_weights` (wholesale override, next-pass fleet-wide — use it for
any live-campaign change) > committed registry > 1.0. To register a box's row: run
`scripts/jobsys/handicap_typebench.sh` (times the registered per-type cell set through the
ordinary worker pass — minutes per row), normalize against the column's 1.0 reference box, and
commit with the run cited. Measured in `zenfleet-sim` (900 cells, 3 workers at 20/15/10
cells/epoch): uniform shards straggle 14 epochs apart with 450 idle cell-slots; correct
weights finish within 1 epoch, idle 45 (−90%), completion 30 → 21 epochs.

### 5c. Long view jobs (minutes to an hour per cell): what must be set (measured 2026-10-30, EVIF trade views)

The first gauntlet run of `declare_evif_trade.py` jobs (0.9-megapixel views, 5-20 minutes each) lost about
two worker-hours and then duplicated about 40 % of its work before these were set. None of them is visible in
a short-cell smoke.

- **Claim mode.** The `Dockerfile.evif` image sets `ZEN_CLAIM_MODE=epoch-sharded`, `ZEN_EPOCH_LEN_SECS=120`.
  A worker heartbeats only between chunks, so one chunk of 5-10 minute cells outlasts several epochs, the
  roster drops the busy worker and the other worker re-works its shard. Measured: 26 of the first 64 completed
  results had run on both hosts, 9 minutes apart, with byte-identical ledger objects. Write
  `{"paused":false,"drain":false,"claim_mode":"lease"}` into the run's control object (it overrides the image
  env at the next pass). After the switch, 35 results in 10 minutes were all distinct. Stop the workers and
  clear `claims/` first: the per-cell guarded claims epoch mode writes for the whole shard (2,755 objects within
  two seconds) block new workers for one TTL.
- **Lease TTL.** Lease renewal exists only while the pending work contains a `FitCell`, so a 600 s default
  lets a live 10-20 minute cell be stolen. Set `ZEN_CLAIM_TTL_SECS` and `ZEN_STALE_CLAIM_SEC` above the longest
  cell (6 h used). A dead worker's chunk then requeues only after the TTL: delete its `claims/chunk-*` objects
  once the worker is confirmed gone.
- **Pass timeout.** `ZEN_PASS_TIMEOUT` defaults to 1800 s (`fleet-entrypoint.sh`). A longer cell is killed at
  the boundary after all of its compute (`pass 1 rc=124`, cells reported `WorkerLost`). Set it above the
  longest cell (30 days used).
- **Staging limit.** `staged_output.rs` refuses a job that stages more than 1 GiB in total, 512 objects, or
  32 MiB in one object. A 0.9-megapixel trade view stages 1.15-2.29 GB. Declare such a view as several jobs
  (`declare_evif_trade.py --split MIN_PIXELS:PARTS`: disjoint family subsets) and let the executor stop a run
  that outgrows the limit instead of failing after the compute (`evif_trade_exec.py`). Parts of the same
  views stage 0.08-0.62 GB. A view run whole and as parts gave identical ledger rows (927 keys, two views).
- **Admission.** Concurrency is 75 % of `ZEN_MEMORY` divided by the per-job `peak_mem_bytes` hint, not the
  core count: a 2.3 GB hint under a 14 GB cap ran 4-5 jobs on 14 cores. Size `ZEN_MEMORY` from the hint, or
  replace the hint with a measured RSS (pilot peak RSS was 0.37 GiB for views up to 262 k pixels).
- **Start every worker of a run together.** A worker plans its chunk boundaries once per pass from its own ledger
  view, then claims chunk ids in manifest order; peers that planned from the same view draw the same ids and exclude
  each other. A worker that joins after flushes, or re-plans at the end of its pass, draws different ids and re-runs
  cells that peers have in flight but have not yet flushed. Measured on the 2,755-job gauntlet run: 143 of 2,898 ledger
  rows (4.9 %) were duplicate executions (80 from one worker added 53 minutes in, 42 at the tail, 21 from the epoch-mode
  era); three workers started within six minutes, with no flush in between, produced none. To change a fleet, stop and
  relaunch all workers together.
- **Flush latency.** A chunk (about 40 cells at the default 300 s target) reaches the ledger only when all of its cells
  are done. With 3 slots and 20-minute cells the first flush came 2.3 hours after launch, and a stopped worker loses
  every finished cell of its unflushed chunk. Lower `ZEN_CHUNK_WALL_SEC` for long cells (120 here) and keep the
  completed-result count in the store (not the ledger) in the progress record.

---

## 6. The persistent on-prem tier

An always-on box behind NAT is the **persistent, outbound-only** tier. Because workers are
pull-based it needs **no inbound ports / port-forward / tunnel** — only outbound HTTPS to R2.

**Shape of the enrollment**, in three steps:

1. **On the workstation**, mint a scoped credential and print the container command for a given run.
   The root key never reaches the on-prem box: the helper mints a short-lived, prefix-scoped,
   object-read-write R2 credential, uploads a shuffled manifest, and prints a ready-to-paste
   `docker run` (plus the equivalent fields for a NAS appliance's container UI).
2. **On the on-prem box**, run that container. `Repository:`
   `ghcr.io/imazen/zenfleet-worker:latest`; `Network:` `bridge` (no published ports);
   `Restart policy:` `No` — the worker drains its share of the run, then exits cleanly. (It is
   *run-scoped*: it works one run's manifest and exits. To run another job, start it again with the
   new run's variables. A persistent always-on daemon that auto-discovers new runs is a future
   enhancement.) Variables are each `-e KEY=VALUE` the helper printed (`AWS_*`, `ZEN_R2_ENDPOINT`,
   `ZEN_BUCKET`, `ZEN_RUN`, `ZEN_MANIFEST_URI`, `ZEN_PROVIDER=lan`, `ZEN_WORKER`, `ZEN_EXEC`,
   `ZEN_CONTROL_KEY`, optional `ZEN_CAPABILITY`).
3. **Verify from the workstation:** `bash scripts/jobsys/fleet watch <RUN>` — you'll see
   `provider=lan` rows appear alongside the other tiers.

> **The enrollment helper and this site's concrete steps live in the private `imazen-private/homefleet`
> repo** (`zenmetrics/RUNNING_JOBS_ONPREM_TIER.md`), because they carry host-specific values. Nothing
> about the job system needs them — any box that can run the container and reach R2 is this tier.

**Persistent credential (optional):** to avoid re-minting weekly, create a long-lived R2 API token in
the Cloudflare dashboard (R2 → Manage API Tokens → *Object Read & Write*, scoped to the bucket) and
set `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY` from it (drop `AWS_SESSION_TOKEN`). Still never the
root key.

**Real executor on the on-prem box:** the stock public image only carries the synthetic `/bin/cat`
path. For real encode/score work, bake your executor into a worker image (FROM
`ghcr.io/imazen/zenfleet-worker`, `COPY` your executor in), push it, and point `ZEN_WORKER_IMAGE` /
the container's repository at it with `ZEN_EXEC=/path/to/executor`.

---

## 6b. Wall time: how the fleet divides work, and what it costs when it divides it wrong

**The claim unit is a CHUNK, and every worker must draw the same chunk boundaries or the
claim excludes nobody.** This section exists because for months it did not.

### What went wrong (MEASURED, `avifaom-enc-20260830`, 2026-08-30)

`BoxBudget::pack_chunks_lpt` sorted the gap by descending cost (deterministic, fine) and then
closed each chunk when `Σcost / self.max_concurrent(mem, threads)` reached the target — and
`max_concurrent` is a property of **the box doing the packing**. Its doc claimed "every worker
forms identical chunks and the per-chunk claim remains exclusive"; that held only on a
homogeneous fleet. On the three LAN boxes it produced chunks of **19 / 41 / 82 cells**, so no
two workers ever computed the same `chunk_id`, every `claim_or_steal_r2_key` succeeded, and
boxes redundantly re-encoded each other's in-flight cells:

| measurement | value |
|---|---|
| wall clock | **12.09 h** (05:27:31Z → 17:33:05Z), 3 boxes |
| fleet box-time idle (10-min resolution) | **18.17 of 37.00 box-h = 49.1 %** |
| — whole fleet down (operator loop: rebuild → requeue → relaunch → 10-min poll) | 12.50 box-h |
| — **≥1 box working while others idle (scheduler-addressable)** | **5.67 box-h** |
| executions vs distinct cells | 184,302 / 126,000 = **1.463×** |
| — concurrent duplicates (2nd box on a cell another was encoding, ≤900 s apart) | **36,068 executions over 24,695 cells = 19.6 % of all work** |
| — legitimate cross-generation retries after a pardon | 22,234 |
| the same wave's 312-cell remainder round | **1.990×** redundancy (621 executions / 312 cells) |

The remainder number is the important one: **the smaller the gap, the worse per-box packing
gets**, because a remainder that fits in one box's chunk gets packed whole by all three.

### What ships

`BoxBudget::pack_chunks_lpt_uniform` (zenfleet-core `schedule.rs`), used by the chunked path:

1. **Fleet-uniform boundaries.** The close test uses `FLEET_REF_CONCURRENCY` (a constant, 8),
   never the local box's fan-out. Identical `chunk_id`s everywhere ⇒ the claim excludes again.
   **Execution concurrency is unchanged** — cells still run under `can_admit`, so each box
   still saturates its own cores inside its own RAM envelope. Only the *claim granularity*
   became uniform.
2. **A gap-relative cell cap** — no chunk exceeds `max(gap_len / TAIL_SPREAD, MIN_CHUNK_CELLS)`
   cells (64, 4). Inert on a large gap (the cost target closes chunks first); as the gap
   drains it keeps ≥ 64 claimable chunks in front of the fleet, so the tail spreads instead of
   hiding inside one box's claim. Expensive cells are already isolated by the cost target
   (a cell costing ≥ target is its own chunk), so the floor only ever groups cheap cells.
3. **`skipped > 0` is no longer "idle".** `fleet-entrypoint.sh` counted any `done=0` pass
   toward `ZEN_IDLE_PASSES` and exited. But `skipped=N` means *the gap is non-empty and every
   chunk in it is claimed right now* — the box should wait, because the moment a claim resolves
   the work is its to take. Counting it as idle is what emptied the fleet during the tail. A
   genuinely finished run still has `skipped=0` and still exits.

Exactly-once and resumability are untouched: this changes only how the gap is *grouped*.
Claim semantics, the ledger's latest-wins reduce, and DONE-row idempotence are unchanged, and
chunk ids are re-derived from the gap every pass, so any partial pass still converges.

Escape hatches (fleet-WIDE only — setting one on a single box re-creates the collapse):
`ZEN_CHUNK_UNIFORM=0` (old per-box packing), `ZEN_CHUNK_REF_CONCURRENCY`, `ZEN_CHUNK_TAIL_SPREAD`.

### Predicted saving (simulated on the measured profile before writing the code)

`scripts/jobsys/fleet_walltime.py` reconstructs the profile from the live ledger (chunk
sidecar mtimes are the completion instants; **ledger row `ts` is the pass clock, not the cell's
completion time — never use it for durations**), and `scripts/jobsys/fleet_schedule_sim.py`
replays it through each candidate:

```
whole wave (176,332 cells, 22.54 core-h, ideal 7.51 h on 3 boxes)
  per_box_chunks (shipped)   redundancy 1.463   makespan 10.99 h
  uniform_chunks             redundancy 1.000   makespan  7.51 h   -3.48 h (31.6 %)
  uniform_spread (ships)     redundancy 1.000   makespan  7.51 h   -3.48 h (31.6 %)

312-cell remainder (5.78 core-h, ideal 1.93 h)
  per_box_chunks (shipped)                   makespan 2.921 h  (1.51x ideal)
  uniform_chunks                             makespan 1.997 h  (1.04x ideal)
  uniform_spread (cap = gap/64, floor 4)     makespan 1.934 h  (1.00x ideal)
```

The spread lever adds little to the *aggregate* number (176k cells balance trivially across 3
boxes at any chunk size) — its value is entirely in the remainder, which is where the measured
5.67 idle box-hours actually accumulated.

### Measured A/B on the fleet (same three boxes, back to back)

| | BEFORE — per-box packing | AFTER — fleet-uniform |
|---|---|---|
| gap | 312 cells | 59 cells |
| executions / distinct | 917 / 312 = **2.939×** | 59 / 59 = **1.000×** |
| work split per box | 312 / 312 / 293 — every box did the whole gap | 24 / 8 / 27 — disjoint, sums to exactly 59 |
| chunk sizes | 19 / 41 / 82 (differs per box) | 4 ×14 + 3 ×1, **identical on every box** |
| contended pass | box drains out (`done=0` counted idle) | `skipped=8` → keeps polling (pass 38) |

Exactly-once held: 59 executions for 59 cells, no cell twice, all three boxes contributing.
The prediction was conservative — real per-box redundancy on a small gap (2.939×) is worse
than the whole-wave average the simulation assumed (1.463×). Full record:
`benchmarks/fleet_walltime_aom_2026-08-30.md`.

**Sidecar names are not an archive.** Chunk sidecars are keyed
`pass-<worker>-<pass>.chunk-<chunk-id>`, so the same worker re-running the same chunk in a
later generation OVERWRITES the earlier file. Current truth is unaffected — the uploaded
`ledger_snapshot.parquet` is the durable done-set, which is exactly what `compact --upload`
is for — but do not treat the sidecar set as a historical record (the wave's raw row count
fell 228,059 → 221,276 across a requeue round for this reason).

### Not the scheduler's fault, and much bigger: the operator loop

12.50 of the 18.17 idle box-hours were the **whole fleet down** between generations —
image rebuild → `requeue` → `compact` → relaunch, plus a 10-minute poll interval, ×5 rounds,
including one 2.06 h window where the run had drained and nothing ran at all until the next
manual requeue. No claim scheduler can recover that. It is an orchestration problem (auto
pardon-and-relaunch on drain, and a completion beacon instead of a poll), tracked separately.

## 7. Monitor

- **Dashboard (no SSH):** the Railway control plane at
  `https://zenfleet-dash-production.up.railway.app` (Basic-Auth). Live fleet per worker, progress per
  kind, cost, failure drill-down, result peek, GC dry-run, pause/drain/resume, Kill.
- **CLI:** `bash scripts/jobsys/fleet watch <RUN>` — claims taken + ledger DONE rows grouped by
  provider (proves which tiers are concurrently working the queue).
- **Coverage:** `target/release/zenfleet-ctl catalog --manifest /tmp/manifest.json --ledger <ledger.parquet>`
  — done/poison/gap per codec×metric.

---

## 8. Get results

- **Scores / outputs** are the **content-addressed blobs** at `s3://$BUCKET/$RUN/blobs/<sha256>` and
  the **ledger** Parquet rows (`s3://$BUCKET/$RUN/ledger/*.parquet`) carrying `(job_id, provider,
  status, output_sha, …)`. Read the ledger with pyarrow, or peek a blob in the dashboard.
- **Coverage in one query** (`zenfleet-ctl catalog`) tells you exactly which cells are done; `gap` emits
  the not-yet-done subset so you only ever enqueue the remainder (idempotent by construction).

---

## 9. Tear down & garbage-collect

```bash
bash scripts/jobsys/teardown_fleet.sh <RUN>   # deletes every paid box for this run, by label; Salad group; local container
```
- Or use the dashboard **Kill** (same label selector) / **Stop-spend** (hard budget cap auto-tears-down
  paid tiers, free keeps draining).
- **GC** with `zenfleet-gc` (dry-run by default; `--execute` to delete). Reachability GC refuses to delete
  referenced blobs and refuses to auto-delete unreferenced *irreplaceable* blobs (it surfaces them);
  cheap-regenerable blobs are an LRU-capped cache. Always preview the dry-run first.

**Teardown verification (do every time):** `hcloud server list -l group=<RUN>` empty, Salad group gone,
no stray containers — and your own `zen-arm-dev` / unrelated boxes untouched.

### 9b. Restart-loop on clean drain (found + fixed 2026-09-03)

`scripts/jobsys/lan_score_launch.sh` workers used to launch with `--restart unless-stopped`. The
worker's own drain-exit (`fleet-entrypoint.sh`, both the `ZEN_IDLE_PASSES` and `ZEN_MAX_MIN`
paths) is a clean `exit 0` with nothing after it in the script — and `unless-stopped` restarts a
container on **any** exit until it is explicitly `docker stop`/`rm`'d. So once a run's manifest
went COMPLETE, its worker looped forever: exit clean, restart, re-fetch the manifest, repeat —
burning box time for zero work with no error anywhere to notice. Found on **10 containers across
3 hosts** (local/r7900x/tower), up to **7,457 restarts** on one, every one reporting `done=0`.

**Fixed**: the launcher now uses `--restart on-failure:5`. Docker's `on-failure` policy restarts
a container only on a **non-zero** exit, so a clean drain (`exit 0`) now stays stopped, while a
genuine crash/hang/fail-fast (`fleet-entrypoint.sh` exit 143/3/4/5) still gets bounded retries
instead of an infinite loop. This mirrors the policy already used for the Hetzner worker
(`crates/zenfleet-hetzner/src/cloud_init.rs`, `--restart=on-failure:5`); `launch_fleet.sh` /
`pool_launch.sh` / `hetzner_scorefile_launch.sh` were already on `--restart no` (foreground,
self-destroy-on-exit for paid boxes), so `lan_score_launch.sh` was the one outlier. Verified by
launching a worker against a confirmed-COMPLETE run with the fixed script: it drained in 8 passes
(~3.2s), exited 0, `RestartCount` stayed 0, and it was still `Exited` 30s later — plus a negative
control (`exit 1` under the same policy) restarted 5 times then stopped, confirming the policy
still gives real failures bounded retries rather than either extreme (never retry / retry
forever).

**When bringing up ANY worker container by hand** (outside these launchers), check what your
worker's clean-completion exit code actually is before picking a restart policy —
`unless-stopped`/`always` are only safe for a service that should *never* exit on its own;
anything that self-drains (every worker in this job system) wants `on-failure[:N]` or `no`.

**Spot-check for a stuck loop:** `docker ps -a --format '{{.Names}} {{.Status}}'` — many restarts
in a short window, or a `Restarting (0)` status, means a container is looping on a clean exit
under an always-restart policy. Cross-check the run before touching anything —
`zenfleet-ctl report --run <run>`: a live-gap of 0 means the run is done and the container is
safe to `docker rm -f`; a nonzero gap means real work may still be in flight.

Record: `benchmarks/avif_doe_plan_2026-09-01.md` §18 point 2 (the finding).

### 9c. TMPDIR discipline (ban RAM-backed tmp everywhere, 2026-09-05)

**Every worker launch MUST set `TMPDIR` to a disk-backed path — never leave it unset, and never
point it at a tmpfs mount.** `fleet-entrypoint.sh` writes its own scratch (pass output, pooled
manifests/runlists, ledger snapshots, the drain beacon) under `$TMPDIR`, and jobexec's
warm-process source cache (`jobexec.rs::src_cache_path`) resolves the same way via Rust's
`std::env::temp_dir()`, which reads `$TMPDIR` before falling back to `/tmp`. If a box's `/tmp`
happens to be a `tmpfs` (systemd's default `tmp.mount` unit does this on plain Ubuntu unless
masked) and `TMPDIR` is never set, every one of those scratch writes silently lands in RAM —
the 2026-08-06 ENOSPC incident's failure mode (`benchmarks/` — the between-pass sweep this
section's fix note references), just relocated from filling the disk to filling memory, on a
box that may be running other live work.

**Fixed**: `fleet-entrypoint.sh` now sources `tmpdir_discipline.sh` (baked alongside it in every
worker image — `Dockerfile` / `Dockerfile.executor` / `build_executor_image.sh` all COPY it) and
calls `check_tmpdir_discipline` before doing anything else. That function:

1. Fails loud (`exit 3`) if `TMPDIR` is unset — no silent fallback to bare `/tmp`.
2. Fails loud if `findmnt -T "$TMPDIR" -no FSTYPE` reports `tmpfs`.
3. Fails loud if `findmnt` itself is missing (same "baked tool must exist" contract as the rest
   of the entrypoint) rather than silently skipping the check.
4. Otherwise `mkdir -p`s `$TMPDIR` and proceeds.

Every internal `/tmp/...` path in `fleet-entrypoint.sh` was moved to `${TMPDIR}/...` so the check
has teeth — validating `$TMPDIR` and then still writing to hardcoded `/tmp` would leave the
"fix" enforcing nothing.

**Launchers set it**: `lan_score_launch.sh` bind-mounts a disk-backed host dir at `/scratch` and
exports `TMPDIR=/scratch` on every `docker run` — auto-detecting `/mnt/user/coefficient/scratch`
on a NAS box (tower) vs `$HOME/tmp/zfw-scratch` elsewhere, override with
`ZEN_TMPDIR_HOST_DIR`. `enroll_running_node.sh`'s systemd-managed worker unit (private
`homefleet` repo) does the same for the always-on LAN pool workers. A worker started by hand
outside these launchers needs the same `-e TMPDIR=... -v host:container` — the entrypoint will
refuse to boot without it, by design.

**Test**: `crates/zenfleet-worker/tests/tmpdir_discipline_test.sh` (`just test-tmpdir-discipline`,
wired into CI's `compile` job on `ubuntu-latest`) exercises unset / tmpfs (`/dev/shm`) /
disk-backed / missing-`findmnt` TMPDIR against `check_tmpdir_discipline` directly, hermetic (no
cloud, no GPU, no secrets, mounts nothing).

---

## 10. Complete worked example (synthetic — runnable today)

This runs the whole pipeline end-to-end against real R2 with the synthetic executor, costing a handful
of tiny R2 objects. It is the honest "it works" demo; swap `ZEN_EXEC` for a real executor to do real
work.

```bash
cargo build --release -p zenfleet-worker -p zenfleet-ctl
bash scripts/jobsys/demo_e2e_r2.sh          # declare→gap 4→0, converge, coverage, blobs+ledger+lease
bash scripts/jobsys/launch_fleet.sh 120 1 0 0 1   # 3 real providers concurrent (paid: Hetzner+Salad)
bash <on-prem enrollment helper, imazen-private/homefleet> <RUN>   # add the on-prem tier to that run
bash scripts/jobsys/fleet watch <RUN>          # watch DONE rows by provider
bash scripts/jobsys/teardown_fleet.sh <RUN>       # tear it all down
```

---

## 11. Checklist to run YOUR real job

1. **Corpus in R2 (read-only)** — corpus lives in `codec-corpus` (read-only); set `ZEN_CORPUS_BUCKET`
   + `ZEN_CORPUS_PREFIX` so `jobexec` resolves each `cell.image_path` to
   `s3://$ZEN_CORPUS_BUCKET/$ZEN_CORPUS_PREFIX/<image_path>` (falls back to `$ZEN_BUCKET` if
   `ZEN_CORPUS_BUCKET` unset; or use `s3://…`/local paths). Run output writes to the run bucket
   (`zentrain`), NOT the corpus — see the bucket roles in CLAUDE.md. `jobexec` fetches with s5cmd
   (read-only corpus cred `ZEN_CORPUS_AWS_*` when corpus ≠ run bucket).
2. **Executor + image — already built.** `zenmetrics jobexec` does real encode+score (§2), baked into
   the canonical `ghcr.io/imazen/zenfleet-worker:exec` (source `scripts/jobsys/fleet.env` →
   `$ZEN_FLEET_IMAGE_CPU`). Ensure that package is public so fleet boxes pull it. (Only write your own
   via `example_executor.py` + `build_executor_image.sh` if you need a codec/metric `jobexec` lacks.)
3. **Declare** the real spec (§4) — `items` of `(image_path, codec, q, knob_tuple_json, encode_sha)` ×
   `metrics` — and check coverage (`catalog`); enqueue only the gap.
4. **Launch** with the real image: `ZEN_WORKER_IMAGE=ghcr.io/imazen/zenfleet-worker:exec` (or just let
   `launch_fleet.sh` / the on-prem helper use `$ZEN_FLEET_IMAGE_CPU` from `fleet.env`) +
   `ZEN_CORPUS_BUCKET=codec-corpus ZEN_CORPUS_PREFIX=<your corpus prefix>` on `launch_fleet.sh` (§5)
   and the on-prem helper for that tier (§6). `ZEN_EXEC` defaults to the real executor.
5. **Monitor** (§7), **collect** scores/encodes from the ledger/blobs (§8), **tear down + GC** (§9).

## Planned: ~5-min chunking + async IO + resource bounds (user 2026-06-27)

Goal: combine cells into ~5-minute work-stealing claim units; make worker IO
async; bound peak memory to ≤75% of machine RAM and parallelism to ≤cores (no
oversubscription → no cache thrash). Land incrementally; each chunk CI-green;
smoke on a freed box before flipping any default.

- **Chunk 1 — DONE (`zenfleet-core` `00d1b39e`).** `schedule::BoxBudget::pack_chunks(&[JobCost], target_wall_sec)`
  groups cells into claim units sized to the box's envelope: chunk wall ≈
  `Σcost_sec / concurrency` (heaviest cell binds via `max_concurrent`, so heavy
  chunks auto-size small and never OOM). Pure + 5 unit tests. `JobCost {cost_sec,
  peak_mem_bytes, threads}`.

- **Chunk 2 — worker concurrency-under-budget + ~5-min chunk-claim — DONE + now the
  DEFAULT (`zenfleet-worker` `e17962ef`; LPT + default-ON).** `run()` early-returns
  (→ `run_chunked` → `execute_gap_chunked`) whenever `chunk_wall_sec > 0`, which is
  now the default: `ZEN_CHUNK_WALL_SEC` unset ⇒ 300s; set `ZEN_CHUNK_WALL_SEC=0` to
  opt into the serial per-cell path. The reconciler's gap is packed by
  `pack_chunks_lpt` (longest-processing-time-first — the heaviest cells land in the
  earliest chunks so no box finishes the light work and idles on a heavy tail) into
  ~`ZEN_CHUNK_WALL_SEC`-second
  units, **one R2 lease per chunk** (`claim_or_steal_r2_key`, the new string-keyed
  core of `claim_or_steal_r2`; chunk-id = `chunk-`+sha256 of member job-ids, so the
  claim is exclusive). A won chunk's cells run as **fresh processes** (one-shot
  `exec_command` → keeps the modes_full per-cell memory bound — see Known Bugs)
  under `BoxBudget::can_admit` (Σpeak_mem ≤ 0.75×`/proc/meminfo` MemTotal, Σthreads
  ≤ `available_parallelism`) via `std::thread::scope` + a shared-cursor/`InFlight`
  condvar admission loop (no tokio — that's chunk 3). Per-cell `cost_sec` =
  `JobKind::estimate_cost_sec` (rough resource-class × peak-mem proxy, floor 1s;
  refine from measured omni `encode_ms`); a missing `ResourceHint` falls back to
  512 MB / 1 thread. **Default 300s ⇒ the concurrent chunked path; `ZEN_CHUNK_WALL_SEC=0`
  opts into the serial per-cell path.**
  Idempotence/crash-recovery preserved: chunks are formed FROM the gap (the per-cell
  done-check still gates every cell), and a **durable per-chunk ledger sidecar** is
  written the moment a chunk finishes (`chunk_ledger_uri` inserts `chunk-<id8>`
  before `.parquet`), so a crash re-runs only the still-missing cells; the next pass
  folds the sidecars in and skips the now-Done cells.
  **Deliberately worker-side ONLY** — `declare_encodes` is UNCHANGED (the ledger
  stays per-cell content-addressed; chunking is purely a claim-level optimization,
  NOT a declare-side manifest change). Tests: zenfleet-core +2 (`estimate_cost_sec`),
  zenfleet-worker +6 (chunk-id stability, meminfo parse, sidecar-uri, host budget,
  in-process pack+run+idempotence, re-claim-skips-done, run() end-to-end chunked
  convergence over per-chunk sidecars). Follow-up: spot-fast-release of a chunk claim
  on SIGTERM (TTL stale-reclaim covers preemption today).

- **Chunk 3 — async IO.** Worker IO is all blocking `Command` (`aws s3api`/`s5cmd`):
  claim `crates/zenfleet-worker/src/lib.rs:181-199`, blob put/get `:128-150`,
  jobexec fetch `crates/zenmetrics-cli/src/.../jobexec.rs:124-187`, exec
  `:560-590`. Wrap in a tokio runtime + `JoinSet`; overlap a chunk's source
  fetches with the prior cell's encode/score/upload (prefetch the next cell while
  the current scores). No tokio in the worker today — introduce it scoped to the
  claim/exec loop.

Map provenance: Explore agent trace 2026-06-27 (file:line above). `BoxBudget`
admission logic (`can_admit`/`max_concurrent`/`recommend_concurrency`) already
exists + is tested but is only called by `provision.rs` (fleet sizing), never the
worker — chunk 2 wires it into execution.

## Benchmark observations

For native timing and memory experiments, use the [benchmark fleet workflow](BENCHMARK_FLEET.md). It uses the existing job system with explicit machine/domain/replicate identities and retains unsuccessful observations.

### Bounded steering engineering smokes

The `bounded-smoke` fit-program profile requires an explicit hashed source inventory.
Control cells carry `--local-smoke-budget` and an archive-bound smoke-only wall policy;
registered fits keep their existing caps. `steer_exact_smoke.py` uses FitCell transport
for synthetic geometry probes on explicitly hashed existing control weights, with no
optimizer or assessment labels. Its positive literal cap is at most900 seconds.
The separate result schema is always local-smoke and the archive-bound harvest
verifier refuses scientific installation. GNU `time -v` receipts are included in the
cell's hashed exports. `just steer-smoke-transport-check` covers identity/geometry,
cap/hash refusal and scientific-installation negative controls.

Bounded fit smoke timing stages its GNU-time file beside the cell destination.
The strict driver creates the fresh destination; after success, the executor
includes RESOURCE_USAGE.txt in the normal hashed exports. Failed timing stays
beside the destination for diagnosis; it does not authorize a retry.

A bounded S smoke may bind bounded_smoke_activation=smooth_hinge_tau_1_8
in its archive contract. Native inspection must report SmoothHinge; an ordinary
ReLU export or a scientific execution contract is refused on that path.

### Scientific STEER preparation

The `steer` fit-program profile binds an explicit source/data inventory and full120×50,000 budget. Its archive-bound activation declaration is checked against the native loader for both ReLU controls and fixed tau1/8 smooth models. Every such fit exports GNU-time resources beside the fresh destination; historical programs retain their prior path. This prepares artifacts only; registration freeze and launch remain separate coordinator actions.

The LAN launcher forwards `ZEN_NO_NEW_AFTER_EPOCH` to the worker container. A caller using this field must bind a worker whose pre-claim deadline guard is verified; the launcher does not infer a deadline or reboot a host. The STEER scientific image preserves the previously verified deadline-aware worker binary.

### Local content-addressed variants

For single-host preparation, existing encode-independent job kinds can take a
variant input such as `file:///data/artifacts/<sha256>.avif`. The path must be
absolute and the filename stem must match the SHA256 of the bytes. The native
executor verifies that binding before decoding and borrows the file; it never
removes the retained artifact. Relative paths, unhashed filenames and changed
bytes fail explicitly. Source paths and metric/display selections retain their
existing contracts. This uses the same `jobexec` scoring/map owners as stored
object inputs (`3594eff9`).


### Single-owner local backfill

On Linux with local blobs and a local ledger, `ZEN_LOCAL_FAIR_SCHEDULER=1`
opts the native chunked path into a single queue, capped at24concurrent jobs
and the existing box budget. Larger reservations receive alternating queue
opportunities among small jobs; admissibility can backfill past them. Jobs
retain their native identities, handler, content-addressed output and retry
policy. The default path and distributed claims keep their existing owners.
Do not use this option with multiple owners of one local ledger.

Supply measured resource hints. A hint that cannot fit the fixed memory,
core or configured VRAM budget is a configuration error. If
`ZEN_LOCAL_RESERVE_BYTES` is positive, admission additionally requires existing
reservations plus the candidate to fit current `MemAvailable` minus that
reserve. This deliberately double-counts already allocated memory; hints are
reservations, not universal allocation bounds. Keep an enclosing hard memory
scope and low priority. A temporary lack of headroom waits and rechecks.

Each completed row is written through the native Parquet serializer to an
adjacent temporary file, synced, atomically renamed to a full-digest `.cell-`
sidecar, then its directory synced. Publication retries the same row up to
three times without rerunning its producer. Counts advance after publication;
unrecoverable failure closes admission under the queue mutex and drains
already admitted jobs. Exact unresolved rows remain in synced
`.unpublished-` diagnostics. If storage also refuses those diagnostics, full
identities and the marker failure appear in the retained command log; reconcile
that failure before restarting. Interrupted temporary files remain evidence.

Restart refuses malformed or unresolved diagnostics. Supply their exact rows
through the native ledger after reconciliation; successful publication or
exact reconciliation archives the marker outside the active veto namespace,
preserving its contents. Existing eight-hex `.chunk-` files remain valid ledger
inputs. Include every retained sidecar in `--ledger-in`; the full-digest
namespace prevents new singleton rows from overwriting truncated names.

A frozen experiment that binds an earlier worker must retain its own binary
and acceptance evidence. This implementation does not retroactively upgrade
an already-running worker or its durability claims.


### Derived-data view declarations

`zenfleet-ctl declare-views --spec views.json --out manifest.json` uses the
existing `Bake { view }` job kind and normal worker/ledger/resource admission.
The schema1 spec contains nonempty `views`, each with `view`, `cell`, hashed
`inputs`, explicit nonzero `hint` resources and `requires` capability tokens.
The adapter refuses duplicate job identities: `CellId` metadata does not enter
JobId, so bind every result-affecting codec/quality/recipe choice in the view
or its hashed inputs. No fit-job kind or new public Rust API is introduced.

The private `e36-native-ladder-v1:` JSON view protocol carries a bounded
`deadline_seconds` (120..14400). Invalid bounds receive the short120s watchdog;
other bake views retain the existing cost-based watchdog. This lets a derived
view materialize a whole registered quality ladder without treating one scalar
operation's cost hint as its timeout. The executor still owns strict schema/
source/build validation and the worker owns scheduling, results and retries.
If an executor returns a small receipt for separately persisted expensive
artifacts, that receipt must bind their canonical content hashes and verified
locations; receipt regenerability never authorizes deleting those artifacts.

### Separately bound entrypoint

`lan_score_launch.sh` accepts paired `ZEN_ENTRYPOINT_HOST_PATH` and
`ZEN_ENTRYPOINT_SHA256` for an explicitly approved execution amendment. The
remote launcher verifies a canonical absolute executable regular file and its
SHA-256 before any Docker mutation, then mounts it read-only at
`/usr/local/bin/fleet-entrypoint.sh`. The image reference is unchanged. An
operator must bind the amendment separately and verify the created container
before releasing paused work. `just lan-entrypoint-test` exercises admission
and rejects missing, changed, non-executable and symlink inputs.

### Native FitCell claimants under a shared resource scope

For an owner-authorized workstation run, `byc-fit-native-batch RUNTIME` runs
bounded native `zenfleet-worker` passes under one `run-heavy --jobs 12` scope
and the shared heavy lock. It uses the same pinned program and original jobset
claims, outputs and ledgers. `native_fit_namespace.sh` preserves the canonical
fit paths in private mount namespaces; host data aliases remain unchanged.
The runtime holds the verified extracted program, native manifests, native-ID
comparisons, disk-backed scratch, bounded worker plan and `slots` admission file.
Before launching, the batch verifies the executor's hash against `build_meta.json`
and sets its native mode to 0755, matching the image's executable entrypoint.
An extracted archive may retain source mode 0644; permissions change, pinned
program bytes do not. The namespace guard reports a missing executable explicitly.
The batch currently caps aggregate scope memory at 42 GiB with swap disabled.
`byc-fit-native-memory RUNTIME` reports cgroup current/peak/max/events; use those
aggregate readings and live system headroom when changing admission. A trainer's
single-process maximum RSS does not bound its whole prediction process tree.
Native scheduling hints may reserve more RAM without changing job IDs; verify
this using `zenfleet-ctl ids` before sharing an existing jobset's claims.

The batch requests the resource runner's explicit `--delegate` mode and verifies
`Delegate=yes` and `OOMPolicy=continue` before any worker starts. Direct members
move into a `science/` leaf; the original 42 GiB/no-swap ancestor still accounts
for every descendant. This prevents a child-limit OOM from systemd stopping the
entire aggregate. The default resource runner behavior is unchanged.

An owner-authorized postprocessor uses the checked join helper with
`--memory-max-bytes 4294967296` (4 GiB), `8589934592` (8 GiB), or `12884901888`
(12 GiB), before the command separator. The helper shares the live heavy-lock
descriptor and puts the command in a child cgroup under that same ancestor,
with its own hard memory limit and no swap. Postprocessors serialize through
one runtime lock. Admission reserves 5.5 GiB per configured science slot and
1 GiB additional headroom, as well as checking current aggregate usage.
With six science slots, 4/8 GiB postprocessors can qualify; a 12 GiB postprocessor
waits for the science batch to exit and sufficient charged memory to be released.
The helper records both child and aggregate counters in its admission receipt.
It does not create a sibling systemd scope or change science slots or caps.
`just byc-fit-scope-check RUNTIME OUT` proves real nested memory enforcement
with a small allocation, including survival of a deliberate child-only OOM.

`just byc-fit-candidate-snapshot PLAN OUT` materializes a separate archive from
an explicit `byc-candidate-archive-plan-v1` JSON file. Every planned file names
its source, contained `relative_path` and expected `sha256`. It verifies sources
before copying and copied bytes afterwards, preserves every source, and refuses
existing output directories. Copies are independent of later source changes.
`SOURCE_INDEX.json` binds the plan and file inventory. Use this for completed
cells, canceled candidate bakes and retry scratch after their owners exit, then
the canonical zensim dataset mirror with mounted-filesystem transport for NAS
copying and readback. The caller supplies normal heavy admission; no remote
compute or result deletion is involved.

`byc-fit-harvest ... --done-only --scratch FRESH_DIRECTORY` verifies already
returned blobs while the rest of an arm trains. It reports the verified subset
against the full manifest. Add `--install` to install the verified DONE subset;
each target retains the existing original/installed-cell protections. The
owner requested incremental installation on 2026-10-26 so diagnostics can start
while other cells train. `byc-fit-harvest-pass CTL RUN OUT CELLS PASS` preserves
fresh per-pass staging, reuses content-addressed blobs, publishes the native
snapshot and writes `PASS_VERIFIED_HARVEST.json` with the full denominator.
All prior staging, result blobs and candidate bakes remain retained.
For a separate finalist study, add `--no-runtime-alias`: files install under the
explicit study root while the registered study's shared runtime alias stays
unchanged. Embedded runtime paths remain part of the immutable returned files;
the harvest receipt gives the actual installed paths for evaluation.

Each newly admitted native pass compacts the original jobset's ledger and reads
that snapshot before claiming. Publish native snapshots during long runs with
`byc-fit-compact CTL RUN OUT`: completed claim leases can expire, so a fresh
ledger is essential for later passes to avoid repeating completed work.

Lease timestamps advance during a worker pass using elapsed monotonic time from
the supplied pass-start epoch. Reusing the start timestamp after a long FitCell
made the next claim immediately stale before its first periodic heartbeat.
Both the chunked and serial lease paths use the advancing clock. The regression
reproduces a second claim after one hour and checks that another worker cannot
steal it during the initial heartbeat interval.

For the active by-construction transition, newly admitted native passes default
to a one-day lease (`ZEN_CLAIM_TTL_SECS` overrides it). New LAN claimants must use
the same window while old binaries finish. This prevents late admissions from
stealing old-binary claims stamped at pass start. Signal-based release remains
available for reclaimed hosts; all interrupted outputs remain protected.

During this mixed-binary transition, drain new passes through the run control
while active passes continue. A larger claimant TTL also delays its timer
heartbeat, and another worker uses its own TTL when deciding to steal. Do not
restart short-TTL passes against longer-window active claims. Refresh only the
worker layer with `fit-worker-refresh BASE_DIGEST PREBUILT_WORKER IMAGE` to retain
the exact parity-verified scientific runtime, program and environment.

`byc-fit-staged-receipt STAGED MANIFEST IDS LEDGER OUT` rehashes retained
files and inventories candidate bakes for the verified DONE subset. It reports
the full manifest denominator and marks the receipt `staging_only`; partial
verification does not imply full-arm completion. The receipt writer's
`--done-only` option inventories an installed subset using the same denominator.

Stopped native retries must preserve both incomplete cell outputs and their
`BYC_SCRATCH` trees. Moving only the cell directory leaves deterministic curated
tables behind; the next attempt then fails with `curated output must be fresh`
before the trainer starts. A native pass may use `ARM/manifest-INDEX.json`, an
exact unchanged subset of its original manifest, and `ARM/claim-ttl-INDEX`
(at least 600 seconds). A shorter lease window is suitable only after proving
every selected former owner stopped and excluding every other live cell.
Keep the full original manifest as the ownership inventory.
For another pinned by-construction jobset, native runtimes may supply
`program.sha256`, `run-ARM` and `worker-ram-bytes`. The worker still validates
the manifest's program/input identities and claims the original jobset. Size
the per-worker admission envelope to admit one declared cell; the enclosing
run-heavy scope remains the aggregate hard limit.
An optional `claim-ttl-secs` file binds the native cohort's lease window after
namespace privilege changes. Use the same window as its live fleet claimants;
this file requires at least 600 seconds. Per-subset retry settings take priority.

The by-construction adapter accepts explicit `mono:thr:mp32` and
`mono:thr:mp64` recipes. `byc-fit-spec ... --byc-arm mono:thr:mp64` binds the
recipe in each native job ID; archive labels bind the chosen frozen input root
independently of the output label. `fit-program-refresh BASE PROGRAM IMAGE`
overlays a program onto an immutable runtime image. A changed program/image
requires a fresh exact prediction/checkpoint identity control before scaling.

`fit-worker-inventory OUT LIVE_WORKERS --host HOST --run JOBSET` records live
Docker allocations and their resource caps. Repeat host/run flags as needed;
`--include-native` also resolves local native worker PIDs and cgroups. Receipts
use fresh paths and fail if a host cannot be inspected. Feed LIVE_WORKERS into
`byc-fit-coverage`; when old passes are intentionally draining, name their
still-served jobsets explicitly with `--serving`.

For a controlled worker rollout, the LAN launcher accepts `ZEN_CONTROL_KEY`
within the same jobset (`jobs/JOBSET/control-COHORT.json`). This overrides only
the control object; manifest, claims and output namespaces stay unchanged.
Keep older workers' control drained, and admit fixed-clock, same-TTL workers
through the new cohort's control. Native by-construction passes read an
optional runtime `control-key-suffix` with the same restricted filename format.
The next pass reads this setting; running passes retain their existing control.
A paused replay probe confirmed the forwarded cohort key reaches the baked
worker, performs no fit and honors PAUSED. The probe was explicitly stopped.

### Program refresh must replace the launched executor (2026-10-26)

A program-only FitCell image refresh previously extracted the new
`fit_cell_exec.py` under `/opt/fleet-fits/program/` while leaving the older
`/usr/local/bin/fit-cell-exec` as the actual launch target. The linked subset
run returned complete blobs but its older executor removed completed staging.
All installed results remain verified, and the two late duplicate blobs were
recovered from the immutable store before closeout.

`Dockerfile.fit-program-refresh` now installs the program's executor at the
launch path and compares both files. `verify_fit_image.py` independently checks
those executable bytes inside the immutable image, in addition to all program
files and the worker. The previous image fails this check; the corrected image
passes with the same scientific program and six binary hashes. Evidence is
`r6/late-duplicates/EXECUTOR_IMAGE_VERIFIED.json` beneath the by-construction
benchmark pointer's artifact root. This check changes no training invocation.

### Bound long FitCell passes before trying another lease (2026-10-26)

A running pass holds its initial reconciliation view. In the linked subset run,
two allocations finished a long first cell after peers' completed leases had
aged out, then reclaimed those DONE cells from the stale view. The full raw
ledger audit found 21 cells and 23 distinct DONE output hashes. Two extra partial
fits were subsequently stopped at epoch13 with native claim release. All four
extra candidates are preserved; completed duplicate science matches the first
installed cells, which were never replaced.

`ZEN_MAX_CHUNKS_PER_PASS=1` now returns after a chunk's durable ledger flush.
The next entrypoint pass reloads peer sidecars and run control. By-construction
LAN launches set this limit and a 300s chunk target; native passes set the same
limit. Ordinary workers retain their existing unlimited-pass default. This is
a pass bound, not a wall-clock kill of the active fit.

Both launch paths require the worker's `capabilities` response to advertise
`max_chunks_per_pass`; older binaries fail before claiming. A native operator
may select a preserved, newer worker with `ZEN_FIT_WORKER_BIN` instead of
replacing a historical reference binary. A worker regression verifies durable
publication after one chunk and no replay after loading peers' DONE rows.
The worker library passes68 tests; clippy with warnings denied and the release
worker build also pass on r5900xt under its own8GiB/three-job run-heavy scope.
