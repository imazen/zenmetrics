# JXL-RDO fork

This unpublished opt-in library shares the selected row-Malta arithmetic with
the canonical command. The canonical CLI, vendor sources, and existing test
expectations are unchanged. Enable `jxl-rdo`; add `zenpsy` for the generic
adapter. Research dependencies are unnecessary. The library requires std.

```rust
use margarine::{JxlInput, MargarineRef, MargarineScratch, MapRequest, Planes, RdoConfig};

let pixels = [vec![0.25f32; 64], vec![0.5; 64], vec![0.75; 64]];
let planes = Planes::new(pixels.each_ref().map(Vec::as_slice), 8, 8, [8; 3])?;
let source = JxlInput::jxlrgb(planes);
let reference = MargarineRef::new(source, RdoConfig::default())?;
let result = reference.compare(source, &mut MargarineScratch::default(), MapRequest::None)?;
assert_eq!(result.norms.max, 0.0);
# Ok::<(), margarine::RdoError>(())
```

## Input and transform contracts

`Planes` validates three full-resolution f32 slices with independent sample
strides. Only active samples must be finite; padding is ignored. Neither
native ingress allocates or copies a complete RGB image. Minimum metric and
region dimensions are 8×8. Geometry, stride extents, and region additions are
checked for overflow. Finite extended-range linear-sRGB samples are preserved;
absorbance/transform overflow is refused.

`JxlInput::jxlrgb` pulls relative linear-sRGB samples directly into `Op::Input`.
There is no sRGB integer encoding, decoding LUT, or packed-image intermediate.
The default Butteraugli viewing target is 80 cd/m².

`JxlInput::jxl_xyb(planes, I_J, I_B, XybMode::Exact)` accepts the standard,
unscaled JXL XYB coordinates with the default opsin matrix/bias. Custom opsin,
encoder-scaled XYB, and arbitrary colour primaries are outside this contract.
Both target intensities must be finite and positive; `I_B` must match the metric
configuration. With `u = (Y+X+cbrt(b_J), Y-X+cbrt(b_J), B+cbrt(b_J))`, ingress
computes:

```text
raw_ba = [I_B * (255 / I_J) * M_B * inverse(M_J)] * (u³ - b_J) + b_B
```

The bracketed matrix is composed once in f64 and rounded to f32. Raw
absorbances go directly to the mirrored 1.2-sigma blur. The graph applies
Butteraugli's original gamma, adaptation sensitivity, clamping and XYB mixing
without reconstructing RGB or performing either original absorbance matrix
multiply. At half scale it averages raw absorbances, an affine quantity;
it never averages nonlinear XYB coordinates. Algebraic equivalence allows
floating-point rounding and is not a bit-exact RGB reconstruction claim.
The constants and intensity convention were cross-checked against
[libjxl opsin constants](https://github.com/libjxl/libjxl/blob/main/lib/jxl/cms/opsin_params.h)
and [inverse intensity scaling](https://github.com/libjxl/libjxl/blob/main/lib/jxl/opsin_params.cc).

`XybMode::ExperimentalLocal` uses the same cube+A ingress but computes
adaptation from each unblurred raw sample. Both 1.2-blur nodes are skipped.
It remains an explicitly approximate experiment. Exact and experimental
reference/candidate modes cannot be mixed. It is not selected for production.

## Cache, regions and output

`MargarineRef` owns ten frequency planes and two reference mask planes per
active scale. It retains no source pixels, graph, or pool. Comparisons never
recompute reference opsin, Gaussians, or masks. The parent can be shared between
threads; every caller supplies its own `MargarineScratch`. Reference plane
reads are lock-free. Scratch owns a bounded pool of temporary buffers;
`release()` drops its retained sample allocations.

`compare_region(rect, candidate, scratch, maps)` validates bounds and borrows
actual parent cached samples through immutable Arc-backed strided views.
There are no reference crop pixels and no persistent copied crop planes.
Half-scale parents require even x/y origins; odd extents use ceiling division.
Candidate preprocessing and Malta boundary handling are region-local, while
reference bands and reference masks retain parent context. A region score is
therefore neither a freshly prepared reference-crop score nor necessarily a
crop of the global difference map.

Both candidate scales stream through bounded row caches and 128-row scoring
strips, with their required halo. Final channel combination emits one row;
all five norms are reduced in canonical row/lane order. `MapRequest::None`
allocates no final diffmap at either scale, including on small images.
`Diffmap` explicitly allocates one packed full-resolution output Vec.
The frozen kernels retain their existing temporary-buffer allocation behavior.

The `zenpsy::MargarineMetric` adapter implements Metric, owned PrepareReference,
WarmReference and borrowing PrepareRegion. It uses zenpsy-api at
`800574945c589b68b8c27d8693391f9a80217046`, with `implementer-helpers`.
It accepts encoded RGB8 sRGB, packed f32 linear-sRGB, or independently strided
f32 R/G/B planes. Packed extraction is explicit and fallible; planar ingress
borrows native storage. Helpers refuse unsupported interpretation/orientation.
The five scalar keys are `max`, `p1`, `p2`, `p3`, `p6`; the sole map key is
`diffmap`. Resource limits and cancellation are preserved, with checks between
streamed rows. Cache memory estimates include persistent plane backing and
wrapper metadata; peak candidate scratch is reported as unknown. Optional
Rayon builds explicitly refuse thread-limit requests they cannot enforce.

## Progress and cancellation

`MargarineRef::new_with_pulse(input, config, pulse)` observes preparation's
frequency row walk. `compare_with_pulse(rect, input, scratch, maps, pulse)`
observes full-frame or parent-region scoring. Existing `new`, `compare` and
`compare_region` use `NoPulse`, keeping their original `RdoError` surface. `PulseError::Stopped` retains `Cancelled` or
`TimedOut`; the adapter forwards `EvalOpts::pulse()` to these native methods.

Reporting calls declare one exact leaf with `height + ceil(height/2)` row units
when the half scale is active, or `height` otherwise. Preparation counts each
completed frequency row; scoring counts each output row at both scales, with
reused half-scale rows counted once. Both score-only and diagnostic paths use
the same counts. Paced batches of 32 units flush with `finish()` on success
and failure; an earlier error keeps precedence over a later stop.

Non-reporting calls bypass all library/adapter-owned phase planning and forward
the original pulse. This avoids how-far 0.1.0's phase-planning allocations for
`NoPulse` and `StopOnly`. Reporting one-shot adapter calls split reference and
candidate phases before the exact native row leaf. Checked zenpsy-api wrappers
own their separate admission/operation phases. Mask kernels and candidate-strip
preprocessing retain their native call boundaries; this is cooperative
cancellation, not a bound on any single kernel's runtime.

The pinned zenpsy-testkit covers admission, preparation, maps, lending, regions
and every discovered stop checkpoint with both reasons and real progress
required. Native traces additionally assert exact row totals, including partial
batches and single/multiresolution. A non-reporting sentinel panics on any split.
Margarine's numerical parity and cache-concurrency tests remain independent.

## Measured experiment, 2026-12-04

Machine: Intel Core Ultra 7 270K Plus, x86_64, 24 logical CPUs, Rust 1.99.1.
Not measured on Zen 5 or ARM. Release profile, no target-cpu override, no
Margarine Rayon/AVX-512 features. Zenbench recorded nine interleaved rounds
per method, one call per sample, with 50 ms warmup. This was an unpinned shared
host; several groups were flagged noisy. Values below are measured means in
ms per actual megapixel, not extrapolated runtimes.

All methods produce five scalar norms. Canonical is the original command's
128×512 map-producing path, including its norm reductions. Fork timings are
score-only, including per-call input validation. Cold timings include cache
preparation; warm timings reuse reference caches and candidate scratch.
Fixture generation and linear/XYB fixture conversion are outside timing.

| Fixture | Size | Canonical | RGB cold / warm | cube+A cold / warm | Local cold / warm |
|---|---:|---:|---:|---:|---:|
| Synthetic | 64×64 | 123.051 | 355.224 / 212.117 | 385.477 / 284.314 | 294.079 / 146.349 |
| Textured | 64×64 | 116.979 | 289.429 / 200.713 | 396.297 / 271.090 | 290.729 / 179.457 |
| Synthetic | 256×256 | 47.221 | 94.647 / 74.599 | 126.111 / 76.442 | 125.394 / 67.809 |
| Textured | 256×256 | 47.159 | 96.066 / 73.101 | 123.607 / 76.817 | 123.532 / 67.583 |
| Synthetic | 1031×769 | 53.889 | 100.004 / 56.887 | 132.834 / 72.899 | 129.972 / 70.374 |
| Textured | 1031×769 | 54.538 | 100.280 / 57.307 | 133.572 / 72.790 | 130.401 / 70.788 |

No speed advantage over canonical was established. The cheap mode saved some
cube+A work but had substantial numerical error. These fixtures do not
qualify corpus quality, encoder steering, or broader resource scaling.

Each fixture/size has six distortion amplitudes (1, 2, 4, 8, 16, 32).
Across all six fixture/size groups and all five scalar norms:

| Mode | Minimum Pearson r vs canonical | Maximum absolute scalar error |
|---|---:|---:|
| jxlrgb | 1.000000000000 | 0 |
| cube+A | 0.999999999999 | 0.000010252 |
| Experimental local | 0.992767313897 | 5.298865318298 |

Separate independent staged-inverse tests cover 18 configurations: source/
viewing targets (255,80), (1000,80), (1000,1000), three sizes, and single/multi
resolution. Maximum observed map-cell difference was 0.00006389618; maximum
five-norm difference was 0.00002861023. RGB ingress matches every map bit and
all five norms on the canonical strided/odd-size witnesses. Parent-region
scores/maps match independently copied cached-plane slices bit for bit after
source drop and with four concurrent callers. Diagnostic maps are limited to
small test witnesses and are never persisted by this experiment.

[Raw timing, scalar witnesses and accuracy tables](../../benchmarks/margarine/jxl-rdo_2026-12-04/)
retain all measured sizes, sample counts, means and medians. The source is
`rdo_bench.rs`; no corpus or external encoder is involved. The run-heavy
benchmark wrapper recorded 0.33 GiB peak process RSS for the complete run;
this is not a per-size memory curve. The measured executable SHA-256 was
`591348810dcf3a0724587549b75221bf1d91cb1f58734b74db43bdbc5b6a8208`.
The measured native `rdo.rs` SHA-256 was
`20844ad9ac6466d29227823e6c9aa2bf3dcf2b6e98b998b04f8ab39620b9d8a6`.
Those measurements precede progress wiring. The delivered harness replaces an
indexed fixture-construction loop with the same zipped sample traversal for lint
compliance. Those historic timing records do not measure the pulse-aware entries.

## Reproduce

Set the task's Cargo environment, then run the recipes from the repository root
under the local run-heavy wrapper:

```sh
export CARGO_TARGET_DIR="$HOME/tmp/target-margarine-jxl"
export CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export CARGO_BUILD_JOBS=6 TMPDIR="$HOME/tmp"
just margarine-jxl-check
just margarine-jxl-benchmark NEW_OUTPUT_DIRECTORY
```

The check recipe includes explicit formatting of include-based Rust modules,
which Cargo's formatter discovery alone does not visit. Existing canonical
and LIVE data-preparation tests retain their original assertions.
