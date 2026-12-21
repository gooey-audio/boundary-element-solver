# Solver experiment log

Use this as a source notebook for a future post. Link each claim to raw
measurements, and keep untested ideas separate from observations. See
[the run instructions](../AGENTS.md) for a fresh before/after comparison.

## 2026-12-17 · Baseline before optimization

**Question.** Does the cost of a waveguide solve predict where a
general-purpose solver should spend optimization effort?

**Method.** Solver `81384a7` plus the new benchmark harness and fixtures,
before any solver edits. Native Linux x86-64, Xeon Platinum 8259CL VM,
two Rayon workers, rustc 1.100.1, locked release build, no extra compiler
flags. [Raw timings](native-v1.csv) include all warm-ups as trial 0.
The first three runs used binary SHA-256
`1facee8f8796d57b523e16d4eeccd72bff7e4f7d93f43d6979fc3d5278ca5d1a`.
The harness subsequently gained an optional trial count. The default
remains one warm-up and three measured trials.

Each trial prepares the mesh once and reuses it for all frequencies.
Take the median of the three setup times and independently the median of
three total solve times. For sequential frequencies, sum times within each
trial first. Exclude setup, fixture loading, serialization and build time
from solve totals. For `sweep`, only the whole sweep's elapsed time is
meaningful because frequencies can overlap. All table entries are ms.

| Case | Setup | Solve | Solve range |
|---|---:|---:|---:|
| `wave` | 191 | 6,713 | 6,596–6,940 |
| `sweep` | 204 | 7,769 | 6,999–8,114 |
| `sphere980` | 186 | 289 | 281–295 |
| `sphere2000` | 420 | 1,062 | 1,057–1,360 |
| `disc1904` | 816 | 874 | 828–944 |
| `disc4000` | 1,433 | 4,008 | 3,905–4,018 |
| `disc4000f32` | 1,635 | 3,034 | 3,012–3,082 |
| `bare` | 389 | 1,010 | 1,000–1,060 |
| `baffle12` | 391 | 1,607 | 1,607–1,834 |
| `tritonia-s` | 391 | 1,739 | 1,729–1,902 |
| `a520g2-proxy` | 1,112 | 8,420 | 8,051–10,577 |

The first two cases use the same Round OS 90° mesh and 16 frequencies,
run sequentially and with the default scheduler respectively. The
synthetic cases are single 1 kHz solves. The last four rows are the
[known radiators](../tests/data/known/README.md), each at 1, 4 and 10 kHz.
The A520G2 proxy's slowest trial overlapped local test work near the end
of the run. The table preserves that trial.

**Isolated repeat.** With the same mesh and input fingerprint, a separate
run of the proxy after the trial count option was added (`proxy-idle` in
the CSV, binary SHA-256
`fc6c412107633c8c9a10f5c16a12329c96057d71b037a1d7f8fb4c0a8656999a`)
took **8,181 ms** for three frequencies, range 8,088–8,440 ms over five
measured trials. Median setup took 1,135 ms. Use this idle run to describe
the proxy's cost. The different trial counts preclude a paired comparison.

**Findings.** The [initial CPU samples](../PERFORMANCE.md#cpu-samples)
place the shared trigonometric kernel high on the list across workloads.
The balance shifts with geometry, excitation and matrix size. For example,
in this run the median 4,000-panel f64 cylinder LU took 2.02 s versus
1.72 s for assembly. On the 528-panel waveguide the sequential totals
were 0.081 s for LU and 5.47 s for assembly. These two cases differ in
frequency, symmetry, precision and drive. A controlled scaling experiment
would need to isolate those variables.

**Repeatability check.** Two additional runs of the identical binary
(`repeat-1` and `repeat-2` in the CSV) on `sphere2000` gave median solves
of 1,067 and 1,108 ms (+3.8%). Assembly moved +12.1% and LU moved −7.7%.
One comparison cannot establish a universal noise threshold. For small
effects collect more trials and reverse run order. The sweep scheduler
also looked slower here than in the initial study. Avoid claiming that
changing the scheduler helps until a paired test reproduces the result.

**Accuracy evidence.** The new reference snapshots are simulated complex
pressures and impedances. They test numerical drift on fixed meshes.
There are no REW measurements yet. Before a physical comparison, record
the build and measurement details, verify the actual driver geometry,
replace the Gen2 proxy with a verified profile and check mesh convergence.

## 2026-12-17 · Four-point AVX2 integration

**Hypothesis.** Evaluating four quadrature points together should help
the long oscillatory rules more than short rules. The three-point rule
leaves a lane unused, and LU and recursive subdivision still take time.

**What changed.** [The AVX2 kernel](../src/integrate/avx2.rs) batches
regular interactions on x86-64 after runtime feature detection. It
evaluates distance, phase and the selected complex operators in f64.
The three-point tail duplicates the last valid node and discards the
extra lane. Contributions are summed in scalar order. Both paths use the
same polynomial coefficients. Unsupported CPUs, WebAssembly, exceptional
phase batches, short tails of one or two points, near subdivision and
singular self terms use scalar evaluation.

**Experiment.** Compare [scalar](avx2/before.json) at `2cf3efb` with
[AVX2](avx2/after.json) at `9360a76`. Both include the same mirrored-drive
logic and Rust harness. Locked release builds, rustc 1.100.1, no extra
compiler flags, two Rayon threads on the same Xeon Platinum 8259CL Linux
VM. Each case had one warm-up and three measured trials. Each phase uses
its own median. Totals exclude setup. Only the hostname has been anonymized.
Recreate the first table in the [phase comparison](avx2/comparison.md) with

```sh
cargo run --release --locked --example bench -- compare benchmarks/avx2/before.json benchmarks/avx2/after.json
```

**Results.** Median solve time fell in all 11 cases in this run. The
16-frequency Round OS sweep took 6.754 → 4.055 s (−40.0%). When running
those frequencies sequentially, assembly fell 5.568 → 3.531 s and field
evaluation fell 1.086 → 0.582 s. The 4,000-panel f64 cylinder fell
4.099 → 3.559 s (−13.2%). Its LU alone still accounts for a large part
of the total. The largest reduction was on the bare control, so frequency
and quadrature order alone do not predict the gain. The A520G2 proxy
fell 7.895 → 5.271 s (−33.2%). This measures a simulation workload only.

**Reverse order.** Reran four cases with the AVX2 binary first, one
warm-up and nine measured trials per binary. Each binary's SHA-256
matched its original capture. The [raw repeats](avx2/repeats.csv) label
the binaries by those matches, with trial 0 marking warm-up. The bare
control again showed a large reduction (−62.4%), including −61.8% in
assembly. Tritonia-S took 25.7% less time and sphere980 took 10.0% less.
The sphere2000 reduction shrank from 19.2% to 8.1% and the repeat ranges
overlapped (1.020–1.124 s versus 0.897–1.102 s). The initial scalar run
included a 2.021 s trial. Treat the magnitude on that case as uncertain.

**Trade-offs.** Some phases got slower. In the initial measurements the
A520G2 proxy took 13.3% longer to prepare, and the baffle RHS took 9.3%
longer. Tritonia-S setup and RHS rose 10.5% and 18.1% respectively. On
repeat these increases narrowed to 6.6% and 4.7% with overlapping ranges.
The total gain came mainly from assembly. These single-machine timings
cannot isolate how much comes from the trigonometry versus the rest of
the batched kernel, or establish a gain on other architectures.

**Checks.** All 52 release workspace tests passed. New tests check exact
agreement with scalar results around quadrant boundaries, across the four
operator modes and for rule lengths from 1 through 169 points, including
fallback cases. Existing reference data and tolerances were unchanged.
All three Node WebAssembly tests passed. Chrome blocked the local
`file://` fetch, so the browser smoke test ran over loopback HTTP and passed.

**Next.** Check whether short rules explain the setup and RHS increases
by varying the dispatch threshold. Measure matrix and RHS reuse separately.

## Experiments to run

1. Measure the cost of batching short rules and evaluate ARM and WebAssembly separately.
2. Measure reuse of distances and phase between matrix and RHS for sparse and full drives.
3. Measure LU across problem sizes, worker counts and shared factorizations.
4. Separate validation, geometry and static correction costs during preparation.

## Entry template

- Date, question and predicted effect
- Baseline and candidate identifiers, machine, toolchain, flags and case names
- Raw evidence, trial count, median, range and time change by phase
- Numerical checks, accuracy trade-offs and any regressions
- Interpretation, limitations and next experiment
- For hardware runs, fixture revision, REW session, setup photos and measurement protocol
