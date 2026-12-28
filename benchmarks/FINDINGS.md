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

## 2026-12-17 · Shared matrix and RHS quadrature

**Hypothesis.** A fully driven body needs both sets of boundary operators
for every source and target. Computing all four in one pass should save
quadrature work. The gain should shrink as LU takes a larger share of
the solve. Sparse controls should see little change.

**Method.** Compare [PR #1's AVX2 build](fused-assembly/before.json)
at `aa04bac` with [fused assembly](fused-assembly/after.json) at `614788a`.
Same two-thread Xeon Platinum 8259CL Linux VM, rustc 1.100.1, locked
release builds, no extra flags. The Rust runner checked the environment
and input fingerprints. The archived captures anonymize the hostname.
Each of the 11 cases had one excluded warm-up and three measured trials.
Solve totals exclude setup. Recreate the first table in the
[phase report](fused-assembly/comparison.md) with

```sh
cargo run --release --locked --example bench -- compare benchmarks/fused-assembly/before.json benchmarks/fused-assembly/after.json
```

**Implementation.** Each worker owns disjoint rows of the column-major
matrix and all RHS vectors. It computes the four operators together,
applies the two self terms once per diagonal and keeps the original
image and source summation order. Storage beyond the outputs consists
of row views and linear scratch space per active task. With any undriven
panel in any excitation, or with X parity enabled, the solver retains
the separate passes. Only the two sphere cases exercise fusion here.

**How to read the timers.** Fused assembly includes RHS work. The
separate RHS timer reads zero. For a fair comparison, add `assembly_s`
and `rhs_s` within each measured trial, then take the median. The
phase report lists each timer's median independently.

**Results.** Median ms [min, max]. The three-trial runs used the
separate build first. The nine-trial checks reversed that order using
the same saved binaries, verified against the original SHA-256 hashes.
The [repeat data](fused-assembly/repeats.csv) use these hashes to identify
the builds as `before` and `after`. Trial 0 is the warm-up.

| Trials | Case | Time | Separate | Fused | Change |
|---:|---|---|---:|---:|---:|
| 3 | `sphere980` | Matrix + RHS | 212.7 [200.3, 232.0] | 140.5 [138.3, 143.0] | -34.0% |
| 3 | `sphere980` | Solve total | 256.2 [243.1, 278.1] | 184.2 [183.7, 189.3] | -28.1% |
| 3 | `sphere2000` | Matrix + RHS | 737.5 [716.4, 768.9] | 486.8 [482.6, 509.4] | -34.0% |
| 3 | `sphere2000` | Solve total | 1036.7 [1013.0, 1059.5] | 776.9 [775.9, 814.7] | -25.1% |
| 9 | `sphere980` | Matrix + RHS | 202.3 [195.1, 210.9] | 128.4 [122.5, 151.6] | -36.5% |
| 9 | `sphere980` | Solve total | 246.3 [240.1, 255.5] | 170.8 [167.3, 199.5] | -30.6% |
| 9 | `sphere2000` | Matrix + RHS | 661.8 [643.0, 793.8] | 458.2 [439.5, 645.7] | -30.8% |
| 9 | `sphere2000` | Solve total | 949.5 [900.9, 1064.1] | 769.7 [712.9, 927.8] | -18.9% |

Combined assembly time fell by about a third for each sphere. On the
2,000-panel sphere the median solve reduction narrowed from 25.1% to
18.9% on repeat, with overlapping ranges. On the smaller sphere the
reduction was 28.1% initially and 30.6% on repeat. The larger problem
spent more time in LU, which this change leaves untouched.

**Sparse controls.** The three-trial solve changes ranged from −5.7%
(Tritonia-S) to +11.9% (bare driver). The bare driver's increase narrowed
to +0.7% on repeat. Tritonia-S came in at −3.7%, and the 12-inch baffle
went from +1.1% to −6.2%. The 1,904-panel cylinder went from −2.3% to
+7.3%. Its baseline repeat restarted after an interrupted process, so
there was a gap between the two builds. All four repeat ranges overlapped.
The A520G2 proxy took 3.4% less time in the initial suite. These sparse
cases use separate passes and provide no consistent evidence of a gain.

**Sweep check.** The default Round OS sweep took 5.1% longer initially
and 5.2% longer in reverse order. The latter ranged from 3.991 to 4.184 s
before and 3.889 to 4.522 s after. To check sensitivity to timing drift,
we ran eight shorter blocks in the order ABBA BAAB, where A is the baseline
and B is the candidate. Each block starts a fresh copy of the saved
binary with `--case sweep --threads 2 --trials 2`. Exclude the warm-up
from each block and pool eight measured trials per build. The
[block data](fused-assembly/sweep.csv) include warm-ups as trial 0.

The alternating blocks gave 3.981 s [3.903, 4.303] before and 4.112 s
[3.965, 4.371] after (+3.3%). All three comparisons point toward a
possible sweep regression. Only 20 of 528 panels are driven, so the
sweep takes the original separate passes. The ranges overlap and the
measurements do not identify a cause. Check a second host and profile
the sparse sweep before assuming this cost will generalize.

**Verification and limits.** Formatting, release Clippy and 54 workspace
tests passed. Before LU, fused and separate matrix and RHS entries matched
exactly across Off/X/XY image symmetry, zero and nonzero coupling and
both matrix precisions. A mixed batch also reproduced the two fully
driven surface pressures within 1e-10 relative error. Three Node tests
and the browser smoke test passed with the rebuilt WebAssembly package.
Chrome used loopback HTTP due to its local file restrictions. The timings
are for single excitations on one native CPU. Multi-drive and WebAssembly
speed remain unmeasured.

## 2026-12-17 · Sharing LU across CLI drives

**Question.** How much of the cost of two independent drives at 1 kHz
can be saved by sharing the matrix and LU? Increasing the worker count
and reducing the number of factorizations are separate decisions.

**Change.** The library already provides `solve_frequency_multi`. The
native CLI now uses it for adjacent entries of `element_velocities_by_frequency`
at exactly the same frequency. Up to 16 drives share a batch to limit
temporary RHS and output memory. Frequencies stay in input order, including
repeated frequencies after an intervening value. Every row repeats its
batch's assembly, LU and total times. The numerical LU algorithm and
single-drive library path are unchanged.

**Method.** Compare the CLI at `8932533` and `83bd5d6` on a two-vCPU
Xeon Platinum 8259CL Linux VM, rustc 1.100.1, locked release builds,
no extra compiler flags. The [Rust benchmark](../examples/bench/lu.rs)
splits the active panels in mesh order across two disjoint drives and
uses the same request for both processes. This keeps the sparse assembly
path in both versions, including on the sphere. Use one warm-up per
build and three measured pairs, alternating launch order. The runner
checks all 100 complex field pressures per drive. It counts both baseline
solves and the shared candidate solve once. CLI wall time includes startup,
JSON, setup and output. [Raw timings](lu/drives.csv) include warm-ups as
trial 0. The paired runs were taken after another CPU-intensive job ended.

**Reproduce.** Save the two CLI binaries to different paths and run the
candidate benchmark against both. Use an unused directory under `target`.

```sh
run=target/benchmarks/lu-replay
mkdir -p "$run"
# On the baseline revision
cargo build --release --locked --bin horn-bem
cp target/release/horn-bem "$run/before"
# On the candidate revision
cargo build --release --locked --bin horn-bem --example bench
cp target/release/horn-bem "$run/after"
for body in sphere980 disc1904 disc4000; do
  for workers in 2 1; do
    if [ "$body" = disc4000 ] && [ "$workers" = 1 ]; then continue; fi
    target/release/examples/bench lu "$run/before" "$run/after" \
      --case "$body" --threads "$workers" > "$run/$body-$workers.csv"
  done
done
```

**Results.** Median ms [min, max] for both drives together. The last
column shows the time change for that phase.

| Case | Workers | Phase | Separate | Shared | Change |
|---|---:|---|---:|---:|---:|
| sphere980 | 1 | LU | 116 [111, 133] | 62 [59, 85] | -46.8% |
| sphere980 | 1 | Solve | 784 [745, 837] | 522 [482, 593] | -33.4% |
| sphere980 | 1 | CLI wall | 1158 [1090, 1193] | 907 [838, 1000] | -21.7% |
| sphere980 | 2 | LU | 77 [75, 77] | 40 [38, 42] | -48.3% |
| sphere980 | 2 | Solve | 416 [410, 437] | 265 [257, 270] | -36.4% |
| sphere980 | 2 | CLI wall | 625 [615, 628] | 451 [434, 460] | -27.8% |
| disc1904 | 1 | LU | 846 [764, 880] | 456 [453, 804] | -46.1% |
| disc1904 | 1 | Solve | 3137 [2945, 3194] | 1627 [1513, 2495] | -48.2% |
| disc1904 | 1 | CLI wall | 4694 [4430, 4887] | 3186 [3067, 4663] | -32.1% |
| disc1904 | 2 | LU | 430 [422, 454] | 219 [215, 264] | -49.1% |
| disc1904 | 2 | Solve | 1463 [1444, 1552] | 794 [742, 804] | -45.7% |
| disc1904 | 2 | CLI wall | 2188 [2174, 2402] | 1499 [1447, 1583] | -31.5% |
| disc4000 | 2 | LU | 3915 [3851, 4023] | 2021 [1948, 2092] | -48.4% |
| disc4000 | 2 | Solve | 7666 [7462, 7670] | 3900 [3822, 3912] | -49.1% |
| disc4000 | 2 | CLI wall | 9366 [9306, 9408] | 5421 [5398, 5564] | -42.1% |

The CLI saved one assembly and one factorization for each pair. This
does not speed up an individual LU. With two workers, the 1,904-panel
case spent 430 → 219 ms in LU and 2.188 → 1.499 s in the CLI.
On 4,000 panels, LU fell from 3.915 to 2.021 s and wall time from
9.366 to 5.421 s on repeat. The
[ordinary single-drive control](lu/control.md) changed by −1.4% with
overlapping ranges. The [baseline](lu/before.json) and
[candidate](lu/after.json) control captures anonymize the hostname.

**Limitations.** The [initial 4,000-panel run](lu/contended.csv) overlapped
other CPU-intensive work. One trial even spent longer in one factorization
than the baseline spent in two. The table uses a repeat of that pair.
We stopped the one-worker run at this size during warm-up, so only the
two smaller meshes support a worker-count comparison. Wall times depend
on VM load. These synthetic, alternating-panel drives exercise matrix
reuse and do not describe a physical source.

**Verification.** All 55 workspace tests passed in release, including
CLI checks for order, complex phase, silent drives, batch boundaries and
adjacent floating-point frequencies. The paired runner checked output
pressure within 1e-10 relative tolerance with a 1e-12 magnitude floor.
Future work should measure batches larger than two before changing the
batch limit.

## 2026-12-17 · Static corrections for driven sources

**Hypothesis.** Most preparation time goes into static K′ corrections.
A silent source has zero weight on the RHS, so we should be able to skip
its corrections until an explicit drive needs them.

**Setup profile.** We added `PreparedProblem::setup_timings()` and
`bench setup` before changing the algorithm. On the [baseline](setup/setup-before.csv)
at `75019a2`, static corrections accounted for over 99% of median setup
time on every case. The near-pair scan is still quadratic. The new code
preserves the order of images and sources, computes values for driven
panels and saves a thread-safe `OnceLock` for each near pair on sparse
meshes. A later drive can pay a one-time cost in RHS assembly, or in
fused assembly if fully driven. Burton–Miller disabled means no table.

**First attempt.** Using a cache on every mesh (`fcac6cd`) made setup
slower for [fully driven spheres](setup/initial-cache.csv). Nine-trial
checks showed +9.3% at [980 panels](setup/initial-sphere980.csv) and
+6.4% at 2,000 panels ([before](setup/initial-dense-before.csv),
[after](setup/initial-dense-after.csv)). The final build `72ca6b4`
retains eager rows for fully driven defaults. On this x86-64 build,
the eager entries use 16 bytes per near pair and cached entries use 24.

**Method.** Locked release builds, rustc 1.100.1, no extra flags, one
Linux VM with two Xeon Platinum 8259CL vCPUs and two Rayon workers.
An unrelated workload started between the initial runs.
[Candidate setup](setup/setup-after.csv) and [separate run timings](setup/separate-runs.md)
show the effects of comparing different load conditions. We repeated
the measurements with each pair close together in time. These are
shared-machine timings and can still include contention.

**Paired preparation times.** For each case we ran three pairs of
`bench setup --case CASE --threads 2 --trials 1` with the two saved
executables in AB, BA, AB order (A is baseline). Each invocation has
one excluded warm-up and one measured trial. The [raw pairs](setup/setup-pairs.csv)
include warm-ups as trial 0. The table shows independent medians in ms
and the setup range. `wave` and `sweep` prepare the same mesh.

| Case | Validation before | Geometry before | K′ before | K′ after | Setup before | Setup after | Change |
|---|---:|---:|---:|---:|---:|---:|---:|
| wave | 0.29 | 0.18 | 187.14 | 11.54 | 187.6 [185.5, 190.8] | 12.0 [11.5, 13.1] | -93.6% |
| sweep | 0.31 | 0.18 | 194.92 | 13.61 | 195.4 [183.3, 206.6] | 14.1 [12.4, 20.5] | -92.8% |
| sphere980 | 0.49 | 0.31 | 194.10 | 179.72 | 194.9 [174.1, 241.4] | 180.8 [178.3, 195.2] | -7.3% |
| sphere2000 | 1.15 | 0.65 | 400.17 | 407.09 | 402.0 [394.9, 406.0] | 412.4 [409.1, 432.6] | +2.6% |
| disc1904 | 1.04 | 0.56 | 785.95 | 109.11 | 787.6 [750.9, 936.6] | 110.9 [110.1, 118.7] | -85.9% |
| disc4000 | 2.14 | 1.03 | 1678.18 | 251.73 | 1681.3 [1655.5, 1721.4] | 255.2 [243.8, 303.6] | -84.8% |
| disc4000f32 | 2.19 | 1.02 | 1650.35 | 299.07 | 1653.7 [1522.9, 1765.9] | 302.3 [247.6, 354.3] | -81.7% |
| bare | 0.17 | 0.13 | 165.07 | 27.78 | 165.4 [164.8, 170.0] | 28.1 [26.0, 28.6] | -83.0% |
| baffle12 | 0.31 | 0.22 | 422.73 | 41.39 | 423.3 [366.8, 428.2] | 42.0 [39.7, 54.8] | -90.1% |
| tritonia-s | 0.37 | 0.27 | 432.42 | 43.75 | 433.0 [388.8, 441.3] | 44.4 [42.4, 44.7] | -89.8% |
| a520g2-proxy | 0.69 | 0.44 | 1163.54 | 60.34 | 1164.9 [1117.6, 1197.7] | 61.4 [59.0, 65.4] | -94.7% |

The nine-trial setup checks, candidate first, gave +0.9% for
[980 panels](setup/sphere980-repeat.csv) and −3.4% for 2,000 panels
([before](setup/dense-before.csv), [after](setup/dense-after.csv)).
Both ranges overlapped. Fully driven meshes show no consistent gain.
The partial drives saved 82–95% of setup time in the paired runs.

**Setup plus solve.** We also ran three pairs of the standard Rust
`bench record` command with the same flags, in BA, AB, BA order. We
checked each pair with `bench compare`, matched the saved binary hashes
and kept [the trial rows](setup/solve-pairs.csv). The figures below add
setup once per trial to the first solve or the whole serial frequency
list, then take the median in ms [min, max]. All use the default drive.

| Trials | Case | Includes | Before | After | Change |
|---:|---|---|---:|---:|---:|
| 3 | disc1904 | Setup + 1 kHz | 1679.4 [1536.8, 1756.6] | 925.0 [915.5, 1433.2] | -44.9% |
| 3 | tritonia-s | Setup + 1 kHz | 740.8 [712.6, 778.9] | 365.7 [352.2, 419.1] | -50.6% |
| 3 | tritonia-s | Setup + all 3 frequencies | 1715.5 [1687.6, 1797.8] | 1374.0 [1366.7, 1400.6] | -19.9% |
| 3 | sphere980 | Setup + 1 kHz | 354.8 [334.7, 386.2] | 368.6 [343.5, 369.8] | +3.9% |

| Case | Solve only, before | Solve only, after | Change |
|---|---:|---:|---:|
| disc1904 | 783.5 [774.8, 899.8] | 824.6 [815.2, 1326.4] | +5.3% |
| tritonia-s | 1303.1 [1297.3, 1341.6] | 1323.3 [1317.0, 1355.6] | +1.5% |
| sphere980 | 174.1 [166.8, 183.2] | 174.4 [173.3, 176.5] | +0.2% |

The savings are concentrated in setup. The solve-only medians rose
by 0.2–5.3% with overlapping ranges. The 1,904-panel candidate had a
1.326 s outlier. On the 980-panel sphere, setup plus solve took 3.9%
longer in this sample. Do not extrapolate single-use savings to a long
sweep with one preparation, or to drives that activate many new panels.

**Verification.** All 56 release workspace tests passed with unchanged
numerical references and tolerances. A new regression test checks
previously silent sources, complex drives, a zero coupling ramp and
concurrent frequency solves against fully prepared surface pressures.
The rebuilt WebAssembly package passed three Node tests and a browser
smoke test over loopback HTTP. No WebAssembly speed claim is implied.

**Next.** Measure the cost of repeatedly changing the active source set,
including the first coupled solve, and the memory used by the near-pair
table on larger meshes.

## 2026-12-21 · CUDA batch prototype and CPU control

**Hypothesis.** Large meshes with sparse drives should benefit most from
running regular matrix integration and pivoted LU on a GPU. Overlapping
adaptive CPU integration with the regular CUDA kernel may hide some
CPU work. Small candidates, dense drives and observation-heavy searches
could see little benefit or regress. No GPU timings have been collected.

**CPU control.** Compared `8ec48a7` to `a2ad246` with CUDA disabled,
`disc1904`, stable rustc 1.100.1, locked release builds, no extra flags,
two Rayon threads, shared Linux x86-64 VM reporting AMD EPYC 9554P. The
lockfile adds only the optional CUDA dependency and its loader. Both
captures in each pair use the same case fingerprint. The hostname is
redacted in the archives. Other solver processes were active on this VM.

- Discard the [initial three-trial comparison](modal-gpu/cpu-01/comparison.md)
  for performance inference. Solve medians changed from 3,639 ms
  (2,114–3,683) to 597 ms (579–608), including very large shifts in
  untouched phases. See the [baseline](modal-gpu/cpu-01/before.json)
  and [candidate](modal-gpu/cpu-01/after.json).
- The [reverse-order repeat](modal-gpu/cpu-02/comparison.md) ran the
  [candidate](modal-gpu/cpu-02/after.json) first, then the
  [baseline](modal-gpu/cpu-02/before.json), each with one excluded warm-up
  and nine trials. CPU solve medians were 598.4 ms (567.0–734.9) on the
  baseline and 588.8 ms (542.3–643.7) on the candidate. LU rose 3.0%,
  RHS rose 0.3% and assembly fell 0.7%, all with overlapping ranges.
  Treat this as a smoke check. The shared VM cannot resolve a small
  CPU regression or improvement here.

**Verification.** All 56 default release workspace tests passed without
reference changes. The new worker tests covered input errors, repeated
complex drives and partial Modal output. The CPU worker ran all four
known fixtures including the A520G2 proxy. NVIDIA NVRTC 12.8 compiled
both kernels to PTX. A serial host harness executed the kernel bodies and
compared every matrix entry to Rust for Off, X and XY symmetry, three
wavenumbers, zero and nonzero coupling, and both storage precisions.
This checks the formulas and packing. It leaves GPU launch, device math,
cuSOLVER and the live Modal transport unverified.

**Next experiment.** Follow [GPU.md](../GPU.md) on an A100. First verify
the known fixtures, then compare representative search shards by panel
count, active source fraction, frequency count and precision. Report
accepted candidates per second and cost per accepted candidate including
cold start, upload and output. Check ranking stability around the search
cutoff against f64 CPU results.

## 2026-12-27 · First A100 runs, WaveOpt Round OS

**Question.** Does the CUDA backend run on real hardware, and is it faster
on a large mesh? WaveOpt preset Round OS (WaveOpt `6e14622`), Full mesh,
XY symmetry, f32, tag 2 driven at 1 m/s, 146 field points at 2 m. The
Boundary Lab list has 41 frequencies, 200 Hz to 20 kHz.

**Conditions.** Solver `16e36f7`, rustc 1.100.1, built on Modal in the
`nvidia/cuda:12.8.1-devel-ubuntu24.04` image. NVIDIA A100-SXM4-40GB,
driver 620.70.10, eight CPU cores and Rayon threads. The CPU model was not
reported. Scale 0.2 CPU runs used separate containers with 16 cores and
16 Rayon threads, one frequency each. Modal CLI 1.7.1 with
`MODAL_IMAGE_BUILDER_VERSION=2025.06`, since the workspace default 2023.12
is rejected by this client.

| Mesh scale | Unknowns | Frequencies | CPU | A100 | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,320 | 5 | 1.01 s (8 threads) | 0.28 s | 3.6× |
| 0.5 | 5,086 | 3 | 7.90 s (8 threads) | 0.74 s | 10.6× |
| 0.2 | 31,362 | 41 | about 5,400 s (16 threads, extrapolated) | 245.0 s, 262.1 s | about 21–22× |

The first two rows are `verify --trials 1`, one measured pair after a
warm-up. Scale 0.2 has two GPU sweeps without a warm-up, one through a
temporary harness and one through `gpu_batch modal`. The CPU value
multiplies the mean of three measured frequencies (123.8, 130.9 and
140.5 s at 2 kHz, 200 Hz and 20 kHz) by 41 and adds preparation. See the
[per-frequency timings](modal-gpu/round-os/scale-0.2.csv).

**Phases at scale 0.2.** GPU LU took 4.6 s of about 5.9 s per frequency
(harness run), against 103–111 s on the CPU. RHS (0.65 s) still runs on
the CPU and now exceeds matrix assembly (0.45 s). The launcher took 358 s
of wall time, including an 88 s first image build, upload and startup.

**Verification.** `hardware_multi_drive` passed. Worst scaled errors were
5.7e-6 and 1.3e-6 at scales 1 and 0.5. At scale 0.2 the three CPU
frequencies agreed with CUDA to 8.4e-6 relative L2 in field pressure,
0.002 dB at every field point and 3.9e-5 in source impedance. The other
38 frequencies have no CPU reference.

**Limits.** One design, few trials, f32 only and no full CPU sweep at scale
0.2. This compares two backends on one mesh and says nothing about mesh
convergence or measured hardware.

## 2026-12-27 · Reusing matrix storage in WebAssembly

**Hypothesis.** WebAssembly memory never shrinks. Each solve freed its
matrix, small later allocations split the hole, and the next matrix of the
same size then needed fresh memory. Keeping one buffer per `Solver` should
hold a sweep at the size of its first solve.

**Method.** Baseline `8ec48a7`, candidate the matrix storage commit on
`f2819ac`; the commits between them only add the optional CUDA path. Node
22.16, f32, XY symmetry, one instance per row group. The meshes are the
WaveOpt preset "Tritonia-like · tuned" on its Full tier at mesh scales 1,
0.7 and 0.5. [Heap after each solve](wasm-storage/heap.csv), in MB:

| Unknowns | Matrix | Before, first / last | After, first / last |
|---:|---:|---:|---:|
| 1508 | 18 | 40 / 58 | 40 / 43 |
| 2978 | 71 | 104 / 175 | 104 / 107 |
| 5876 | 276 | 331 / 331 | 331 / 331 |

The baseline grew by a whole matrix in the first two sweeps, and only once.
The largest mesh ran three frequencies and grew in neither build, so it does
not show a gain; when the hole gets split depends on the sweep.

**Native.** Existing entry points still allocate per solve. Paired
[captures](wasm-storage) of `sphere2000` and `disc4000f32` in ABBA order
moved between -45% and +1% in total time, with the sign and size following
other load on the VM (load average 3 to 4 on two cores). Read this as no
measurable change, not as a speedup.

**Checks.** All workspace tests passed with unchanged references. New tests
reuse one workspace across sizes, precisions and X parity, and assert that a
web sweep does not grow by most of a matrix. The latter fails on `8ec48a7`.

## 2026-12-28 · LU through the real SIMD kernel in WebAssembly

**Hypothesis.** faer hands its LU updates to `gemm`, which on wasm32 has SIMD
kernels for real f32 and f64 but only a scalar one for complex numbers. In
one module, a 768×768 product ran at 26 to 39 GFLOP/s in f32 and about 8 in
complex f32. A complex product over interleaved storage is a real product of
twice the size, so routing it to the real kernel should cut LU time by 3 to 4
times. Compiling the whole module with `+simd128` alone barely changed LU.

**Method.** Baseline is the matrix storage commit this one is stacked on.
The candidate replaces faer's LU on wasm32 with a recursive partial-pivoting
LU (`src/solver/lu.rs`) and enables gemm's `wasm-simd128-enable` feature.
Native builds still use faer. Node 22.16, f32, XY symmetry, the meshes of the
previous entry plus mesh scale 0.35. Two-core EPYC 9554P VM shared with other
work: load average 3 to 5.5 for the three smaller meshes, falling to 1 by the
end of the 11,840 runs. [All solves](wasm-lu/solves.csv). LU seconds, median
[min, max] over solves, and whole solves at 2 kHz:

| Unknowns | Solves | LU before | LU after | Speedup | 2 kHz before | 2 kHz after |
|---:|---:|---:|---:|---:|---:|---:|
| 1508 | 6 / 6 | 1.22 [0.86, 1.38] | 0.40 [0.31, 0.76] | 3.1× | 2.99 | 1.98 |
| 2978 | 6 / 6 | 10.8 [9.7, 11.5] | 2.83 [2.34, 2.94] | 3.8× | 15.6 | 7.99 |
| 5876 | 2 / 3 | 55.8 [48.6, 63.0] | 12.1 [12.1, 12.2] | 4.6× | 80.0 | 22.8 |
| 11840 | 1 / 2 | 400 | 108 [105, 112] | 3.7× | 442 | 155 |

The two largest meshes have too few solves, under changing load, for a precise
ratio. At 20 kHz assembly dominates, so whole solves gain less: 35 to 28 s at
2,978 unknowns and nothing measurable at 1,508.

**Memory.** LU scratch grows linearly with the mesh and adds 8, 13, 29 and
66 MB to the heap at the four sizes, 5% of the total at the largest.

**Block sizes.** Panels of 64, 128 and 256 columns and base cases of 8, 16 and
32 were within the noise of each other at 2,978 unknowns.

**Checks.** On-axis pressures differ from the baseline by at most 4e-7
relative. New native tests check residuals in f32 and f64 around the block
boundaries, pivoting past a zero diagonal and singular input. The web package
matches native faer within the existing tolerances. The shipped module already
contained 128-bit SIMD functions, so browser requirements do not change.

## Experiments to run

1. Measure the cost of batching short rules and evaluate ARM and WebAssembly separately.
2. Recheck the sparse sweep on a second host and measure dense multi-drive assembly.
3. Measure larger drive batches before changing the CLI batch size.
4. Measure first-use cost and memory when the set of active sources changes.

## Entry template

- Date, question and predicted effect
- Baseline and candidate identifiers, machine, toolchain, flags and case names
- Raw evidence, trial count, median, range and time change by phase
- Numerical checks, accuracy trade-offs and any regressions
- Interpretation, limitations and next experiment
- For hardware runs, fixture revision, REW session, setup photos and measurement protocol
