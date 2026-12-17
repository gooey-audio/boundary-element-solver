# Native solver hotspot report

This initial study used solver revision `81384a7`. For new comparisons
use [the paired workflow](AGENTS.md) and [experiment log](benchmarks/FINDINGS.md).
The [AVX2 follow-up](benchmarks/avx2/comparison.md) compares the first
quadrature optimization with a fresh baseline on the same inputs.
The [fused assembly comparison](benchmarks/fused-assembly/comparison.md)
uses the AVX2 build as its baseline. For fully driven cases, compare
matrix and RHS time together as described in the [experiment log](benchmarks/FINDINGS.md).

## Where the time goes

**Start with quadrature for general-purpose work.** Matrix assembly is
the largest phase in all six median trials. The next priority depends on
how many panels are driven and how large the matrix is.

| Workload | Setup ms | Solve total ms (range) | Assembly | RHS | LU | Substitution | Field |
|---|---:|---:|---:|---:|---:|---:|---:|
| Waveguide 528, f32, 16 frequencies | 176 | 6,586 (6,489–7,006) | 80.9% | 1.3% | 1.2% | 0.1% | 16.5% |
| Sphere 980, f64 | 175 | 254 (252–256) | 44.0% | 39.4% | 13.7% | 0.7% | 2.1% |
| Sphere 2,000, f64 | 335 | 1,002 (994–1,002) | 38.9% | 33.6% | 25.4% | 0.7% | 1.1% |
| Recessed cylinder 1,904, f64 | 706 | 814 (786–975) | 62.5% | 5.7% | 29.2% | 0.8% | 1.4% |
| Recessed cylinder 4,000, f64 | 1,503 | 4,118 (3,872–4,136) | 49.3% | 4.1% | 44.8% | 0.5% | 0.7% |
| Recessed cylinder 4,000, f32 | 1,698 | 2,989 (2,979–3,118) | 59.0% | 5.6% | 33.8% | 0.4% | 0.9% |

Each row uses the trial with the median total out of three after one warm-up.
Phase values come from that same trial. The waveguide row sums 16 calls to
`solve_frequency` per trial, one frequency at a time with two worker threads.
Each synthetic row is one 1 kHz solve with 100 field points and no symmetry.
Setup is one measurement per prepared mesh, excluded from solve times.
The total also includes small unlisted costs such as output reduction and
cleanup. Assembly includes preparation of oscillatory quadrature rules.

The default [sweep scheduler](src/solver.rs#L640) ran the same 16 frequencies
in **6.50 s** (6.27–6.56 s) excluding setup. This overlaps the 6.49–7.01 s
range for sequential frequencies, so these trials give no clear evidence
for changing scheduling. Summing overlapping frequency timers would
overstate elapsed time.

The sphere drives every panel. The cylinders drive 196 of 1,904 and 440
of 4,000. [RHS assembly](src/solver.rs#L809) visits only driven sources for
its main integral, which explains why its share changes so much. At 4,000
unknowns LU is competitive with assembly. In two of the three f64 trials
it took longer than assembly. Switching the cylinder to f32
cut LU from 1.84 to 1.01 s. The integration kernels still use f64 before
conversion to matrix precision. These measurements do not establish
whether f32 is accurate enough on another problem.

## Why frequency matters

The [Round OS 90° fixture](tests/data/round_os90_quick.json) has 528 unknowns,
20 driven panels, four symmetry images including the original, and 146 field
points. Its dense matrix has the same dimensions at every frequency.

| Frequency | Assembly | RHS | LU | Field | Total |
|---|---:|---:|---:|---:|---:|
| 400 Hz | 134 ms | 4.7 ms | 5.0 ms | 17 ms | 162 ms |
| 3,658 Hz | 282 ms | 4.6 ms | 5.0 ms | 56 ms | 347 ms |
| 7,651 Hz | 505 ms | 5.5 ms | 4.7 ms | 108 ms | 623 ms |
| 16,000 Hz | 971 ms | 9.5 ms | 4.8 ms | 218 ms | 1,204 ms |

Each frequency above uses its own median-total trial. The last four
frequencies account for 53% of the serial-frequency run.

The [integration rules](src/integrate.rs#L141) explain why assembly grows.
For each panel, take its longest edge in metres as h and compute
`kh = 2π f h / 343`. At 400 Hz no panel exceeds the default threshold of
1.5. At 16 kHz, 516 of 528 do. Away from near interactions, those panels
use up to 169 quadrature points per interaction in place of 3 or 7.
Near interactions subdivide first and choose a rule on each leaf.

Replaying the distance and order tests on the fixture gives an estimated
**5.78 million → 50.57 million** matrix quadrature evaluations from 400 Hz
to 16 kHz. This counts the four reflected target positions for each
source, skips the physical diagonal, and counts points at subdivision
leaves. Near interactions contribute 1.97 → 4.33 million. Most of the
increase comes from the regular, non-subdivided interactions. These are
geometry-based counts, separate from the clock measurements.

## CPU samples

Separate Linux `perf` recordings sampled user CPU time at 997 Hz across
both workers. Each recording covers the whole process, including setup,
warm-up and all three trials. These percentages have a different denominator
from the wall times above. Columns overlap because the compiler inlines
the kernel and trigonometry inside the integration loops.

| Workload | Samples | `accumulate` | `fast_sin_cos` | `round` | `subdivide` | Top complex f64 GEMM microkernel |
|---|---:|---:|---:|---:|---:|---:|
| Waveguide, sequential frequencies | 55,047 | 82.4% | 54.1% | 5.9% | 15.2% | — |
| Sphere 2,000 | 8,353 | 51.5% | 36.4% | 3.4% | 16.6% | 16.6% |
| Recessed cylinder 4,000, f64 | 32,309 | 34.4% | 23.8% | 2.5% | 14.3% | 39.3% |

[The shared kernel](src/integrate.rs#L102) computes distance, phase,
and complex operator contributions at every quadrature point. Its
[phase calculation](src/integrate.rs#L59) includes range reduction and
two polynomials. The release binary also calls a separate `round` routine.
The table counts all samples in that symbol without inferring a caller.
The dense LU backend already uses a SIMD matrix multiplication kernel
(`gemm_v0_gemm_microkernel_c64_simd512_load_m24_n4` on this VM).

For `accumulate`, `fast_sin_cos` and `subdivide`, I mapped sampled addresses
to inline frames with GNU `addr2line -afiC` and counted each matching
function once per sample. For `round` and GEMM I used the sampled symbol.
To inspect the inline frames, run
`perf script -i wave.data -F ip,dso,dsoff`. For addresses in the benchmark,
add the executable segment's virtual address minus its file offset
(from `readelf -lW`, here 0x1000) to the reported DSO offset before
passing it to `addr2line -e target/release/examples/bench -afiC`.
Optimized code can move instructions between source lines. Treat these
shares as approximate locations of work. They cannot predict savings.

## What to investigate next

1. **Benchmark the shared phase calculation first.** Compare scalar and
   batched evaluation across quadrature points, including range reduction,
   before changing the quadrature order. Test both the 3-point loop and
   the longer oscillatory loop. Check `fast_sin_cos_accuracy`, analytical
   sphere errors and the stored complex waveguide responses. As a scale
   estimate, halving assembly alone would save 40% of waveguide solve time
   versus 19% on the 2,000-panel sphere, assuming other phases stay fixed.
2. **For fully driven bodies, measure reuse between matrix and RHS.**
   Both passes visit the same off-diagonal pairs and recompute distances
   and phase. A fused pass would need to account for the column-parallel
   matrix and row-parallel RHS and avoid extra work for sparse drives.
3. **For large systems, measure LU separately across sizes and thread
   counts.** The cylinder results show why faster integration alone has
   limited upside here. For multiple drives at the same frequency, measure
   the existing `solve_frequency_multi` path that shares a factorization.
4. **For single solves, isolate setup.** Preparing the 1,904-panel cylinder
   took 706 ms against an 814 ms solve. Time validation, geometry and
   [static correction construction](src/solver.rs#L205) separately before
   deciding what to cache. Reuse the prepared problem across sweeps.

## Reproduce

This Linux x86-64 VM exposed two Xeon Platinum 8259CL vCPUs. The run used
Rust 1.100.1, locked dependencies, the release profile with line tables for
the solver package, and no CPU-specific compiler flags. These are local
baselines. Timing on other CPUs, larger thread pools, WebAssembly, or
multiple simultaneous drives needs separate measurement.

```sh
export RAYON_NUM_THREADS=2
cargo build --release --locked --example bench \
  --config 'profile.release.package.boundary-element-solver.debug="line-tables-only"'
bench=target/release/examples/bench
"$bench" profile > timings.csv
for case in wave sphere2000 disc4000; do
  perf record -F 997 -e cpu-clock:u -o "$case.data" -- "$bench" profile "$case" > "$case.csv"
  perf report --stdio -i "$case.data" --no-children
done
```

The first CSV is the unprofiled timing run. Trial 0 is the warm-up.
The original study reused one preparation across all trials. The current
[benchmark](examples/bench.rs) prepares once **per trial**, repeats
`setup_s` for each frequency in that trial and adds four known radiators.
Count setup only once per trial. The profiles above predate that change,
so new whole-process samples will include more setup work.

To isolate one workload, pass its name after `profile`. List cases with
`cargo run --release --locked --example bench -- record --help`. The original
`cargo run --release --example bench -- both` still reports best-of-three
results for the full synthetic set.
