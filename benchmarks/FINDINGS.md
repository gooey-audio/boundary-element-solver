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

## Experiments to run

1. Compare scalar and batched trigonometry across short and long quadrature loops.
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
