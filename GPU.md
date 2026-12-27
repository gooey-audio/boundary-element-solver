# Experimental CUDA batch solver

Use this for independent acoustic designs with repeated frequency solves.
One process holds a CUDA context and compiles its kernels once. Each
candidate gets a fresh mesh preparation. Frequencies run in order on one
GPU. Split a large search into independent files to use multiple workers.

The [first A100 runs](benchmarks/FINDINGS.md#2026-12-27--first-a100-runs-waveopt-round-os)
agreed with the CPU to 5.7e-6 worst scaled error in f32. Speedup grew from
3.6× at 1,320 unknowns to an estimated 21× or more at 31,362. Other GPUs
and f64 sweeps are unmeasured, so start with the comparison below on
representative candidates. The CPU is still the default for the library,
`horn-bem` and WebAssembly. A CUDA request fails if CUDA is unavailable.

## Start with a small batch

Build on x86-64 Linux with stable Rust and glibc compatible with Ubuntu
24.04. The launcher uploads this executable. Use the default CPU target
so the remote machine can run it. No CUDA SDK is needed to build.

```sh
cargo build --release --locked --features cuda --example gpu_batch
worker=target/release/examples/gpu_batch
"$worker" pack tests/data/known/bare.json tests/data/known/tritonia-s.json > smoke.jsonl
RAYON_NUM_THREADS=4 "$worker" cpu < smoke.jsonl > cpu.jsonl
```

Install and authenticate the [Modal CLI](https://modal.com/docs/cli/latest)
on the launch machine. The launcher uses [modal shell](https://modal.com/docs/cli/latest/shell)
in noninteractive mode with two local file mounts. CLI flags were checked
with version 1.7.1. The commands below upload the executable and named
input file to Modal and **incur GPU charges**. No registry push or deployed
service is required.

If Modal rejects the workspace's image builder version, set
`MODAL_IMAGE_BUILDER_VERSION=2025.06` for the command. The first run pulls
and builds the CUDA image, which took 88 s.

```sh
"$worker" modal smoke.jsonl --gpu A100 --threads 4 --verify 3 > check.jsonl
```

Inspect each line for numerical agreement and speedup. Repeat with a
representative sample from the search, including its largest meshes and
highest frequencies. For production, omit verification to skip CPU replays.

```sh
"$worker" modal candidates.jsonl --gpu A100 --threads 4 > results.jsonl
```

The launcher uses `nvidia/cuda:12.8.1-devel-ubuntu24.04` and requests
four CPU cores by default. Use simple filenames with letters, digits,
dots, hyphens or underscores. Keep each shard comfortably within the
[one-hour shell limit](https://modal.com/docs/cli/latest/shell).
[GPU sandboxes can be preempted](https://modal.com/docs/guide/sandbox-resources).
Keep the launcher connected. Successful rows are flushed as they finish.
On failure, retain completed IDs and resubmit only failed or missing jobs
to a new output path. There is no automatic retry or detached queue.

For an existing NVIDIA host with the CUDA 12.8 driver-compatible runtime,
NVRTC and cuSOLVER on the loader path, use the same worker directly.

```sh
export RAYON_NUM_THREADS=4
"$worker" verify --trials 3 < smoke.jsonl > check.jsonl
"$worker" cuda < candidates.jsonl > results.jsonl
```

## Data and timing

Each input line has a string `id` and an `input` object using the existing
[horn-bem schema](FORMULATION.md). Use unique IDs. The `pack` command
uses each source path as its ID. The worker keeps one candidate and its
outputs in memory at a time. Each output line carries the ID, 1-based
line number and backend. Invalid jobs produce an error row and a nonzero
final exit status. A startup failure can occur before any rows are written.

- `cpu` and `cuda` return `setup_s`, `elapsed_s` and ordered `results` in the
  usual frequency result format. Adjacent equal frequencies with explicit
  drive rows share one LU in groups of up to 16.
- `verify` runs one excluded warm-up per backend, then alternates order.
  The CPU uses its usual parallel sweep for default drives. Fresh preparation
  prevents one backend from warming the other's lazy corrections. Times
  include preparation, device uploads, solves, fields and teardown. They
  exclude process startup, CUDA context creation, JIT compilation, JSON and
  network costs. Measure wall time for the whole shard separately for cost
  planning.
- `speedup` is median CPU seconds divided by median CUDA seconds. Values
  below 1 mean CUDA was slower. Each row includes both raw timing arrays,
  GPU model, precision, thread count and worst scaled error. Keep the input,
  output and git revision together.
- Every warm-up and trial checks complex field pressures, force, impedance,
  radiated power and any requested surface pressures. The error per value
  is `abs(cuda - cpu) / (1 + abs(cpu))` in the solver's SI units. The screen
  rejects errors over `1e-8` for f64 or `1e-3` for f32. These engineering
  checks give no relative guarantee near acoustic nulls. Enable
  `compute_surface_pressure` for deeper checks and separately validate the
  search objective and ranking before using f32.

## Rust API and scope

```rust
use boundary_element_solver::{BemError, CudaSolver, PreparedProblem};

fn sweep(gpu: &mut CudaSolver, mesh: &PreparedProblem, hz: &[f64]) -> Result<(), BemError> {
    let mut problem = gpu.prepare(mesh)?;
    for &f in hz {
        let result = problem.solve(f)?;
        println!("{} {}", f, result.radiated_power);
    }
    Ok(())
}
// Construct CudaSolver::new(0)? once outside the candidate loop.
// problem.solve_multi(f, &[&drive_a, &drive_b]) shares a factorization.
```

The CPU classifies pairs once per mesh, retaining a byte per pair on
device. The CUDA kernel evaluates regular K and W integrals in f64.
Each column uses the same 3-point, 7-point and oscillatory rules as Rust.
While that kernel runs, Rust computes entries containing any diagonal
or near image using the existing singular and adaptive rules. A second
kernel writes these entries into the device matrix. The matrix stays on
device through [cuSOLVER](https://docs.nvidia.com/cuda/cusolver/index.html)
pivoted complex LU and substitution. RHS construction, static corrections,
field evaluation and integrated observables remain on CPU.

Small meshes, many near pairs, fully driven surfaces and large observation
grids can limit gains. The GPU path supports Off, X and XY symmetry, with
no explicit even/odd X parity decomposition. The indexing limit is 65,535
panels. Memory usually limits the solve earlier. Allow 8 or 16 bytes per
matrix entry for f32 or f64, respectively, plus cuSOLVER workspace
(potentially another matrix), the classification table, patches and rules.

## Checks

```sh
cargo test --release --locked --features cuda --example gpu_batch
# Linux with a C++ compiler, executes the kernel bodies serially.
cargo test --release --locked --features cuda --lib host_kernel_matches_rust_assembly -- --ignored
# Requires NVRTC, works without a GPU.
cargo test --release --locked --features cuda --lib compile_cuda_kernels -- --ignored
# Requires a CUDA device and libraries. Exercises both precisions and complex drives.
cargo test --release --locked --features cuda --lib hardware_multi_drive -- --ignored
```
