# Working on the BEM solver

Use stable Rust, locked dependencies and release builds for numerical work.
The native solver, CLI and WebAssembly wrapper share the numerical core.
Keep benchmark logging outside the solver's hot loops.
Keep benchmark, fixture and measurement tools in Rust. Put tooling-only
dependencies under `[dev-dependencies]` and exercise them with Cargo tests.

## Before and after a performance change

1. Read [PERFORMANCE.md](PERFORMANCE.md), [the experiment log](benchmarks/FINDINGS.md)
   and the [fixture notes](tests/data/known/README.md). Pick an unused
   experiment name. On an otherwise idle machine, **before editing**, run
   the following from the repository root with stable Rust.

   ```sh
   run=target/benchmarks/experiment-01
   cargo run --release --locked --example bench -- record "$run/before.json" --threads 2
   ```

2. Change one thing. Keep the machine, compiler, flags, lockfile, thread
   count, benchmark harness, mesh, options and frequency list fixed. Run
   the checks separately from timing. Fix accuracy failures before making
   any speed claim. Never regenerate expected results to make a change pass.

   ```sh
   cargo fmt --all --check
   cargo clippy --workspace --locked --all-targets --release -- -D warnings
   cargo test --workspace --locked --release
   ```

3. Record the candidate and compare. Restore the same `run` variable if
   using a new shell. Runs never overwrite an existing capture.

   ```sh
   cargo run --release --locked --example bench -- record "$run/after.json" --threads 2
   cargo run --release --locked --example bench -- compare "$run/before.json" "$run/after.json" > "$run/comparison.md"
   ```

   For quick iteration add the same `--case sphere2000` (or another case
   from `record --help`) to **both** records. Use the full suite for a
   general conclusion. For close results use `--trials 9` on both runs.
   Each case has one excluded warm-up followed by three measured trials
   by default. The table reports each phase's independent median and
   range. Negative time changes are faster. The tool checks input fingerprints and environment.
   The Rust runner can compare archived version 1 captures with each other.
   Record both sides of a new experiment with the same runner.
   A fixture or harness change starts a new baseline. Capture setup separately
   from solve time and never sum overlapping sweep timers.
   Fully driven solves without X parity include RHS work in `assembly_s`
   and report zero separate `rhs_s`. Across a change in assembly strategy,
   add these two timers per trial before computing the median. For multiple
   excitations count shared assembly only once per frequency.

4. Append the hypothesis, source revisions or patch identifiers, conditions,
   median and range, regressions, accuracy checks and interpretation to
   [benchmarks/FINDINGS.md](benchmarks/FINDINGS.md). Include negative
   results. Preserve evidence for publishable claims outside ignored
   `target/` before cleaning. Repeat close comparisons in reverse order.
   Keep simulations, hardware measurements and extrapolations distinct.
   Keep the A520G2 approximation explicitly labelled as a proxy.

For the CLI comparison of separate versus shared factorizations, save
both release `horn-bem` binaries. Use the [LU experiment](benchmarks/FINDINGS.md#2026-12-17--sharing-lu-across-cli-drives)
and `bench lu --help`. This comparison expects a separate-solve baseline
and a shared-solve candidate. The standard single-drive suite does not
exercise repeated velocity rows.

For preparation changes, also run
`cargo run --release --locked --example bench -- setup --threads 2 > "$run/setup-before.csv"`
and repeat with `setup-after.csv`. Trial 0 is a warm-up. Include setup
plus the first solve per trial when reporting single-use latency. An
explicit drive can activate additional static corrections on first use.

## CUDA batch comparisons

Follow [GPU.md](GPU.md) for the optional worker, host kernel checks and
hardware tests. The standard `bench record` exercises CPU code even in a
CUDA-enabled build. Use `gpu_batch verify --trials 3 < jobs.jsonl` on a
CUDA host for paired CPU and GPU runs. Preserve inputs, raw output, git
revision, build flags, driver, device model and thread count. Check for
failed or missing rows before reporting throughput. Include separate
whole-shard wall time for cloud costs. A Modal run uploads the binary and
inputs and incurs charges. Local host tests do not establish GPU speed
or correctness on hardware.
