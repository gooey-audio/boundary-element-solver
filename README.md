# Boundary Element Solver

A Rust library for exterior acoustic radiation from closed, triangulated bodies.
Give it a surface mesh, normal velocities and observation points. It returns
complex pressure, force and impedance by tag, radiated power and optional
per-triangle pressure. The same solver runs natively and in WebAssembly.

The solver uses the 3D Helmholtz equation, Burton–Miller coupling and constant
pressure on each triangle. It supports mirror symmetry, f32 or f64 dense LU,
and multiple excitations per factorization. Native builds use Rayon. Browser
builds run on one thread per instance.

For large searches, see the [experimental CUDA batch solver](GPU.md) for
local and Modal runs, paired CPU checks and hardware limitations.

## Rust

Add the library to your project.

```sh
cargo add --git https://github.com/gooey-audio/boundary-element-solver boundary-element-solver
```

Prepare the geometry once and reuse it across a sweep.

```rust
use boundary_element_solver::{testing::icosphere, Complex64, PreparedProblem, Problem, solve_sweep};

fn main() -> Result<(), boundary_element_solver::BemError> {
    let problem = Problem {
        mesh: icosphere(0.1, 6, 7), // radius 0.1 m, tag 7
        velocities: [(7, Complex64::new(1.0, 0.0))].into(),
        observation_points: vec![[0.0, 0.0, 2.0]],
        ..Problem::default()
    };
    let prepared = PreparedProblem::new(problem, Default::default())?;
    solve_sweep(&prepared, &[500.0, 1000.0], |r| {
        println!("{} Hz, {} Pa", r.frequency_hz, r.pressure_at_points[0]);
    })?;
    Ok(())
}
```

For your own mesh, use metres, zero-based vertex indices and one tag per
triangle. Wind triangles counterclockwise as seen from the fluid. Positive
normal velocity points into the fluid. The time convention is `exp(+iωt)`.
The [formulation and validation notes](FORMULATION.md) cover the equations,
options, analytical comparisons and mesh limitations.

### Independent sources

For a mesh with independently driven patches tagged 10 and 11, solve both
unit responses together. This example uses a volume velocity of 1 L/s per
source and a complex weight on the second source at one frequency.

```rust
let flow = Complex64::new(1e-3, 0.0);
let drives = [
    prepared.volume_velocity_excitation(10, flow)?,
    prepared.volume_velocity_excitation(11, flow)?,
];
let fields = boundary_element_solver::solve_frequency_multi(&prepared, 1000.0, &drives)?;
let weight = Complex64::from_polar(0.8, -0.5);
let pressure = fields[0].pressure_at_points[0] + weight * fields[1].pressure_at_points[0];
```

Each additional mix reuses the complex pressure transfers. Use
`solve_sweep_multi` for a frequency grid. A full mesh with exactly mirrored
triangle ordering can use `prepared.with_x_parity()?` to halve dense matrix
storage while retaining independent sources. See [full-mesh symmetry](FORMULATION.md#full-meshes-with-independent-mirrored-sources)
for the ordering and reconstruction rules.

## JSON CLI

The native executable retains the name `horn-bem` and accepts a file or stdin.
Try the [two-panel symmetry example](examples/octahedron.json) from this checkout.

```sh
cargo run --locked --release --bin horn-bem -- examples/octahedron.json
```

The CLI prints one JSON object per frequency in input order. Complex numbers
are `[real, imaginary]`. The [JSON interface](FORMULATION.md#6-json-cli-horn-bem)
also supports per-frequency element velocities.

## Browser

Download **boundary-element-solver-web** from a successful
[GitHub Actions run](https://github.com/gooey-audio/boundary-element-solver/actions/workflows/ci.yml).
Extract it into a directory called `pkg` served by your app. Keep the JavaScript
module and its adjacent `_bg.wasm` file together. TypeScript declarations are
included. The following ES module uses the example JSON from this repository.

```js
import init, { Solver } from "./pkg/boundary_element_solver.js";

await init();
const input = await (await fetch("./examples/octahedron.json")).text();
const solver = new Solver(input);
try {
  const result = JSON.parse(solver.solve(500));
  console.log(solver.unknowns, result.pressure_at_points[0]);
} finally {
  solver.free();
}
```

The constructor ignores the CLI frequency list. Call `solve(hz)` once per
frequency on the same instance. Use a Web Worker for larger solves so the UI
stays responsive. Each matrix alone takes 8 N² bytes in f32 or 16 N² in f64
for N triangles after symmetry reduction. An instance keeps its matrix
for the next frequency until `free()`, and WebAssembly memory never shrinks:
terminate the worker to return it. Budget for scratch space and each
additional worker. The browser accepts fixed tag or element velocities.

### Build the web module from a Cargo dependency

A Rust application can resolve the native library and web bindings from
the same Git commit. Include the following entries in its Cargo manifest.

```toml
[dependencies]
boundary-element-solver = { git = "https://github.com/gooey-audio/boundary-element-solver", branch = "main" }

[target.'cfg(target_arch = "wasm32")'.dependencies]
boundary-element-solver-wasm = { git = "https://github.com/gooey-audio/boundary-element-solver", branch = "main" }
```

Refresh the two packages together, then build the web module with the
application's lockfile and matching wasm-bindgen CLI.

```sh
cargo update -p boundary-element-solver -p boundary-element-solver-wasm
cargo build --locked --release --target wasm32-unknown-unknown -p boundary-element-solver-wasm
wasm-bindgen --target web --out-dir pkg --out-name boundary_element_solver \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/boundary_element_solver_wasm.wasm"
```

## Build and test

Use a stable Rust toolchain and release builds for numerical tests.
The browser tests also use Node.js and Chrome. Set `CHROME` to your Chrome
executable if it is not available as `google-chrome`.

```sh
cargo test --workspace --locked --release
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --locked --version '=0.2.126' --bin wasm-bindgen
scripts/build-wasm.sh
node --test tests/wasm.mjs
scripts/test-browser.sh
```

The build writes the web package to `pkg/`. Keep the wasm-bindgen CLI version
in sync with `Cargo.lock`. The [workflow](.github/workflows/ci.yml) runs on
pushes, pull requests and manual dispatch. It uploads the package after the
native tests, native/WebAssembly comparisons and Chrome smoke test pass.

The tests cover singular quadrature, mesh orientation, analytical sphere and
dipole fields, convergence, discrete equation residuals, symmetry, multiple
drives, ordered callbacks and a stored waveguide sweep. To time the solver on
your hardware, run `cargo run --release --example bench -- both`.

The benchmark, fixture generator and polar CSV export are Rust examples.
Run `cargo run --release --locked --example bench -- record --help` or
`cargo run --release --locked --example fixtures -- --help` for options.

For repeatable before-and-after runs, follow the [benchmark workflow](AGENTS.md).
See the [native hotspot report](PERFORMANCE.md) and [experiment log](benchmarks/FINDINGS.md)
for results. The [known radiator fixtures](tests/data/known/README.md)
include a bare driver, 12-inch square plywood baffle, Tritonia-S reconstruction
and A520G2 proxy, with a polar CSV export for REW comparisons.

## License

[MIT](LICENSE) for the solver. The [Tritonia-S adaptation](tests/data/known/README.md#design-provenance) has separate CC BY-NC-SA 4.0 terms.
