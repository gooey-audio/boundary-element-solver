# Known radiator fixtures

These four inputs are reproducible **simulation cases**. No hardware measurements
have been collected. The existing [Round OS 90°](../round_os90_quick.json)
remains a separate historical regression. All dimensions below are in mm,
while the JSON coordinates are in metres.

| CLI input | Quarter panels | Physical interpretation |
|---|---:|---|
| [bare.json](bare.json) | 288 | Bare driver control, a flat 25.4 mm radiator on a rigid 100 mm diameter, 60 mm deep cylinder. No baffle or guide. |
| [baffle12.json](baffle12.json) | 600 | The same source flush at the centre of a solid 304.8 × 304.8 × 19.05 mm plywood baffle (12 × 12 × ¾ inches). The rigid rear housing extends to z = −60 mm. |
| [tritonia-s.json](tritonia-s.json) | 720 | Free-standing Tritonia-S reconstruction, 206.4 × 178.56 mm flange, 64.8 mm long, 25.4 mm throat. |
| [a520g2-proxy.json](a520g2-proxy.json) | 1,392 | **Approximation only** of the ATH A520G2 and T520-25-STD-1 combination. 520 mm diameter, 174 mm nominal body depth plus 61 mm adapter, 25.4 mm throat, 12° included entrance angle. |

The controls assume a flush piston with no bore or mounting recess. The
plywood faces are rigid, with no flexure, absorption or leakage. The common
driver housing is an assumption. The bare case still needs a closed body
for this exterior solver. All cases prescribe 1 m/s outward velocity on
tag 2 and zero on tag 1, with the exit centred at the origin, +Z forward,
+X horizontal and +Y vertical. XY symmetry reflects a quarter mesh.
Air uses 343 m/s and 1.21 kg/m³. These are ideal source conditions, so
a voltage-driven compression driver's absolute SPL will differ.

## Design provenance

- Marcel Batík's [Tritonia-S Ath script](https://at-horns.eu/ext/Tritonia-S.txt),
  [drawing](https://at-horns.eu/img/tritonia/ATH-Tritonia-S-drawing.png)
  and [OS-SE equations](https://at-horns.eu/release/OS-SE%20Waveguide.pdf)
  define the flare and cubic rounded-rectangle morph. We used the two
  axial mouth radii for the target half extents, scaled the corner radius
  to 8.64 mm, simplified the outside and omitted fasteners and the example
  cabinet. This is an independent discretization, not a kit CAD export.
  The Tritonia-S parameter adaptation in [the generator](../../../examples/fixtures/geometry.rs)
  and its generated Tritonia-S mesh are distributed under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/),
  as is the source script (Marcel Batík, January 2025). Keep these separate
  from the MIT solver when redistributing or planning commercial use.
- The [Gen2 catalog](https://www.at-horns.eu/gen2.html) specifies the
  envelope and adapter entrance. The exact optimized curves were unavailable.
  The proxy fits the [R-OSSE paper's example shape factors](https://at-horns.eu/release/R-OSSE%20Waveguide%20rev7.pdf)
  to the nominal body depth and radius. It assumes a quadratic adapter
  ending at 26 mm radius, a matched entrance slope, and an 8 mm return wall.
  The sampled maximum z is 234.82 mm. **Do not attribute its response to
  the actual product or use its error to judge solver accuracy.**

## Reproduce and extend

From the repository root, use Cargo and the native CLI.

```sh
cargo run --release --locked --example fixtures -- generate --out target/regenerated
cargo test --locked --release --test known
cargo build --locked --release --bin horn-bem
target/release/horn-bem tests/data/known/tritonia-s.json > target/tritonia.jsonl
cargo run --release --locked --example fixtures -- polars < target/tritonia.jsonl > target/tritonia.csv
```

Running `generate` without `--out` rewrites the four tracked inputs.
The [reference](reference.json) stores simulated complex pressures at
eight angles and tag 2 impedance at all three frequencies from the
unoptimized solver at `81384a7`. It is deliberately independent of the
generator. The test checks drift below 0.1% relative error.

For an axisymmetric measured or CAD-derived profile use
`cargo run --release --locked --example fixtures -- generate --profile profile.csv --out target/my-guide`.
Supply a header `radius_mm,z_mm`, then one point per line from `12.7,0`
through the adapter, flare, rolled lip, outside, and rear housing to the
rear axis (radius zero). The generator adds the source disk. Use a simple
non-crossing contour with no duplicate points. Only use geometry you have
permission to share. Give a verified profile its own name and provenance,
retain the proxy for historical comparisons and add a case to the benchmark
and regression tests with a new baseline.

## REW comparison protocol

1. Record the driver, exit dimensions, adapter and mounting details, actual
   housing and baffle dimensions, temperature, microphone/calibration,
   level, room, time window and acquisition date. Photograph the assembly.
   Keep raw REW sessions and exported traces with the run identifier.
2. Use a 2 m radius about the exit centre. Positive horizontal and vertical
   arcs each run from 0° forward through 90° sideways to 180° behind, every
   5°. The JSON stores H then V, including both on-axis samples. If the
   physical pivot is elsewhere, transform observation points in a copy.
3. Compare each orientation with its on-axis magnitude at the **same
   frequency** using the same gate and smoothing. Subtract the measured
   on-axis dB value from each measured angle and compare with the CSV
   `db_relative_to_axis`. Keep raw on-axis traces too. Use one driver and
   level throughout, and record any change in gain or time reference.
4. The 1, 4 and 10 kHz anchors keep timing runs bounded. Make a separate
   input with the desired `frequencies` for a dense sweep. Check numerical
   convergence before interpreting differences, particularly at 10 kHz.
   `cargo run --release --locked --example fixtures -- generate --refine 2 --out target/finer` increases
   angular and profile sampling. This roughly quadruples the panel count
   and increases dense matrix memory by about 16×.
   The benchmark meshes have no established frequency accuracy limit.
