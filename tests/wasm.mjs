// Exercise the actual web artifact, including its generated JavaScript bindings.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import init, { Solver } from "../pkg/boundary_element_solver.js";

await init({
  module_or_path: readFileSync(new URL("../pkg/boundary_element_solver_bg.wasm", import.meta.url)),
});

const problem = JSON.parse(readFileSync(new URL("./data/round_os90_quick.json", import.meta.url)));
const cli = join(process.env.CARGO_TARGET_DIR ?? "target", "release", "horn-bem");

function compare(actual, expected, tolerance, path) {
  // Compare complex pairs as vectors. A single component may cross zero.
  if (Array.isArray(expected) && expected.length === 2 && typeof expected[0] === "number") {
    assert.equal(actual.length, 2);
    assert.ok(actual.every(Number.isFinite) && expected.every(Number.isFinite), path);
    const delta = Math.hypot(actual[0] - expected[0], actual[1] - expected[1]);
    assert.ok(delta <= tolerance * Math.max(1e-3, Math.hypot(...expected)), path);
    return;
  }
  if (typeof expected === "number") {
    assert.ok(Number.isFinite(actual) && Number.isFinite(expected), path);
    const limit = tolerance * Math.max(1e-3, Math.abs(expected));
    assert.ok(Math.abs(actual - expected) <= limit, `${path}: ${actual} vs ${expected}`);
    return;
  }
  assert.deepEqual(Object.keys(actual).sort(), Object.keys(expected).sort(), path);
  for (const key of Object.keys(expected)) {
    compare(actual[key], expected[key], tolerance, `${path}.${key}`);
  }
}

for (const precision of ["f64", "f32"]) {
  test(`web and native agree for a reused ${precision} solver`, () => {
    const input = {
      ...problem,
      velocities: { 2: [0.6, -0.8] },
      frequencies: [1000, 400],
      options: { ...problem.options, precision, compute_surface_pressure: true },
    };
    const native = execFileSync(cli, ["-", "--threads", "1"], {
      input: JSON.stringify(input),
      encoding: "utf8",
    }).trim().split("\n").map(line => JSON.parse(line));
    assert.equal(native.length, input.frequencies.length);
    const solver = new Solver(JSON.stringify(input));
    try {
      assert.equal(solver.unknowns, 528);
      assert.throws(() => solver.solve(0), /invalid frequency/);
      for (const [i, frequency] of input.frequencies.entries()) {
        const actual = JSON.parse(solver.solve(frequency));
        assert.equal(actual.frequency_hz, frequency);
        assert.equal(actual.pressure_at_points.length, 146);
        assert.equal(actual.surface_pressure.length, solver.unknowns);
        assert.ok(actual.radiated_power > 0);
        delete actual.timings;
        delete native[i].timings;
        compare(actual, native[i], precision === "f64" ? 1e-9 : 5e-4, `${frequency} Hz`);
      }
    } finally {
      solver.free();
    }
  });
}

test("bad inputs throw useful errors across the JS boundary", () => {
  assert.throws(() => new Solver("{"), /invalid JSON input/);
  assert.throws(() => new Solver(JSON.stringify({
    ...problem, element_velocities_by_frequency: [],
  })), /frequency-dependent/);
  assert.throws(() => new Solver(JSON.stringify({
    mesh: { vertices: [], triangles: [], tags: [] },
  })), /no triangles/);
});

test("a sweep reuses its matrix instead of growing memory", async () => {
  // A fresh instance: earlier tests leave free space that would hide growth.
  const web = await import("../pkg/boundary_element_solver.js?memory");
  const { memory } = await web.default({
    module_or_path: readFileSync(new URL("../pkg/boundary_element_solver_bg.wasm", import.meta.url)),
  });
  const solver = new web.Solver(JSON.stringify({
    ...problem, options: { ...problem.options, precision: "f64" },
  }));
  try {
    solver.solve(1000);
    const first = memory.buffer.byteLength;
    for (let f = 400; f <= 4000; f += 400) solver.solve(f);
    const matrix = 16 * solver.unknowns ** 2;
    assert.ok(memory.buffer.byteLength - first < matrix / 2, "memory grew by most of a matrix");
  } finally {
    solver.free();
  }
});
