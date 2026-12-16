#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build --locked --release -p boundary-element-solver-wasm --target wasm32-unknown-unknown
wasm-bindgen --target web --out-dir pkg --out-name boundary_element_solver \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/boundary_element_solver_wasm.wasm"
# Identify the JS as ES modules for Node and bundlers as well as browsers.
printf '%s\n' '{"type":"module","private":true,"main":"./boundary_element_solver.js","types":"./boundary_element_solver.d.ts"}' > pkg/package.json
