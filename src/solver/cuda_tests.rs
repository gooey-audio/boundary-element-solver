use super::*;
use crate::testing::{octasphere, restrict_to_symmetry};
use std::io::Write;
use std::process::{Command, Stdio};

#[test]
#[ignore = "requires the CUDA NVRTC library, no GPU needed"]
fn compile_cuda_kernels() {
    let ptx = compile().unwrap().to_src();
    assert!(ptx.contains(".entry assemble("));
    assert!(ptx.contains(".entry patch("));
}

fn sphere(symmetry: Symmetry, precision: Precision) -> PreparedProblem {
    let mesh = restrict_to_symmetry(&octasphere(0.1, 4, 1), symmetry);
    let problem = Problem {
        mesh,
        velocities: [(1, C::new(1.0, 0.2))].into(),
        observation_points: vec![[0.2, 0.1, 1.0]],
        ..Default::default()
    };
    let mut options = SolveOptions {
        symmetry,
        precision,
        compute_surface_pressure: true,
        ..Default::default()
    };
    options.quadrature.far_ratio = 2.6;
    PreparedProblem::new(problem, options).unwrap()
}

#[test]
#[ignore = "requires a C++ compiler with GNU sincos, no GPU needed"]
fn host_kernel_matches_rust_assembly() {
    let exe = std::env::current_exe().unwrap().with_extension("host");
    assert!(Command::new("c++")
        .args([
            "-std=c++17",
            "-ffp-contract=off",
            "tests/cuda/host.cpp",
            "-o"
        ])
        .arg(&exe)
        .status()
        .unwrap()
        .success());
    for symmetry in [Symmetry::Off, Symmetry::X, Symmetry::XY] {
        let prep = sphere(symmetry, Precision::F64);
        let n = prep.num_unknowns();
        let (rules, near) = classify(&prep);
        assert!(rules.contains(&255) && rules.iter().any(|&r| r != 255 && r != 0));
        let indices: Vec<_> = near
            .iter()
            .enumerate()
            .flat_map(|(j, rows)| rows.iter().map(move |&i| (j * n + i) as u32))
            .collect();
        for (k, im) in [(5., 0.), (19., -0.04), (55., -0.018)] {
            let alpha = C::new(0., im);
            let osc: Vec<_> = prep
                .elements
                .iter()
                .map(|e| oscillatory_rule(e, k, &prep.options.quadrature))
                .collect();
            let packed = pack(&prep, k, &osc);
            let values = patches(&prep, &near, k, alpha, &osc);
            let mut child = Command::new(&exe)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap();
            let mut input = std::io::BufWriter::new(child.stdin.take().unwrap());
            for len in [
                n,
                prep.reflections.len(),
                indices.len(),
                packed.points.len(),
            ] {
                input.write_all(&(len as u32).to_ne_bytes()).unwrap();
            }
            for x in [k, im]
                .into_iter()
                .chain(prep.elements.iter().flat_map(panel))
            {
                input.write_all(&x.to_ne_bytes()).unwrap();
            }
            input.write_all(&rules).unwrap();
            for x in packed.points.into_iter().flatten() {
                input.write_all(&x.to_ne_bytes()).unwrap();
            }
            for x in packed.spans.into_iter().flatten() {
                input.write_all(&x.to_ne_bytes()).unwrap();
            }
            for x in prep.reflections.iter().flatten() {
                input.write_all(&x.to_ne_bytes()).unwrap();
            }
            for x in &indices {
                input.write_all(&x.to_ne_bytes()).unwrap();
            }
            for x in values.into_iter().flatten() {
                input.write_all(&x.to_ne_bytes()).unwrap();
            }
            drop(input);
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success());
            let expected = assemble_matrices::<C>(&prep, k, alpha, &osc, Default::default()).0;
            assert_eq!(out.stdout.len(), n * n * 24);
            let (double, single) = out.stdout.split_at(n * n * 16);
            for (i, v) in expected.iter().flat_map(|v| [v.re, v.im]).enumerate() {
                let d = f64::from_ne_bytes(double[8 * i..8 * i + 8].try_into().unwrap());
                let s = f32::from_ne_bytes(single[4 * i..4 * i + 4].try_into().unwrap());
                assert!(
                    (d - v).abs() <= 2e-13 * (1. + v.abs()),
                    "{symmetry:?} k={k} i={i} {d} vs {v}"
                );
                assert_eq!(s, d as f32);
            }
        }
    }
    std::fs::remove_file(exe).unwrap();
}

#[test]
#[ignore = "requires an NVIDIA GPU and CUDA 12"]
fn hardware_multi_drive() {
    let mut gpu = CudaSolver::new(0).unwrap();
    for (precision, tol) in [(Precision::F64, 1e-9), (Precision::F32, 1e-3)] {
        let prep = sphere(Symmetry::XY, precision);
        let mut drives = vec![
            prep.element_velocities().to_vec(),
            vec![C::default(); prep.num_unknowns()],
        ];
        drives[1][0] = C::new(-0.2, 0.9);
        let mut device = gpu.prepare(&prep).unwrap();
        for hz in [250., 3000.] {
            let cpu = solve_frequency_multi(&prep, hz, &drives).unwrap();
            let results = device.solve_multi(hz, &[&drives[0], &drives[1]]).unwrap();
            assert_eq!(results.len(), cpu.len());
            for (a, b) in cpu.iter().zip(results) {
                for (x, y) in a
                    .surface_pressure
                    .as_ref()
                    .unwrap()
                    .iter()
                    .zip(b.surface_pressure.unwrap())
                {
                    assert!((x - y).norm() <= tol * (1. + x.norm()));
                }
            }
        }
    }
}
