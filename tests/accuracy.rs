//! Check convergence to a known field and the algebraic error separately.

use boundary_element_solver::testing::{
    octasphere, pulsating_sphere_impedance, pulsating_sphere_pressure, restrict_to_symmetry,
};
use boundary_element_solver::*;
use std::f64::consts::TAU;

#[test]
fn refining_a_sphere_reduces_complex_field_and_power_error() {
    let radius = 0.1;
    let velocity = Complex64::new(0.6, -0.8);
    let options = SolveOptions {
        symmetry: Symmetry::XY,
        ..Default::default()
    };
    let frequency = 500.0;
    let k = TAU * frequency / options.sound_speed;
    let exact_p = pulsating_sphere_pressure(
        radius,
        2.0,
        k,
        options.density,
        options.sound_speed,
        velocity,
    );
    let exact_z = pulsating_sphere_impedance(radius, k, options.density, options.sound_speed);
    let exact_power = 0.5 * exact_z.re * velocity.norm_sqr();
    let mut previous = [f64::INFINITY; 2];
    for subdivisions in [4, 8, 16] {
        let full = octasphere(radius, subdivisions, 7);
        let problem = Problem {
            mesh: restrict_to_symmetry(&full, options.symmetry),
            velocities: [(7, velocity)].into(),
            observation_points: vec![[0.0, 0.0, 2.0]],
            ..Default::default()
        };
        let prep = PreparedProblem::new(problem, options).unwrap();
        let result = solve_frequency(&prep, frequency).unwrap();
        let errors = [
            (result.pressure_at_points[0] - exact_p).norm() / exact_p.norm(),
            (result.radiated_power - exact_power).abs() / exact_power,
        ];
        for (error, last) in errors.iter().zip(previous) {
            assert!(
                *error < last,
                "subdivisions {subdivisions}: {errors:?} vs {previous:?}"
            );
        }
        previous = errors;
    }
    assert!(previous[0] < 0.01 && previous[1] < 0.01, "{previous:?}");
}

#[test]
fn solved_surface_satisfies_the_discrete_burton_miller_equation() {
    // Use a nonuniform complex drive and a symmetry cut so that a swapped
    // matrix index, a missed image or an incorrect phasor sign is visible.
    let mesh = restrict_to_symmetry(&octasphere(0.1, 5, 1), Symmetry::X);
    let frequency = 1800.0;
    for (precision, tolerance) in [(Precision::F64, 1e-12), (Precision::F32, 1e-5)] {
        let options = SolveOptions {
            precision,
            symmetry: Symmetry::X,
            compute_surface_pressure: true,
            coupling_ramp: [0.0, 0.0],
            // debug_operators returns the raw collocation operators.
            quadrature: QuadratureOptions {
                kp_element_average: false,
                ..Default::default()
            },
            ..Default::default()
        };
        let prep = PreparedProblem::new(
            Problem {
                mesh: mesh.clone(),
                ..Default::default()
            },
            options,
        )
        .unwrap();
        let drive: Vec<_> = prep
            .normals()
            .iter()
            .map(|n| Complex64::new(n[1], n[2]))
            .collect();
        let result = solve_frequency_with_velocities(&prep, frequency, &drive).unwrap();
        let p = result.surface_pressure.unwrap();
        let k = TAU * frequency / options.sound_speed;
        let q: Vec<_> = drive
            .iter()
            .map(|v| Complex64::new(0.0, -TAU * frequency * options.density) * v)
            .collect();
        let [v, double, adjoint, w] = debug_operators(&prep, k);
        let alpha = Complex64::new(0.0, -1.0 / k);
        let n = prep.num_unknowns();
        assert_eq!(p.len(), n);
        // Check each row against the scale of the terms in that row.
        for i in 0..n {
            let mut residual = (p[i] + alpha * q[i]) * 0.5;
            let mut scale = (p[i].norm() + (alpha * q[i]).norm()) * 0.5;
            for j in 0..n {
                let ij = i * n + j;
                let lhs = (double[ij] + alpha * w[ij]) * p[j];
                let rhs = (v[ij] + alpha * adjoint[ij]) * q[j];
                residual += rhs - lhs;
                scale += lhs.norm() + rhs.norm();
            }
            let error = residual.norm() / scale;
            assert!(error < tolerance, "{precision:?}, row {i}: {error:e}");
        }
    }
}
