//! Historical Round OS 90° sweep, including coarse panels up to kh ≈ 22.
//! This checks numerical drift on a fixed mesh. See validation.rs for
//! independent analytical checks of the underlying discretization.

use boundary_element_solver::{io::JsonInput, *};
use serde::Deserialize;

#[derive(Deserialize)]
struct Reference {
    results: Vec<Sample>,
}

#[derive(Deserialize)]
struct Sample {
    frequency_hz: f64,
    pressure_at_points: Vec<Complex64>,
    impedance_tag2: Complex64,
}

fn input() -> JsonInput {
    serde_json::from_str(include_str!("data/round_os90_quick.json")).unwrap()
}

fn check_complex(actual: Complex64, expected: Complex64, context: &str) {
    // The reference has no exact nulls. A complex relative error bound
    // catches phase flips even where the pressure magnitude is unchanged.
    let error = (actual - expected).norm() / expected.norm();
    assert!(
        error < 0.001,
        "{context}: {actual} vs {expected}, relative error {error:e}"
    );
}

#[test]
fn round_os90_quick_sweep() {
    let (problem, frequencies, options) = input().into_parts();
    let frequencies = frequencies.unwrap();
    assert_eq!(options.symmetry, Symmetry::XY);
    assert_eq!(options.precision, Precision::F32);
    let prep = PreparedProblem::new(problem, options).unwrap();
    assert_eq!(prep.num_unknowns(), 528);
    let reference: Reference =
        serde_json::from_str(include_str!("data/round_os90_quick_reference.json")).unwrap();
    let results = solve_sweep(&prep, &frequencies, |_| {}).unwrap();
    assert_eq!(results.len(), 16);
    assert_eq!(results.len(), reference.results.len());
    for (result, sample) in results.iter().zip(reference.results) {
        let f = sample.frequency_hz;
        assert_eq!(result.frequency_hz, f);
        assert_eq!(sample.pressure_at_points.len(), 146);
        assert_eq!(result.pressure_at_points.len(), 146);
        for (i, (&p, expected)) in result
            .pressure_at_points
            .iter()
            .zip(sample.pressure_at_points)
            .enumerate()
        {
            check_complex(p, expected, &format!("{f} Hz, point {i}"));
        }
        check_complex(
            result.impedance_by_tag[&2],
            sample.impedance_tag2,
            &format!("{f} Hz, impedance"),
        );
    }
}

#[test]
fn waveguide_single_precision_agrees_with_double() {
    let (problem, _, options) = input().into_parts();
    let single = PreparedProblem::new(problem.clone(), options).unwrap();
    let double = PreparedProblem::new(
        problem,
        SolveOptions {
            precision: Precision::F64,
            ..options
        },
    )
    .unwrap();
    for f in [400.0, 4000.0, 16000.0] {
        let a = solve_frequency(&single, f).unwrap();
        let b = solve_frequency(&double, f).unwrap();
        assert_eq!(a.pressure_at_points.len(), 146);
        assert_eq!(b.pressure_at_points.len(), 146);
        for (i, (&p, &q)) in a
            .pressure_at_points
            .iter()
            .zip(&b.pressure_at_points)
            .enumerate()
        {
            check_complex(p, q, &format!("{f} Hz, point {i}"));
        }
        check_complex(
            a.impedance_by_tag[&2],
            b.impedance_by_tag[&2],
            &format!("{f} Hz, impedance"),
        );
    }
}
