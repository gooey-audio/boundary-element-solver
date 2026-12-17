//! Fixed-mesh numerical drift checks. These snapshots are simulations, not REW data.
use boundary_element_solver::{io::JsonInput, *};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
struct Sample {
    hz: f64,
    impedance: Complex64,
    pressures: [Complex64; 8],
}

fn close(actual: Complex64, expected: Complex64, context: &str) {
    let relative = (actual - expected).norm() / expected.norm();
    assert!(
        relative < 1e-3,
        "{context}: {actual} vs {expected}, relative error {relative:e}"
    );
}

#[test]
fn known_radiators() {
    let reference: BTreeMap<String, Vec<Sample>> =
        serde_json::from_str(include_str!("data/known/reference.json")).unwrap();
    for (name, width, height, depth) in [
        ("bare", 0.1, 0.1, 0.0),
        ("baffle12", 0.3048, 0.3048, 0.0),
        ("tritonia-s", 0.2064, 0.17856, 0.0648),
        ("a520g2-proxy", 0.52, 0.52, 0.235),
    ] {
        let path = format!(
            "{}/tests/data/known/{name}.json",
            env!("CARGO_MANIFEST_DIR")
        );
        let input: JsonInput = serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
        let (problem, frequencies, options) = input.into_parts();
        assert_eq!(options.symmetry, Symmetry::XY);
        assert_eq!(options.precision, Precision::F64);
        let prep = PreparedProblem::new(problem, options).unwrap();
        let mesh = prep.mesh();
        let extent = |axis: usize| mesh.vertices.iter().map(|v| v[axis]).fold(0., f64::max);
        assert!((extent(0) * 2. - width).abs() < 1e-9);
        assert!((extent(1) * 2. - height).abs() < 1e-9);
        // The sampled rolled lip can miss the continuous maximum by a fraction of a mm.
        assert!((extent(2) - depth).abs() < 0.00025);
        assert_eq!(prep.observation_points().len(), 74);
        let mut driven_area = 0.;
        for (i, area) in prep.areas().into_iter().enumerate() {
            if mesh.tags[i] == 2 {
                assert_eq!(prep.element_velocities()[i], Complex64::new(1., 0.));
                assert!(prep.normals()[i][2] > 0.99999);
                assert_eq!(prep.centroids()[i][2], 0.);
                driven_area += 4. * area;
            } else {
                assert_eq!(prep.element_velocities()[i], Complex64::default());
            }
        }
        let ideal = std::f64::consts::PI * 0.0127_f64.powi(2);
        assert!((driven_area / ideal - 1.).abs() < 0.003);
        let frequencies = frequencies.unwrap();
        let samples = &reference[name];
        assert_eq!(frequencies.len(), samples.len());
        for (hz, sample) in frequencies.into_iter().zip(samples) {
            assert_eq!(hz, sample.hz);
            let r = solve_frequency(&prep, hz).unwrap();
            let context = format!("{name} {hz} Hz");
            close(r.impedance_by_tag[&2], sample.impedance, &context);
            // H 0/30/60/90/180, V 30/60/90 degrees.
            for (index, expected) in [0, 6, 12, 18, 36, 43, 49, 55]
                .into_iter()
                .zip(sample.pressures)
            {
                close(
                    r.pressure_at_points[index],
                    expected,
                    &format!("{context} point {index}"),
                );
            }
        }
    }
}
