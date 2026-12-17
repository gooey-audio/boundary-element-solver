//! Compare two CLI builds with two independent drives at the same frequency.
use super::{workload, Result};
use boundary_element_solver::{Complex64, FrequencyResult};
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

pub const CASES: &[&str] = &["sphere980", "disc1904", "disc4000", "disc4000f32"];

fn input(case: &str) -> Result<Vec<u8>> {
    let (problem, hz, options) = workload(case);
    let mut drives = vec![vec![Complex64::default(); problem.mesh.tags.len()]; 2];
    let mut active = 0;
    for (i, tag) in problem.mesh.tags.iter().enumerate() {
        if let Some(&v) = problem.velocities.get(tag) {
            drives[active % 2][i] = v;
            active += 1;
        }
    }
    Ok(serde_json::to_vec(&serde_json::json!({
        "mesh": problem.mesh,
        "observation_points": problem.observation_points,
        "frequencies": [hz[0], hz[0]],
        "element_velocities_by_frequency": drives,
        "options": options,
    }))?)
}

fn run(bin: &Path, threads: usize, input: &[u8]) -> Result<([FrequencyResult; 2], f64)> {
    let start = Instant::now();
    let mut child = Command::new(bin)
        .arg("--threads")
        .arg(threads.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    child.stdin.take().unwrap().write_all(input)?;
    let out = child.wait_with_output()?;
    let wall = start.elapsed().as_secs_f64();
    if !out.status.success() {
        return Err(format!(
            "{} failed: {}",
            bin.display(),
            String::from_utf8_lossy(&out.stderr)
        )
        .into());
    }
    let rows = serde_json::Deserializer::from_slice(&out.stdout)
        .into_iter::<FrequencyResult>()
        .collect::<serde_json::Result<Vec<_>>>()?;
    Ok((
        rows.try_into().map_err(|_| "expected two output rows")?,
        wall,
    ))
}

pub fn compare(
    before: &Path,
    after: &Path,
    case: &str,
    threads: usize,
    trials: usize,
) -> Result<()> {
    let input = input(case)?;
    let mut csv = csv::Writer::from_writer(std::io::stdout().lock());
    csv.write_record([
        "case",
        "threads",
        "trial",
        "build",
        "factorizations",
        "lu_s",
        "solve_total_s",
        "cli_wall_s",
    ])?;
    for trial in 0..=trials {
        let (a, b) = if trial % 2 == 1 {
            (run(before, threads, &input)?, run(after, threads, &input)?)
        } else {
            let b = run(after, threads, &input)?;
            (run(before, threads, &input)?, b)
        };
        for (x, y) in a.0.iter().zip(&b.0) {
            let tol = if case == "disc4000f32" { 1e-4 } else { 1e-10 };
            if x.pressure_at_points.len() != 100
                || y.pressure_at_points.len() != 100
                || x.pressure_at_points
                    .iter()
                    .zip(&y.pressure_at_points)
                    .any(|(&p, &q)| (p - q).norm() > tol * p.norm().max(1e-12))
            {
                return Err("field pressure mismatch".into());
            }
        }
        // The new CLI repeats shared times on each result. Count them once.
        let shared = |r: &[FrequencyResult; 2]| {
            r[0].timings.total_s == r[1].timings.total_s && r[0].timings.lu_s == r[1].timings.lu_s
        };
        if shared(&a.0) || !shared(&b.0) {
            return Err("expected separate baseline and shared candidate timings".into());
        }
        for (build, count, (rows, wall)) in [("before", 2, a), ("after", 1, b)] {
            let lu: f64 = rows[..count].iter().map(|r| r.timings.lu_s).sum();
            let total: f64 = rows[..count].iter().map(|r| r.timings.total_s).sum();
            csv.serialize((case, threads, trial, build, count, lu, total, wall))?;
        }
        csv.flush()?;
    }
    Ok(())
}

#[test]
fn benchmark_splits_the_original_drive_without_overlap() {
    for &case in CASES {
        let request: super::JsonInput = serde_json::from_slice(&input(case).unwrap()).unwrap();
        let rows = request.element_velocities_by_frequency.unwrap();
        let problem = workload(case).0;
        assert_eq!(request.frequencies.unwrap(), [1000., 1000.]);
        for (i, tag) in problem.mesh.tags.iter().enumerate() {
            assert_eq!(
                rows[0][i] + rows[1][i],
                problem.velocities.get(tag).copied().unwrap_or_default()
            );
            assert_eq!(rows[0][i] * rows[1][i], Complex64::default());
        }
    }
}
