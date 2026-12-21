//! Timing benchmark: `cargo run --release --example bench [-- f32]`.
//!
//! Prints per-frequency timings (assembly, RHS, LU, solve, field) for
//! N ≈ 1k–8k unknowns on two bodies:
//! * `sphere`: pulsating icosphere (every element driven — worst case RHS),
//! * `horn-like`: recessed cylinder with only the cavity disc driven.
//!
//! `cargo run --release --example bench -- profile [case]` logs individual
//! trials as CSV. See PERFORMANCE.md for cases and sampling instructions.

#[path = "bench/capture.rs"]
mod capture;
#[path = "bench/lu.rs"]
mod lu;
use std::{num::NonZeroUsize, path::PathBuf};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

use boundary_element_solver::io::JsonInput;
use boundary_element_solver::testing::*;
use boundary_element_solver::*;
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

fn synthetic(mesh: BemMesh, tag: u32) -> Problem {
    let pts: Vec<[f64; 3]> = (0..100)
        .map(|i| {
            let t = i as f64 / 99.0 * std::f64::consts::PI;
            [2.0 * t.sin(), 0.0, 2.0 * t.cos()]
        })
        .collect();
    Problem {
        mesh,
        velocities: HashMap::from([(tag, Complex64::new(1.0, 0.0))]),
        observation_points: pts,
        ..Default::default()
    }
}

fn run(name: &str, mesh: BemMesh, tag: u32, precision: Precision, freq: f64) {
    let prep = PreparedProblem::new(
        synthetic(mesh, tag),
        SolveOptions {
            precision,
            ..Default::default()
        },
    )
    .unwrap();
    // Warm-up (thread pool, page faults), then report the best of 3 runs
    // (the machine is shared; best-of filters out interference).
    let _ = solve_frequency(&prep, freq).unwrap();
    let mut best: Option<Timings> = None;
    for _ in 0..3 {
        let r = solve_frequency(&prep, freq).unwrap();
        if best.is_none_or(|b| r.timings.total_s < b.total_s) {
            best = Some(r.timings);
        }
    }
    let t = best.unwrap();
    println!(
        "| {name:10} | {:5} | {:?} | {:6.3} | {:8.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3} | {:6.3} |",
        prep.num_unknowns(),
        precision,
        prep.setup_seconds(),
        t.assembly_s,
        t.rhs_s,
        t.lu_s,
        t.solve_s,
        t.field_s,
        t.total_s
    );
}

const CASES: &[&str] = &[
    "wave",
    "sweep",
    "sphere980",
    "sphere2000",
    "disc1904",
    "disc4000",
    "disc4000f32",
    "bare",
    "baffle12",
    "tritonia-s",
    "a520g2-proxy",
];

fn workload(case: &str) -> (Problem, Vec<f64>, SolveOptions) {
    let mut options = SolveOptions::default();
    let problem = match case {
        "sphere980" => synthetic(icosphere(0.1, 7, 1), 1),
        "sphere2000" => synthetic(icosphere(0.1, 10, 1), 1),
        "disc1904" => synthetic(recessed_cylinder(0.1, 0.2, 0.05, 0.03, 28, 0.0125), 2),
        "disc4000" | "disc4000f32" => {
            if case == "disc4000f32" {
                options.precision = Precision::F32;
            }
            synthetic(recessed_cylinder(0.1, 0.2, 0.05, 0.03, 40, 0.0088), 2)
        }
        _ => {
            let file = match case {
                "wave" | "sweep" => "round_os90_quick".to_owned(),
                _ => format!("known/{case}"),
            };
            let path = format!("{}/tests/data/{file}.json", env!("CARGO_MANIFEST_DIR"));
            let input: JsonInput =
                serde_json::from_reader(std::fs::File::open(path).unwrap()).unwrap();
            assert!(input.element_velocities_by_frequency.is_none());
            let (problem, frequencies, options) = input.into_parts();
            return (problem, frequencies.unwrap(), options);
        }
    };
    (problem, vec![1000.0], options)
}

fn profile(
    filter: Option<&str>,
    trials: usize,
    mut emit: impl FnMut(capture::Row) -> Result<()>,
) -> Result<()> {
    let threads = rayon::current_num_threads();
    for &case in CASES {
        if filter.is_some_and(|name| name != case) {
            continue;
        }
        let (problem, frequencies, options) = workload(case);
        let mut hash = DefaultHasher::new();
        serde_json::to_vec(&(&problem, &frequencies, options))?.hash(&mut hash);
        let input_hash = hash.finish();
        // Prepare once per trial so setup has its own warm-up and distribution.
        for trial in 0..=trials {
            let prep = PreparedProblem::new(problem.clone(), options)?;
            let driven = prep
                .element_velocities()
                .iter()
                .filter(|v| v.norm() > 0.)
                .count();
            let base = capture::Row {
                case: case.into(),
                threads: threads.to_string(),
                n: prep.num_unknowns().to_string(),
                driven: driven.to_string(),
                points: prep.observation_points().len().to_string(),
                precision: format!("{:?}", options.precision),
                trial: trial.to_string(),
                setup_s: prep.setup_seconds().to_string(),
                input_hash: format!("{input_hash:016x}"),
                ..Default::default()
            };
            if case == "sweep" {
                // Concurrent frequencies overlap. Only report elapsed wall time.
                let start = std::time::Instant::now();
                let results = solve_sweep(&prep, &frequencies, |_| {})?;
                let elapsed = start.elapsed().as_secs_f64();
                std::hint::black_box(results);
                emit(capture::Row {
                    total_s: elapsed.to_string(),
                    ..base
                })?;
            } else {
                for &hz in &frequencies {
                    let t = solve_frequency(&prep, hz)?.timings;
                    emit(capture::Row {
                        hz: hz.to_string(),
                        assembly_s: t.assembly_s.to_string(),
                        rhs_s: t.rhs_s.to_string(),
                        lu_s: t.lu_s.to_string(),
                        solve_s: t.solve_s.to_string(),
                        field_s: t.field_s.to_string(),
                        total_s: t.total_s.to_string(),
                        ..base.clone()
                    })?;
                }
            }
        }
    }
    Ok(())
}

#[derive(clap::Parser)]
struct Args {
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(clap::Subcommand)]
enum Command {
    /// Run the original synthetic suite in single precision.
    F32,
    /// Run the original synthetic suite in both precisions.
    Both,
    /// Stream raw timing rows as CSV.
    Profile {
        #[arg(value_parser=clap::builder::PossibleValuesParser::new(CASES))]
        case: Option<String>,
    },
    /// Create a new JSON capture, including one excluded warm-up per case.
    Record {
        path: PathBuf,
        #[arg(long,value_parser=clap::builder::PossibleValuesParser::new(CASES))]
        case: Option<String>,
        #[arg(long, default_value = "2")]
        threads: NonZeroUsize,
        #[arg(long, default_value = "3")]
        trials: NonZeroUsize,
    },
    /// Time validation, geometry and static corrections without solving.
    Setup {
        #[arg(long,value_parser=clap::builder::PossibleValuesParser::new(CASES))]
        case: Option<String>,
        #[arg(long, default_value = "2")]
        threads: NonZeroUsize,
        #[arg(long, default_value = "3")]
        trials: NonZeroUsize,
    },
    /// Compare separate and shared LU using two horn-bem builds.
    Lu {
        before: PathBuf,
        after: PathBuf,
        #[arg(long,value_parser=clap::builder::PossibleValuesParser::new(lu::CASES))]
        case: String,
        #[arg(long, default_value = "2")]
        threads: NonZeroUsize,
        #[arg(long, default_value = "3")]
        trials: NonZeroUsize,
    },
    /// Compare matching JSON captures as a Markdown table.
    Compare { before: PathBuf, after: PathBuf },
}

fn main() -> Result<()> {
    use clap::Parser;
    let precisions = match Args::parse().command {
        None => vec![Precision::F64],
        Some(Command::F32) => vec![Precision::F32],
        Some(Command::Both) => vec![Precision::F64, Precision::F32],
        Some(Command::Profile { case }) => {
            let trials = std::env::var("BEM_BENCH_TRIALS")
                .unwrap_or_else(|_| "3".into())
                .parse::<NonZeroUsize>()?;
            let mut writer = csv::Writer::from_writer(std::io::stdout().lock());
            profile(case.as_deref(), trials.get(), |row| {
                Ok(writer.serialize(row)?)
            })?;
            return Ok(writer.flush()?);
        }
        Some(Command::Record {
            path,
            case,
            threads,
            trials,
        }) => {
            return capture::record(&path, case.as_deref(), threads.get(), trials.get());
        }
        Some(Command::Setup {
            case,
            threads,
            trials,
        }) => {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads.get())
                .build_global()?;
            let mut csv = csv::Writer::from_writer(std::io::stdout().lock());
            csv.write_record([
                "case",
                "threads",
                "trial",
                "validation_s",
                "geometry_s",
                "corrections_s",
                "setup_s",
            ])?;
            for &name in CASES {
                if case.as_deref().is_some_and(|s| s != name) {
                    continue;
                }
                let (problem, _, options) = workload(name);
                for trial in 0..=trials.get() {
                    let prep = PreparedProblem::new(problem.clone(), options)?;
                    let t = prep.setup_timings();
                    csv.serialize((
                        name,
                        threads,
                        trial,
                        t.validation_s,
                        t.geometry_s,
                        t.corrections_s,
                        t.total_s,
                    ))?;
                }
            }
            return Ok(csv.flush()?);
        }
        Some(Command::Lu {
            before,
            after,
            case,
            threads,
            trials,
        }) => {
            return lu::compare(&before, &after, &case, threads.get(), trials.get());
        }
        Some(Command::Compare { before, after }) => return capture::compare(&before, &after),
    };
    println!("threads: {}", rayon::current_num_threads());
    println!(
        "| body       |     N | prec | setup  | assembly |   rhs  |   LU   | solve  | field  | total  |"
    );
    println!(
        "|------------|-------|------|--------|----------|--------|--------|--------|--------|--------|"
    );
    for &prec in &precisions {
        for &n in &[7usize, 10, 14] {
            run("sphere", icosphere(0.1, n, 1), 1, prec, 1000.0);
        }
        for &(nt, h) in &[(28usize, 0.0125), (40, 0.0088), (56, 0.0063)] {
            run(
                "horn-like",
                recessed_cylinder(0.1, 0.2, 0.05, 0.03, nt, h),
                2,
                prec,
                1000.0,
            );
        }
    }
    Ok(())
}
