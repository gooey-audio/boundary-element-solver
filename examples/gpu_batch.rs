//! Stream independent candidates through one worker. See GPU.md.
use boundary_element_solver::{
    io::JsonInput, solve_frequency_multi, solve_sweep, BemError, Complex64, CudaSolver,
    FrequencyResult, Precision, PreparedProblem, Problem, SolveOptions,
};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    mode: Mode,
}

#[derive(Subcommand)]
enum Mode {
    /// Convert existing horn-bem input files to JSONL. The path becomes the ID.
    Pack {
        #[arg(required = true)]
        files: Vec<String>,
    },
    /// Run the production CPU solver on stdin.
    Cpu,
    /// Use a single persistent CUDA context on visible device 0.
    Cuda,
    /// Check CUDA against CPU and record paired whole-candidate wall times.
    Verify {
        #[arg(long,default_value_t=3,value_parser=clap::value_parser!(u32).range(1..))]
        trials: u32,
    },
    /// Upload this Linux binary and one batch to a paid Modal GPU sandbox.
    Modal {
        file: PathBuf,
        #[arg(long, default_value = "A100")]
        gpu: String,
        #[arg(long,default_value_t=4,value_parser=clap::value_parser!(u32).range(1..))]
        threads: u32,
        /// Run paired accuracy checks and this many measured trials per candidate.
        #[arg(long,value_parser=clap::value_parser!(u32).range(1..))]
        verify: Option<u32>,
    },
}

#[derive(Deserialize)]
struct Job {
    id: String,
    input: JsonInput,
}

struct Candidate {
    problem: Problem,
    options: SolveOptions,
    frequencies: Vec<f64>,
    drives: Option<Vec<Vec<Complex64>>>,
}

impl Candidate {
    fn parse(mut input: JsonInput) -> Result<Self, String> {
        let drives = input.element_velocities_by_frequency.take();
        let (problem, frequencies, options) = input.into_parts();
        let frequencies = frequencies
            .filter(|fs| !fs.is_empty())
            .ok_or("missing or empty frequencies")?;
        if let Some(rows) = &drives {
            if problem.element_velocities.is_some() || rows.len() != frequencies.len() {
                return Err("expected one drive per frequency and no element_velocities".into());
            }
        }
        Ok(Self {
            problem,
            options,
            frequencies,
            drives,
        })
    }

    fn run(&self, gpu: Option<&mut CudaSolver>) -> Result<Run, BemError> {
        // Fresh preparation on both sides, including lazy static corrections.
        let start = Instant::now();
        let prep = PreparedProblem::new(self.problem.clone(), self.options)?;
        let mut device = gpu.map(|g| g.prepare(&prep)).transpose()?;
        let setup_s = start.elapsed().as_secs_f64();
        let results = if let Some(rows) = &self.drives {
            let mut out = Vec::with_capacity(rows.len());
            for group in self.frequencies.chunk_by(|a, b| a == b) {
                let offset = out.len();
                for chunk in rows[offset..offset + group.len()].chunks(16) {
                    let results = match device.as_mut() {
                        Some(d) => d.solve_multi(
                            group[0],
                            &chunk.iter().map(Vec::as_slice).collect::<Vec<_>>(),
                        )?,
                        None => solve_frequency_multi(&prep, group[0], chunk)?,
                    };
                    out.extend(results);
                }
            }
            out
        } else if let Some(d) = device.as_mut() {
            self.frequencies
                .iter()
                .map(|&hz| d.solve(hz))
                .collect::<Result<_, _>>()?
        } else {
            solve_sweep(&prep, &self.frequencies, |_| {})?
        };
        drop(device);
        drop(prep);
        let elapsed_s = start.elapsed().as_secs_f64();
        if results
            .iter()
            .any(|r| !r.radiated_power.is_finite() || values(r).any(|z| !z.is_finite()))
        {
            return Err(BemError::InvalidInput("non-finite acoustic output".into()));
        }
        Ok(Run {
            setup_s,
            elapsed_s,
            results,
        })
    }
}

#[derive(Serialize)]
struct Run {
    setup_s: f64,
    elapsed_s: f64,
    results: Vec<FrequencyResult>,
}

fn values(r: &FrequencyResult) -> impl Iterator<Item = &Complex64> {
    r.pressure_at_points
        .iter()
        .chain(r.force_by_tag.values())
        .chain(r.impedance_by_tag.values())
        .chain(r.surface_pressure.iter().flatten())
}

fn difference(a: &[FrequencyResult], b: &[FrequencyResult]) -> Result<f64, String> {
    if a.len() != b.len() {
        return Err("different result counts".into());
    }
    let mut max: f64 = 0.;
    for (x, y) in a.iter().zip(b) {
        if x.frequency_hz != y.frequency_hz
            || x.num_unknowns != y.num_unknowns
            || x.pressure_at_points.len() != y.pressure_at_points.len()
            || x.surface_pressure.as_ref().map(Vec::len)
                != y.surface_pressure.as_ref().map(Vec::len)
            || x.impedance_by_tag.keys().ne(y.impedance_by_tag.keys())
            || x.force_by_tag.keys().ne(y.force_by_tag.keys())
        {
            return Err("different result shapes or frequencies".into());
        }
        let power = (x.radiated_power - y.radiated_power).abs() / (1. + x.radiated_power.abs());
        max = max.max(power);
        for (v, w) in values(x).zip(values(y)) {
            let error = (v - w).norm() / (1. + v.norm());
            if !error.is_finite() {
                return Err("non-finite difference".into());
            }
            max = max.max(error);
        }
    }
    Ok(max)
}

#[derive(Serialize)]
struct Verification {
    device: String,
    threads: usize,
    precision: Precision,
    cpu_s: Vec<f64>,
    cuda_s: Vec<f64>,
    speedup: f64,
    max_scaled_error: f64,
    tolerance: f64,
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) * 0.5
}

fn verify(c: &Candidate, gpu: &mut CudaSolver, trials: u32) -> Result<Verification, String> {
    let tolerance = match c.options.precision {
        Precision::F64 => 1e-8,
        Precision::F32 => 1e-3,
    };
    let mut report = Verification {
        device: gpu.device_name().map_err(|e| e.to_string())?,
        threads: rayon::current_num_threads(),
        precision: c.options.precision,
        cpu_s: vec![],
        cuda_s: vec![],
        speedup: 0.,
        max_scaled_error: 0.,
        tolerance,
    };
    let run = |gpu: Option<&mut CudaSolver>| c.run(gpu).map_err(|e| e.to_string());
    for i in 0..=trials {
        let (cpu, cuda) = if i % 2 == 0 {
            (run(None)?, run(Some(gpu))?)
        } else {
            let cuda = run(Some(gpu))?;
            (run(None)?, cuda)
        };
        let error = difference(&cpu.results, &cuda.results)?;
        if error > tolerance {
            return Err(format!(
                "trial {i}: scaled error {error:e} exceeds {tolerance:e}"
            ));
        }
        report.max_scaled_error = report.max_scaled_error.max(error);
        if i > 0 {
            report.cpu_s.push(cpu.elapsed_s);
            report.cuda_s.push(cuda.elapsed_s);
        }
    }
    report.speedup = median(&report.cpu_s) / median(&report.cuda_s);
    Ok(report)
}

fn worker(
    mode: Mode,
    reader: impl BufRead,
    mut out: impl Write,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut gpu = if matches!(mode, Mode::Cpu) {
        None
    } else {
        Some(CudaSolver::new(0)?)
    };
    let mut failed = 0;
    let mut count = 0;
    for (i, line) in reader.lines().enumerate() {
        let line = line?;
        let mut id = None;
        let result = (|| -> Result<serde_json::Value, String> {
            let job: Job = serde_json::from_str(&line).map_err(|e| e.to_string())?;
            id = Some(job.id);
            let c = Candidate::parse(job.input)?;
            match mode {
                Mode::Verify { trials } => Ok(serde_json::json!(verify(
                    &c,
                    gpu.as_mut().unwrap(),
                    trials
                )?)),
                _ => Ok(serde_json::json!(c
                    .run(gpu.as_mut())
                    .map_err(|e| e.to_string())?)),
            }
        })();
        let mut row = match result {
            Ok(row) => row,
            Err(error) => {
                failed += 1;
                if id.is_none() {
                    id = serde_json::from_str::<serde_json::Value>(&line)
                        .ok()
                        .and_then(|v| v["id"].as_str().map(str::to_owned));
                }
                serde_json::json!({"error":error})
            }
        };
        row["id"] = id.into();
        row["line"] = (i + 1).into();
        row["backend"] = match mode {
            Mode::Cpu => "cpu",
            Mode::Verify { .. } => "verify",
            _ => "cuda",
        }
        .into();
        serde_json::to_writer(&mut out, &row)?;
        writeln!(out)?;
        out.flush()?;
        count += 1;
    }
    if count == 0 {
        return Err("empty batch".into());
    }
    if failed > 0 {
        return Err(format!("{failed} of {count} candidates failed").into());
    }
    Ok(())
}

// Use the CLI mount names only after validation. Modal executes --cmd via bash.
fn mount_name(path: &Path) -> Result<&str, String> {
    path.file_name()
        .and_then(|s| s.to_str())
        .filter(|s| {
            s.bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        })
        .ok_or_else(|| format!("use a simple filename for {}", path.display()))
}

fn modal(
    file: PathBuf,
    gpu: String,
    threads: u32,
    verify: Option<u32>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Err("build and launch on x86-64 Linux for the Modal image".into());
    }
    let bin = std::env::current_exe()?.canonicalize()?;
    let file = file.canonicalize()?;
    let (exe, name) = (mount_name(&bin)?, mount_name(&file)?);
    if exe == name || !file.is_file() {
        return Err("expected a separate JSONL file".into());
    }
    let lines = io::BufReader::new(std::fs::File::open(&file)?)
        .lines()
        .try_fold(0usize, |n, line| line.map(|_| n + 1))?;
    if lines == 0 {
        return Err("empty batch".into());
    }
    let mode = verify.map_or("cuda".to_string(), |n| format!("verify --trials {n}"));
    let command = format!("RAYON_NUM_THREADS={threads} /mnt/{exe} {mode} < /mnt/{name}");
    let mut child = Command::new("modal")
        .args([
            "shell",
            "--no-pty",
            "--gpu",
            &gpu,
            "--cpu",
            &threads.to_string(),
            "--image",
            "nvidia/cuda:12.8.1-devel-ubuntu24.04",
            "--add-local",
        ])
        .arg(bin)
        .arg("--add-local")
        .arg(file)
        .args(["--cmd", &command])
        .stdout(Stdio::piped())
        .spawn()?;
    // Modal can merge logs and stderr into stdout, and the CLI exit status
    // alone doesn't guarantee the remote command completed.
    let result = relay(
        io::BufReader::new(child.stdout.take().unwrap()),
        io::stdout().lock(),
        lines,
    );
    let status = child.wait()?;
    if !status.success() {
        return Err(format!("modal exited with {status}").into());
    }
    result
}

fn relay(
    reader: impl BufRead,
    mut out: impl Write,
    expected: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut count = 0usize;
    let mut failed = false;
    for line in reader.lines() {
        let line = line?;
        let row = serde_json::from_str::<serde_json::Value>(&line).ok();
        if let Some(row) =
            row.filter(|row| row.get("backend").is_some() && row.get("line").is_some())
        {
            count += 1;
            failed |= row["line"] != count || row.get("error").is_some();
            writeln!(out, "{line}")?;
            out.flush()?;
        } else {
            eprintln!("{line}");
        }
    }
    if failed || count != expected {
        return Err(format!("failed or incomplete batch ({count}/{expected} records), inspect output before retrying").into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Args::parse().mode {
        Mode::Modal {
            file,
            gpu,
            threads,
            verify,
        } => modal(file, gpu, threads, verify),
        Mode::Pack { files } => {
            for id in files {
                let input: serde_json::Value = serde_json::from_reader(std::fs::File::open(&id)?)?;
                println!("{}", serde_json::json!({"id":id,"input":input}));
            }
            Ok(())
        }
        mode => worker(mode, io::stdin().lock(), io::stdout().lock()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn input() -> Value {
        json!({
            "mesh": boundary_element_solver::testing::octasphere(0.1,1,1),
            "velocities":{"1":[1.0,0.0]},
            "frequencies":[500.,500.,1000.],
            "observation_points":[[0.,0.,1.]],
            "options":{"compute_surface_pressure":true}
        })
    }

    #[test]
    fn worker_isolates_errors_and_preserves_drive_order() {
        let mut input = input();
        input["element_velocities_by_frequency"] =
            json!([vec![[1., 0.]; 8], vec![[0., 1.]; 8], vec![[0., 0.]; 8]]);
        let job = json!({"id":"second","input":input});
        let mut output = Vec::new();
        assert!(worker(
            Mode::Cpu,
            format!("invalid\n{job}\n").as_bytes(),
            &mut output
        )
        .is_err());
        let rows: Vec<Value> = output
            .as_slice()
            .lines()
            .map(|s| serde_json::from_str(&s.unwrap()).unwrap())
            .collect();
        assert_eq!(rows.len(), 2);
        assert!(rows[0].get("error").is_some());
        assert_eq!(rows[1]["line"], 2);
        assert_eq!(rows[1]["id"], "second");
        let r: Vec<FrequencyResult> = serde_json::from_value(rows[1]["results"].clone()).unwrap();
        assert_eq!(r.len(), 3);
        assert_eq!(r[0].timings.lu_s, r[1].timings.lu_s);
        assert!(
            (r[0].pressure_at_points[0] * Complex64::i() - r[1].pressure_at_points[0]).norm()
                < 1e-10
        );
        assert_eq!(r[2].radiated_power, 0.);
        assert_eq!(difference(&r, &r).unwrap(), 0.);
        let mut other = r.clone();
        other[1].surface_pressure.as_mut().unwrap()[2].im += 1.;
        assert!(difference(&r, &other).unwrap() > 1e-8);
        assert!(difference(&r, &other[..2]).is_err());
    }

    #[test]
    fn modal_transport_filters_logs_and_rejects_truncation() {
        assert_eq!(median(&[2., 5., 1.]), 2.);
        assert_eq!(median(&[2., 5., 1., 4.]), 3.);
        let row = b"{\"line\":1,\"backend\":\"cuda\",\"results\":[]}\n";
        let mut result = Vec::new();
        relay(
            [b"building image\n".as_slice(), row].concat().as_slice(),
            &mut result,
            1,
        )
        .unwrap();
        assert_eq!(result, row);
        assert!(relay(&row[..], io::sink(), 2).is_err());
        assert!(relay(
            b"{\"line\":1,\"backend\":\"cuda\",\"error\":\"OOM\"}\n".as_slice(),
            io::sink(),
            1
        )
        .is_err());
        assert!(mount_name(Path::new("jobs;echo")).is_err());
    }
}
