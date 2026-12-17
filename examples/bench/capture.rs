//! JSON captures retain the version 1 CSV fields, including blank sweep phases.
use super::{profile, Result, CASES};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap, env, fs, io::Write, path::Path, process::Command, time::SystemTime,
};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Row {
    pub case: String,
    pub threads: String,
    pub n: String,
    pub driven: String,
    pub points: String,
    pub precision: String,
    pub trial: String,
    pub hz: String,
    pub setup_s: String,
    pub assembly_s: String,
    pub rhs_s: String,
    pub lu_s: String,
    pub solve_s: String,
    pub field_s: String,
    pub total_s: String,
    pub input_hash: String,
}

#[derive(Clone, Serialize, Deserialize)]
struct Capture {
    version: u32,
    #[serde(default = "default_trials")]
    trials: usize,
    environment: Value,
    cases: Vec<String>,
    rows: Vec<Row>,
    #[serde(flatten)]
    provenance: BTreeMap<String, Value>,
}

// The earliest captures always used three measured trials.
fn default_trials() -> usize {
    3
}

fn command(name: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(name)
        .args(args)
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .output()?;
    if !out.status.success() {
        return Err(format!("{name} failed: {}", String::from_utf8_lossy(&out.stderr)).into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().to_owned())
}

pub fn record(path: &Path, filter: Option<&str>, threads: usize, trials: usize) -> Result<()> {
    if cfg!(debug_assertions) {
        return Err("record requires a release build".into());
    }
    if path.try_exists()? {
        return Err(format!("refusing to overwrite {}", path.display()).into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()?;
    let cpu = fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))?
                .split_once(':')
                .map(|(_, s)| s.trim().to_owned())
        })
        .unwrap_or_else(|| env::consts::ARCH.to_owned());
    let flags: BTreeMap<_, _> = env::vars()
        .filter(|(k, _)| {
            k.starts_with("CARGO_PROFILE_RELEASE")
                || k.ends_with("RUSTFLAGS")
                || k == "CARGO_BUILD_TARGET"
        })
        .collect();
    let host = command("hostname", &[]).or_else(|_| env::var("COMPUTERNAME"))?;
    let system = command("uname", &["-srm"]).unwrap_or_else(|_| env::consts::OS.into());
    let environment = json!({
        "host": host, "system": system, "cpu": cpu,
        "rustc": command("rustc", &["-Vv"])?, "flags": flags, "threads": threads,
    });
    let hash = Sha256::digest(fs::read(env::current_exe()?)?);
    let provenance = BTreeMap::from([
        (
            "revision".into(),
            json!(command("git", &["rev-parse", "HEAD"])?),
        ),
        (
            "dirty".into(),
            json!(!command("git", &["status", "--porcelain"])?.is_empty()),
        ),
        (
            "binary_sha256".into(),
            json!(hash
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()),
        ),
        (
            "utc".into(),
            json!(humantime::format_rfc3339(SystemTime::now()).to_string()),
        ),
    ]);
    let cases = filter.map_or_else(
        || CASES.iter().map(|s| s.to_string()).collect(),
        |c| vec![c.to_string()],
    );
    let mut run = Capture {
        version: 1,
        trials,
        environment,
        provenance,
        cases,
        rows: vec![],
    };
    profile(filter, trials, |row| {
        run.rows.push(row);
        Ok(())
    })?;
    let summaries = summarize(&run)?;
    let bytes = serde_json::to_vec_pretty(&run)?;
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir)?;
    }
    fs::File::create_new(path)?.write_all(&bytes)?;
    println!("{}", path.display());
    for summary in summaries {
        println!(
            "{:16} {:9.2} ms",
            summary.case,
            summary.phases[0].median * 1000.
        );
    }
    Ok(())
}

const PHASES: [&str; 7] = ["total", "setup", "assembly", "rhs", "lu", "solve", "field"];

struct Stats {
    min: f64,
    median: f64,
    max: f64,
}
impl Stats {
    fn new(mut values: Vec<f64>) -> Self {
        values.sort_by(f64::total_cmp);
        let n = values.len();
        Self {
            min: values[0],
            median: values[(n - 1) / 2].midpoint(values[n / 2]),
            max: values[n - 1],
        }
    }
    fn span(&self) -> String {
        format!(
            "{:.3} [{:.3}, {:.3}]",
            self.median * 1000.,
            self.min * 1000.,
            self.max * 1000.
        )
    }
}

struct Summary<'a> {
    case: &'a str,
    signature: [&'a str; 5],
    frequencies: Vec<&'a str>,
    phases: Vec<Stats>,
}

impl Row {
    fn signature(&self) -> [&str; 5] {
        [
            &self.n,
            &self.driven,
            &self.points,
            &self.precision,
            &self.input_hash,
        ]
    }
    fn timings(&self) -> [&str; 7] {
        [
            &self.total_s,
            &self.setup_s,
            &self.assembly_s,
            &self.rhs_s,
            &self.lu_s,
            &self.solve_s,
            &self.field_s,
        ]
    }
}

fn summarize(run: &Capture) -> Result<Vec<Summary<'_>>> {
    let threads = run.environment["threads"]
        .as_u64()
        .ok_or("missing thread count")?;
    if run.version != 1
        || threads == 0
        || run.cases.is_empty()
        || run.trials == 0
        || run.trials >= run.rows.len()
    {
        return Err("unsupported or incomplete benchmark capture".into());
    }
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for row in &run.rows {
        if row.threads.parse::<u64>()? != threads {
            return Err("thread count changed".into());
        }
        groups
            .entry((row.case.as_str(), row.trial.parse::<usize>()?))
            .or_default()
            .push(row);
    }
    let mut summaries = vec![];
    for case in &run.cases {
        let sweep = case == "sweep";
        let mut phases = vec![Vec::new(); if sweep { 2 } else { PHASES.len() }];
        let mut expected = None;
        for trial in 0..=run.trials {
            let rows = groups
                .remove(&(case.as_str(), trial))
                .ok_or_else(|| format!("missing {case} trial {trial}"))?;
            let first = rows[0];
            let frequencies: Vec<_> = rows.iter().map(|r| r.hz.as_str()).collect();
            if sweep && frequencies != [""] {
                return Err("expected one sweep wall time".into());
            }
            let input = (first.signature(), frequencies);
            if expected.get_or_insert_with(|| input.clone()) != &input {
                return Err(format!("{case} input changed between trials").into());
            }
            let mut totals = [0.; 7];
            for row in rows {
                if row.signature() != first.signature() || row.setup_s != first.setup_s {
                    return Err(format!("{case} input or setup changed within trial").into());
                }
                if !sweep {
                    let hz = row.hz.parse::<f64>()?;
                    if !hz.is_finite() || hz <= 0. {
                        return Err("invalid frequency".into());
                    }
                }
                for (idx, field) in row.timings().iter().take(phases.len()).enumerate() {
                    let value = field.parse::<f64>()?;
                    if !value.is_finite() || value < 0. {
                        return Err("invalid timing".into());
                    }
                    // Setup repeats on every frequency row of this trial.
                    if idx == 1 {
                        totals[idx] = value;
                    } else {
                        totals[idx] += value;
                    }
                }
            }
            if trial > 0 {
                for (values, total) in phases.iter_mut().zip(totals) {
                    values.push(total);
                }
            }
        }
        let (signature, frequencies) = expected.unwrap();
        summaries.push(Summary {
            case,
            signature,
            frequencies,
            phases: phases.into_iter().map(Stats::new).collect(),
        });
    }
    if !groups.is_empty() {
        return Err("unexpected case or trial".into());
    }
    Ok(summaries)
}

fn report(a: &Capture, b: &Capture) -> Result<String> {
    use std::fmt::Write;
    if a.environment != b.environment || a.trials != b.trials || a.cases != b.cases {
        return Err("environment, trial counts or case lists differ".into());
    }
    let mut out = String::from("| Case | Phase | Before ms [min, max] | After ms [min, max] | Time change |\n|---|---|---:|---:|---:|\n");
    for (left, right) in summarize(a)?.into_iter().zip(summarize(b)?) {
        if left.signature != right.signature || left.frequencies != right.frequencies {
            return Err(format!("{} inputs differ", left.case).into());
        }
        for ((x, y), phase) in left.phases.iter().zip(&right.phases).zip(PHASES) {
            let change = if x.median == 0. {
                "n/a".into()
            } else {
                format!("{:+.1}%", 100. * (y.median / x.median - 1.))
            };
            writeln!(
                out,
                "| {} | {phase} | {} | {} | {change} |",
                left.case,
                x.span(),
                y.span()
            )?;
        }
    }
    Ok(out)
}

pub fn compare(before: &Path, after: &Path) -> Result<()> {
    let read =
        |path: &Path| -> Result<Capture> { Ok(serde_json::from_reader(fs::File::open(path)?)?) };
    print!("{}", report(&read(before)?, &read(after)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Capture {
        let mut rows = vec![];
        for trial in 0..=3 {
            for hz in ["500", "1000", ""] {
                rows.push(Row {
                    case: if hz.is_empty() { "sweep" } else { "wave" }.into(),
                    threads: "2".into(),
                    n: "528".into(),
                    driven: "20".into(),
                    points: "146".into(),
                    precision: "F32".into(),
                    trial: trial.to_string(),
                    hz: hz.into(),
                    setup_s: trial.to_string(),
                    total_s: if trial == 0 { "50" } else { "1" }.into(),
                    assembly_s: "0.5".into(),
                    rhs_s: "0.1".into(),
                    lu_s: "0.1".into(),
                    solve_s: "0.1".into(),
                    field_s: "0.2".into(),
                    input_hash: "abc".into(),
                });
            }
        }
        Capture {
            version: 1,
            trials: 3,
            environment: json!({"threads":2}),
            provenance: BTreeMap::new(),
            cases: vec!["wave".into(), "sweep".into()],
            rows,
        }
    }

    #[test]
    fn aggregate_serial_frequencies_and_exclude_warmup() {
        let run = sample();
        let results = summarize(&run).unwrap();
        assert_eq!(results[0].phases[0].max, 2.);
        assert_eq!(results[0].phases[1].median, 2.);
        assert_eq!(results[1].phases.len(), 2);
        assert_eq!(results[1].phases[0].median, 1.);
    }

    #[test]
    fn median_time_change_ignores_an_outlier() {
        let mut after = sample();
        for r in &mut after.rows {
            r.total_s = if r.trial == "2" { "40" } else { "0.75" }.into();
        }
        assert!(report(&sample(), &after).unwrap().contains("-25.0%"));
        assert_eq!(Stats::new(vec![3., 1., 4., 2.]).median, 2.5);
    }

    #[test]
    fn reject_mismatches_and_incomplete_trials() {
        let before = sample();
        let invalid = |edit: fn(&mut Capture)| {
            let mut after = before.clone();
            edit(&mut after);
            assert!(report(&before, &after).is_err());
        };
        invalid(|r| r.rows[0].threads = "1".into());
        invalid(|r| r.rows[0].total_s = "NaN".into());
        invalid(|r| r.rows[0].hz = "2000".into());
        invalid(|r| r.rows[0].trial = "4".into());
        invalid(|r| r.rows[0].input_hash = "def".into());
        invalid(|r| {
            for row in &mut r.rows {
                row.input_hash = "other".into();
            }
        });
        invalid(|r| {
            r.rows.pop();
        });
        invalid(|r| r.trials = 2);
        invalid(|r| r.environment["host"] = json!("other"));
    }
}
