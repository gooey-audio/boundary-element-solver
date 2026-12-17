//! Generate known radiators and export horn-bem results for REW comparisons.
mod geometry;

use clap::{Parser, Subcommand};
use geometry::{Point, Shape, EXIT, KNOWN};
use serde::Deserialize;
use std::{
    error::Error,
    fs,
    io::{self, BufRead, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/known");

#[derive(Parser)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write all four JSON fixtures, or one measured axisymmetric profile.
    Generate {
        #[arg(long,default_value=DIR)]
        out: PathBuf,
        #[arg(long, default_value = "1")]
        refine: NonZeroUsize,
        /// CSV from the throat to the rear axis, with radius_mm,z_mm columns.
        #[arg(long)]
        profile: Option<PathBuf>,
    },
    /// Convert horn-bem JSON lines on stdin to normalized polar CSV on stdout.
    Polars,
}

fn read_profile(input: impl io::Read) -> Result<Vec<Point>> {
    #[derive(Deserialize)]
    struct Station {
        radius_mm: f64,
        z_mm: f64,
    }
    let mut points = vec![];
    for row in csv::Reader::from_reader(input).deserialize() {
        let Station {
            radius_mm: r,
            z_mm: z,
        } = row?;
        if !r.is_finite() || !z.is_finite() || r < 0. || points.last() == Some(&(r, z)) {
            return Err("invalid or duplicated profile point".into());
        }
        points.push((r, z));
    }
    if points.first() != Some(&(EXIT, 0.))
        || points.last().unwrap().0 != 0.
        || points[..points.len() - 1].iter().any(|p| p.0 == 0.)
    {
        return Err("expected profile from (12.7,0) to rear axis".into());
    }
    Ok(points)
}

fn generate(out: &Path, refine: usize, profile: Option<PathBuf>) -> Result<()> {
    fs::create_dir_all(out)?;
    if refine != 1 && out.canonicalize()? == Path::new(DIR).canonicalize()? {
        return Err("choose a separate --out for refinement studies".into());
    }
    let write = |name: &str, shape: Shape| -> Result<()> {
        let mut bytes = serde_json::to_vec(&geometry::generate(shape, refine))?;
        bytes.push(b'\n');
        let input: boundary_element_solver::io::JsonInput = serde_json::from_slice(&bytes)?;
        boundary_element_solver::check_mesh(&input.mesh, input.options.symmetry)?;
        fs::write(out.join(format!("{name}.json")), bytes)?;
        println!("{name} {} unknowns", input.mesh.tags.len());
        Ok(())
    };
    if let Some(path) = profile {
        let points = read_profile(fs::File::open(path)?)?;
        write("measured", Shape::Measured(&points))?;
    } else {
        for (name, shape) in KNOWN {
            write(name, shape)?;
        }
    }
    Ok(())
}

fn polars(input: impl BufRead, output: impl Write) -> Result<()> {
    #[derive(Deserialize)]
    struct Field {
        frequency_hz: f64,
        pressure_at_points: Vec<[f64; 2]>,
    }
    let mut csv = csv::Writer::from_writer(output);
    csv.write_record([
        "hz",
        "plane",
        "degrees",
        "real_pa",
        "imag_pa",
        "db_relative_to_axis",
    ])?;
    for line in input.lines() {
        let Field {
            frequency_hz,
            pressure_at_points: points,
        } = serde_json::from_str(&line?)?;
        if points.len() != 74 {
            return Err("expected 37 horizontal and 37 vertical points".into());
        }
        let reference = points[0][0].hypot(points[0][1]);
        if reference == 0. || !reference.is_finite() {
            return Err("invalid on-axis pressure".into());
        }
        for (i, [re, im]) in points.into_iter().enumerate() {
            let plane = if i < 37 { "H" } else { "V" };
            let magnitude = re.hypot(im);
            if !magnitude.is_finite() {
                return Err("non-finite field pressure".into());
            }
            csv.serialize((
                frequency_hz,
                plane,
                5 * (i % 37),
                re,
                im,
                20. * (magnitude / reference).log10(),
            ))?;
        }
    }
    Ok(csv.flush()?)
}

fn main() -> Result<()> {
    match Args::parse().command {
        Command::Generate {
            out,
            refine,
            profile,
        } => generate(&out, refine.get(), profile),
        Command::Polars => polars(io::stdin().lock(), io::stdout().lock()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use boundary_element_solver::io::JsonInput;

    #[test]
    fn regeneration_preserves_known_inputs() {
        for (name, shape) in KNOWN {
            let source = fs::read(Path::new(DIR).join(format!("{name}.json"))).unwrap();
            let expected: JsonInput = serde_json::from_slice(&source).unwrap();
            let actual: JsonInput =
                serde_json::from_value(serde_json::to_value(geometry::generate(shape, 1)).unwrap())
                    .unwrap();
            let (a, af, ao) = actual.into_parts();
            let (b, bf, bo) = expected.into_parts();
            // Platform trig implementations may differ in their final bits.
            assert_eq!(a.mesh.vertices.len(), b.mesh.vertices.len());
            for (x, y) in a
                .mesh
                .vertices
                .iter()
                .flatten()
                .zip(b.mesh.vertices.iter().flatten())
            {
                assert!((x - y).abs() <= 2e-12, "{name}: {x} vs {y}");
            }
            assert_eq!(a.mesh.triangles, b.mesh.triangles);
            assert_eq!(a.mesh.tags, b.mesh.tags);
            assert_eq!(a.observation_points, b.observation_points);
            assert_eq!(a.velocities, b.velocities);
            assert_eq!((af, ao), (bf, bo));
        }
    }

    #[test]
    fn custom_profile_includes_exit_and_rear_axis() {
        let points = read_profile(&b"radius_mm,z_mm\n12.7,0\n20,0\n20,-25\n0,-25\n"[..]).unwrap();
        let data = geometry::generate(Shape::Measured(&points), 2);
        let input: JsonInput = serde_json::from_value(serde_json::to_value(data).unwrap()).unwrap();
        boundary_element_solver::check_mesh(&input.mesh, input.options.symmetry).unwrap();
        assert!(read_profile(&b"radius_mm,z_mm\n12.7,0\n20,10\n"[..]).is_err());
    }

    #[test]
    fn polar_export_uses_on_axis_pressure() {
        let mut points = vec![[3., 4.]; 74];
        points[43] = [0., 0.5];
        let bytes = serde_json::to_vec(
            &serde_json::json!({"frequency_hz":4000,"pressure_at_points":points}),
        )
        .unwrap();
        let mut output = vec![];
        polars(&bytes[..], &mut output).unwrap();
        let rows: Vec<(f64, String, u32, f64, f64, f64)> = csv::Reader::from_reader(&output[..])
            .deserialize()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(rows[0], (4000., "H".into(), 0, 3., 4., 0.));
        assert_eq!(rows[43], (4000., "V".into(), 30, 0., 0.5, -20.));
        assert_eq!(rows[73].2, 180);
    }
}
