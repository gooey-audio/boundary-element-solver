//! Quarter meshes, in mm until final serialization.
//! Tritonia-S parameters adapted from Marcel Batík's January 2025 design,
//! https://at-horns.eu/ext/Tritonia-S.txt (CC BY-NC-SA 4.0).
//! See tests/data/known/README.md for provenance and assumptions.
use serde::Serialize;
use serde_json::{json, Value};
use std::f64::consts::FRAC_PI_2;

pub const EXIT: f64 = 12.7;
pub type Point = (f64, f64); // radius, axial position

#[derive(Clone, Copy)]
pub enum Shape<'a> {
    Bare,
    Baffle,
    Tritonia,
    Gen2Proxy,
    Measured(&'a [Point]),
}

pub const KNOWN: [(&str, Shape); 4] = [
    ("bare", Shape::Bare),
    ("baffle12", Shape::Baffle),
    ("tritonia-s", Shape::Tritonia),
    ("a520g2-proxy", Shape::Gen2Proxy),
];

fn steps(n: usize) -> impl Iterator<Item = f64> {
    (1..=n).map(move |i| i as f64 / n as f64)
}

// Ray intersection with a rounded rectangle of half extents w, h.
fn rectangle(p: f64, w: f64, h: f64, corner: f64) -> f64 {
    let (y, x) = p.sin_cos();
    let (a, b) = (w - corner, h - corner);
    if w * y <= b * x {
        w / x
    } else if h * x <= a * y {
        h / y
    } else {
        a * x + b * y + (corner.powi(2) - (a * y - b * x).powi(2)).max(0.).sqrt()
    }
}

struct Contour {
    points: Vec<Point>,
    refinement: usize,
}

impl Contour {
    fn line(&mut self, (r, z): Point, segments: usize) {
        let &(a, b) = self.points.last().unwrap();
        self.points.extend(
            steps(segments * self.refinement).map(|t| (a * (1. - t) + r * t, b * (1. - t) + z * t)),
        );
    }

    fn tritonia(&mut self, p: f64) {
        // OS-SE eq. 5 and cubic morph, Batík, OS-SE Waveguide pp. 7, 10.
        let (length, q, n) = (64.8, 0.992, 3.7);
        let raw = |t: f64, angle: f64| {
            let alpha =
                (48.5 - 7. * (2. * angle).cos().powi(5) - 16. * angle.sin().powi(12)).to_radians();
            let s = 0.7 + 0.2 * angle.cos().powi(2);
            let z = t * length;
            let r = (EXIT.powi(2)
                + 2. * EXIT * z * 10_f64.to_radians().tan()
                + (z * alpha.tan()).powi(2))
            .sqrt();
            r + s * length / q * (1. - (1. - (q * t).powf(n)).powf(1. / n))
        };
        let mouth = rectangle(p, raw(1., 0.), raw(1., FRAC_PI_2), 18. * 0.48);
        let delta = mouth - raw(1., p);
        for u in steps(12 * self.refinement) {
            let t = 1. - (1. - u).powf(1.5);
            self.points
                .push((raw(t, p) + t.powi(3) * delta, length * t));
        }
        let face = rectangle(p, 103.2, 89.28, 6.);
        self.line((face, length), 1);
        self.line((face, 55.), 1);
        self.line((rectangle(p, 90., 75.175, 10.), 55.), 1);
        self.line((60., 20.), 4);
        self.line((60., 0.), 1);
        self.line((50., 0.), 1);
    }

    fn gen2_proxy(&mut self) {
        // Adapter join radius and quadratic taper are assumptions.
        let (join, length) = (26., 61.);
        let slope = 6_f64.to_radians().tan();
        let gap = join - EXIT - slope * length;
        for t in steps(6 * self.refinement) {
            self.points
                .push((EXIT + slope * length * t + gap * t * t, length * t));
        }
        // R-OSSE rev. 7 p. 4. Shape factors from the example in the paper.
        let (radius, k, r, b, m, q) = (260., 1.8, 0.3_f64, 0.3, 0.8, 3.7);
        let shift = b * (r.hypot(1. - m) - r.hypot(m));
        let axial = |t: f64| r.hypot(m) - r.hypot(t - m) + shift * t * t;
        let scale = 174. / steps(10000).map(axial).fold(0., f64::max);
        let c1 = (k * join).powi(2);
        let c2 = 2. * k * join * (slope + 2. * gap / length) * m / r.hypot(m);
        let c3 = ((radius + join * (k - 1.)).powi(2) - c1 - c2 * scale) / scale.powi(2);
        let body = |t: f64| {
            let inner = (c1 + c2 * scale * t + c3 * (scale * t).powi(2)).sqrt() + join * (1. - k);
            let outer = radius + scale * (1. - (1. + c3 * (t - 1.).powi(2)).sqrt());
            (
                inner * (1. - t.powf(q)) + outer * t.powf(q),
                length + scale * axial(t),
            )
        };
        let count = 20 * self.refinement;
        self.points.extend(steps(count).map(body));
        // Follow the solid side of the rolled lip with an 8 mm normal offset.
        for i in (0..=count).rev() {
            let t = i as f64 / count as f64;
            let (rad, z) = body(t);
            let (a, u) = body((t - 1e-5).max(0.));
            let (b, v) = body((t + 1e-5).min(1.));
            let offset = 8. / (v - u).hypot(b - a);
            let point = (rad + offset * (v - u), z - offset * (b - a));
            if i == count {
                self.line(point, 1);
            } else {
                self.points.push(point);
            }
        }
        self.line((38., 38.), 1);
        self.line((50., 0.), 1);
    }
}

fn contour(shape: Shape, p: f64, refinement: usize) -> Vec<Point> {
    let mut c = Contour {
        points: vec![(0., 0.)],
        refinement,
    };
    c.line((EXIT, 0.), 2);
    match shape {
        Shape::Bare => c.line((50., 0.), 3),
        Shape::Baffle => {
            let edge = rectangle(p, 152.4, 152.4, 0.);
            c.line((edge, 0.), 9);
            c.line((edge, -19.05), 1);
            c.line((50., -19.05), 6);
        }
        Shape::Tritonia => c.tritonia(p),
        Shape::Gen2Proxy => c.gen2_proxy(),
        Shape::Measured(profile) => {
            for &point in &profile[1..] {
                c.line(point, 1);
            }
            return c.points;
        }
    }
    c.line((50., -60.), 4);
    c.line((0., -60.), 4);
    c.points
}

#[derive(Serialize)]
struct Mesh {
    vertices: Vec<Value>,
    triangles: Vec<[u32; 3]>,
    tags: Vec<u32>,
}

#[derive(Serialize)]
struct Options {
    symmetry: &'static str,
    precision: &'static str,
}

#[derive(Serialize)]
pub struct Fixture {
    mesh: Mesh,
    velocities: Value,
    observation_points: Vec<Value>,
    frequencies: [u32; 3],
    options: Options,
}

fn rounded(value: f64) -> f64 {
    // Round directly to decimal places. Scaling by 1e12 first can double-round ties.
    format!("{value:.12}").parse().unwrap()
}

pub fn generate(shape: Shape, refinement: usize) -> Fixture {
    let n = 12 * refinement;
    let angle = |i: usize| i as f64 * FRAC_PI_2 / n as f64;
    let profiles: Vec<_> = (0..=n)
        .map(|i| contour(shape, angle(i), refinement))
        .collect();
    let mut mesh = Mesh {
        vertices: vec![json!([0, 0, 0])],
        triangles: vec![],
        tags: vec![],
    };
    let mut previous = vec![0; n + 1];
    // Walk from the source centre to the rear axis. Collapse the poles.
    for j in 1..profiles[0].len() {
        let mut current = Vec::with_capacity(n + 1);
        for (i, profile) in profiles.iter().enumerate() {
            let (r, z) = profile[j];
            if r != 0. || i == 0 {
                let (y, x) = angle(i).sin_cos();
                mesh.vertices
                    .push(json!([r * x, r * y, z].map(|v| rounded(v / 1000.))));
            }
            current.push((mesh.vertices.len() - 1) as u32);
        }
        for i in 0..n {
            let (a, b) = (previous[i], previous[i + 1]);
            let (c, d) = (current[i], current[i + 1]);
            for tri in [[a, c, d], [a, d, b]] {
                if tri[1] != tri[2] && tri[0] != tri[2] {
                    mesh.triangles.push(tri);
                    mesh.tags.push(if j <= 2 * refinement { 2 } else { 1 });
                }
            }
        }
        previous = current;
    }
    let mut observation_points = vec![];
    for vertical in [false, true] {
        for deg in (0..=180).step_by(5) {
            let (s, c) = (deg as f64).to_radians().sin_cos();
            let (x, z) = (rounded(2. * s), rounded(2. * c));
            observation_points.push(if vertical {
                json!([0, x, z])
            } else {
                json!([x, 0, z])
            });
        }
    }
    Fixture {
        mesh,
        velocities: json!({"2":[1,0]}),
        observation_points,
        frequencies: [1000, 4000, 10000],
        options: Options {
            symmetry: "XY",
            precision: "f64",
        },
    }
}
