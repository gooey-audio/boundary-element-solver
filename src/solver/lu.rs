//! Dense complex LU for WebAssembly.
//!
//! `gemm` has SIMD kernels for real f32 and f64 on wasm32 but only a scalar
//! one for complex numbers, which made faer's LU several times slower than
//! the hardware allows. Here every matrix product goes through the real
//! kernel. With interleaved storage (re, im, re, im, ...) the complex update
//!
//! `C -= A B`,  `C: m×n, A: m×k, B: k×n`
//!
//! is the real update of a `2m×n` matrix by `[A, iA]` (`2m×2k`) times `B`
//! seen as `2k×n`. `B` and `C` are used in place. Only `A` is expanded, at
//! most [`PANEL`] columns at a time.
//!
//! Native builds keep faer, whose complex kernels are vectorised there. The
//! module still compiles natively so its tests run with the others.
#![cfg_attr(not(any(test, target_arch = "wasm32")), allow(dead_code))]

use num_complex::Complex;
use web_time::Instant;

/// Complex columns of the left factor expanded per product.
const PANEL: usize = 128;
/// Columns factorised, or rows substituted, without further splitting.
const BASE: usize = 16;

/// Real scalar with a `gemm` kernel.
pub(super) trait Real: num_traits::Float + 'static {}
impl Real for f32 {}
impl Real for f64 {}

/// Factorise `a` and solve for every length-`n` column of `b`, in place.
/// Returns (factor seconds, solve seconds).
pub(super) fn solve_in_place<R: Real>(
    a: &mut [Complex<R>],
    n: usize,
    b: &mut [Complex<R>],
) -> (f64, f64) {
    let t = Instant::now();
    let swaps = factor(a, n);
    let factor_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    for b in b.chunks_exact_mut(n) {
        solve(a, &swaps, b);
    }
    (factor_s, t.elapsed().as_secs_f64())
}

/// Factorise the column-major `n×n` matrix `a` in place with partial
/// pivoting. Returns the row swapped with row `i` at each step `i`.
///
/// A singular matrix gives non-finite factors rather than an error, as
/// faer does; the caller checks the solution.
fn factor<R: Real>(a: &mut [Complex<R>], n: usize) -> Vec<usize> {
    assert_eq!(a.len(), n * n);
    let mut swaps = vec![0; n];
    let mut lu = Lu {
        a: a.as_mut_ptr(),
        ld: n,
        expanded: Vec::new(),
    };
    // SAFETY: the block is the whole of `a`, borrowed mutably for the call.
    unsafe { lu.factor(0, 0, n, n, &mut swaps) };
    swaps
}

/// Solve for one right-hand side with the output of [`factor`].
fn solve<R: Real>(a: &[Complex<R>], swaps: &[usize], b: &mut [Complex<R>]) {
    let n = b.len();
    assert_eq!((a.len(), swaps.len()), (n * n, n));
    for (i, &p) in swaps.iter().enumerate() {
        b.swap(i, p);
    }
    for j in 0..n {
        let (x, rest) = b[j..].split_first_mut().unwrap();
        sub_scaled(rest, &a[j * n + j + 1..(j + 1) * n], *x);
    }
    for j in (0..n).rev() {
        let (rest, x) = b[..=j].split_at_mut(j);
        x[0] = x[0] / a[j * n + j];
        sub_scaled(rest, &a[j * n..j * n + j], x[0]);
    }
}

/// `y -= x s`
#[inline]
fn sub_scaled<R: Real>(y: &mut [Complex<R>], x: &[Complex<R>], s: Complex<R>) {
    for (y, x) in y.iter_mut().zip(x) {
        y.re = y.re - (x.re * s.re - x.im * s.im);
        y.im = y.im - (x.re * s.im + x.im * s.re);
    }
}

/// Column-major matrix being factorised, `ld` rows apart. Methods address
/// blocks by their first row and column, which must lie inside the matrix.
struct Lu<R> {
    a: *mut Complex<R>,
    ld: usize,
    /// Scratch for `[A, iA]`, interleaved.
    expanded: Vec<R>,
}

impl<R: Real> Lu<R> {
    unsafe fn at(&self, row: usize, col: usize) -> *mut Complex<R> {
        self.a.add(row + col * self.ld)
    }

    /// Rows `row..row + len` of a column. Slices of one block may only be
    /// held together if they are of different columns.
    unsafe fn column<'a>(&self, row: usize, col: usize, len: usize) -> &'a mut [Complex<R>] {
        std::slice::from_raw_parts_mut(self.at(row, col), len)
    }

    /// Recursive LU of the `m×n` block at (`r`, `c`), `m >= n`. `swaps` gets
    /// one row index per column, relative to `r`.
    unsafe fn factor(&mut self, r: usize, c: usize, m: usize, n: usize, swaps: &mut [usize]) {
        if n <= BASE {
            return self.factor_base(r, c, m, n, swaps);
        }
        let left = n / 2;
        let right = n - left;
        let (top, bottom) = swaps.split_at_mut(left);
        self.factor(r, c, m, left, top);
        self.swap_rows(r, c + left, right, top);
        self.solve_lower(r, c, left, c + left, right);
        self.sub_product((r + left, c + left), (m - left, right, left), c, r);
        self.factor(r + left, c + left, m - left, right, bottom);
        self.swap_rows(r + left, c, left, bottom);
        for p in bottom {
            *p += left;
        }
    }

    unsafe fn factor_base(&mut self, r: usize, c: usize, m: usize, n: usize, swaps: &mut [usize]) {
        for (j, swap) in swaps.iter_mut().enumerate() {
            // |re| + |im| ranks pivots as LAPACK does, without square roots.
            let (mut p, mut largest) = (0, -R::one());
            for (i, z) in self.column(r + j, c + j, m - j).iter().enumerate() {
                let size = z.re.abs() + z.im.abs();
                if size > largest {
                    (p, largest) = (i, size);
                }
            }
            *swap = j + p;
            if p != 0 {
                for k in 0..n {
                    self.at(r + j, c + k).swap(self.at(r + j + p, c + k));
                }
            }
            let (pivot, below) = self.column(r + j, c + j, m - j).split_first_mut().unwrap();
            let inv = pivot.inv();
            for z in below.iter_mut() {
                *z = *z * inv;
            }
            for k in j + 1..n {
                let (head, rest) = self.column(r + j, c + k, m - j).split_first_mut().unwrap();
                sub_scaled(rest, below, *head);
            }
        }
    }

    /// Apply `swaps` (relative to row `r`) to `cols` columns from `c`.
    unsafe fn swap_rows(&mut self, r: usize, c: usize, cols: usize, swaps: &[usize]) {
        for col in c..c + cols {
            let base = self.at(r, col);
            for (i, &p) in swaps.iter().enumerate() {
                base.add(i).swap(base.add(p));
            }
        }
    }

    /// `B = L⁻¹ B` for the unit lower triangle `L` (`n×n` at (`r`, `lc`)) and
    /// the `n×cols` block `B` at (`r`, `bc`).
    unsafe fn solve_lower(&mut self, r: usize, lc: usize, n: usize, bc: usize, cols: usize) {
        if n <= BASE {
            for col in bc..bc + cols {
                let b = self.column(r, col, n);
                for j in 0..n {
                    let (x, rest) = b[j..].split_first_mut().unwrap();
                    sub_scaled(rest, self.column(r + j + 1, lc + j, n - j - 1), *x);
                }
            }
            return;
        }
        let top = n / 2;
        self.solve_lower(r, lc, top, bc, cols);
        self.sub_product((r + top, bc), (n - top, cols, top), lc, r);
        self.solve_lower(r + top, lc + top, n - top, bc, cols);
    }

    /// `C -= A B` for blocks of the matrix: `C` (`m×n`) at `at`, `A` (`m×k`)
    /// in the same rows from column `ac`, `B` (`k×n`) in the same columns
    /// from row `br`.
    unsafe fn sub_product(
        &mut self,
        (row, col): (usize, usize),
        (m, n, k): (usize, usize, usize),
        ac: usize,
        br: usize,
    ) {
        if m == 0 || n == 0 {
            return;
        }
        for start in (0..k).step_by(PANEL) {
            let cols = PANEL.min(k - start);
            self.expanded.clear();
            self.expanded.reserve(4 * m * cols);
            for j in 0..cols {
                let a = self.column(row, ac + start + j, m);
                self.expanded.extend(a.iter().flat_map(|z| [z.re, z.im]));
                self.expanded.extend(a.iter().flat_map(|z| [-z.im, z.re]));
            }
            // `Complex` is `repr(C)`, so its columns are interleaved reals.
            gemm::gemm(
                2 * m,
                n,
                2 * cols,
                self.at(row, col).cast::<R>(),
                2 * self.ld as isize,
                1,
                true,
                self.expanded.as_ptr(),
                2 * m as isize,
                1,
                self.at(br + start, col).cast::<R>().cast_const(),
                2 * self.ld as isize,
                1,
                R::one(),
                -R::one(),
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic values in (-1, 1) (xorshift).
    fn random<R: Real>(len: usize) -> Vec<Complex<R>> {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            R::from(state as f64 / u64::MAX as f64 * 2.0 - 1.0).unwrap()
        };
        (0..len).map(|_| Complex::new(next(), next())).collect()
    }

    /// Largest residual of `A x = b`, relative to `n max|A| max|x|`.
    fn residual<R: Real>(a: &[Complex<R>], x: &[Complex<R>], b: &[Complex<R>]) -> f64 {
        let n = b.len();
        let wide = |z: Complex<R>| Complex::new(z.re.to_f64().unwrap(), z.im.to_f64().unwrap());
        let max = |v: &[Complex<R>]| v.iter().map(|z| wide(*z).norm()).fold(0.0, f64::max);
        let worst = (0..n)
            .map(|i| {
                let ax: Complex<f64> = (0..n).map(|j| wide(a[j * n + i]) * wide(x[j])).sum();
                (ax - wide(b[i])).norm()
            })
            .fold(0.0, f64::max);
        worst / (n as f64 * max(a) * max(x))
    }

    fn check<R: Real>(tolerance: f64) {
        // Around the base case, uneven splits, and more than one panel.
        for n in [1, 2, 15, 16, 17, 33, 100, 2 * PANEL + 1, 2 * PANEL + 77] {
            let a = random::<R>(n * n);
            let b = random::<R>(n);
            let mut lu = a.clone();
            let swaps = factor(&mut lu, n);
            assert!(swaps.iter().enumerate().all(|(i, &p)| i <= p && p < n));
            // Pivots largest in |re| + |im| bound every multiplier by sqrt(2).
            for j in 0..n {
                assert!(lu[j * n + j + 1..(j + 1) * n]
                    .iter()
                    .all(|z| z.norm().to_f64().unwrap() < 1.4143));
            }
            // Two right-hand sides through the entry point the solver uses.
            let mut x = [b.clone(), b.clone()].concat();
            solve_in_place(&mut a.clone(), n, &mut x);
            assert!(x[..n] == x[n..]);
            let r = residual(&a, &x[..n], &b);
            assert!(r < tolerance, "n = {n}: residual {r:e}");
        }
    }

    #[test]
    fn solves_random_systems_to_working_precision() {
        check::<f64>(1e-14);
        check::<f32>(1e-6);
    }

    #[test]
    fn pivots_past_a_zero_diagonal() {
        // A cyclic shift needs a swap at every step but the last.
        let n = 40;
        let mut a = vec![Complex::new(0.0f64, 0.0); n * n];
        for j in 0..n {
            a[j * n + (j + 1) % n] = Complex::new(0.0, 2.0);
        }
        let b = random::<f64>(n);
        let mut x = b.clone();
        let swaps = factor(&mut a, n);
        solve(&a, &swaps, &mut x);
        for j in 0..n {
            assert!((x[j] * Complex::new(0.0, 2.0) - b[(j + 1) % n]).norm() < 1e-15);
        }
    }

    #[test]
    fn singular_systems_are_not_finite() {
        let mut a = vec![Complex::new(1.0f32, 0.0); 20 * 20];
        let mut x = random::<f32>(20);
        let swaps = factor(&mut a, 20);
        solve(&a, &swaps, &mut x);
        assert!(x.iter().any(|z| !z.is_finite()));
    }
}
