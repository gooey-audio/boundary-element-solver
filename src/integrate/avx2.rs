//! Four independent quadrature points per AVX2 register. Keep the scalar
//! summation order so cancellation, especially in W, is unchanged.
use super::*;
use std::arch::x86_64::{
    __m256d as F64x4, _mm256_add_pd as add, _mm256_mul_pd as mul, _mm256_set1_pd as splat,
    _mm256_sub_pd as sub, *,
};

#[inline]
#[target_feature(enable = "avx2")]
fn polynomial(z: F64x4, coeff: [f64; 6]) -> F64x4 {
    let mut p = splat(coeff[5]);
    for i in (0..5).rev() {
        p = add(splat(coeff[i]), mul(z, p));
    }
    p
}

/// Vector counterpart of fast_sin_cos. Return None before doing any
/// reduction if a lane needs the scalar path (including NaN and infinity).
#[inline]
#[target_feature(enable = "avx2")]
fn sin_cos(phase: F64x4) -> Option<(F64x4, F64x4)> {
    let small = _mm256_cmp_pd::<_CMP_LT_OQ>(phase, splat(PHASE_LIMIT));
    if _mm256_movemask_pd(small) != 15 || _mm256_movemask_pd(phase) != 0 {
        return None;
    }
    // Match f64::round at half-integers, including quadrant boundaries.
    let scaled = mul(phase, splat(std::f64::consts::FRAC_2_PI));
    let floor = _mm256_floor_pd(scaled);
    let up = _mm256_cmp_pd::<_CMP_GE_OQ>(sub(scaled, floor), splat(0.5));
    let q = add(floor, _mm256_and_pd(up, splat(1.0)));
    let mut r = phase;
    for term in HALF_PI_SPLIT {
        r = sub(r, mul(q, splat(term)));
    }
    let z = mul(r, r);
    let s = add(r, mul(mul(r, z), polynomial(z, SIN_COEFF)));
    let c = add(
        sub(splat(1.0), mul(splat(0.5), z)),
        mul(mul(z, z), polynomial(z, COS_COEFF)),
    );

    // Quadrant bit 0 swaps sine/cosine. Bit 1 negates sine, and the
    // XOR of both bits negates cosine. Blend and XOR use sign bits.
    let bits = _mm256_cvtepi32_epi64(_mm256_cvttpd_epi32(q));
    let swap = _mm256_castsi256_pd(_mm256_slli_epi64::<63>(bits));
    let sign = _mm256_and_pd(
        splat(-0.0),
        _mm256_castsi256_pd(_mm256_slli_epi64::<62>(bits)),
    );
    Some((
        _mm256_xor_pd(_mm256_blendv_pd(s, c, swap), sign),
        _mm256_xor_pd(_mm256_blendv_pd(c, s, swap), _mm256_xor_pd(sign, swap)),
    ))
}

#[inline]
#[target_feature(enable = "avx2")]
fn dot3([x, y, z]: [F64x4; 3], n: V3) -> F64x4 {
    add(
        add(mul(x, splat(n[0])), mul(y, splat(n[1]))),
        mul(z, splat(n[2])),
    )
}

#[inline]
#[target_feature(enable = "avx2")]
fn sum<const N: usize>(out: &mut C, re: F64x4, im: F64x4) {
    // SAFETY: __m256d contains four contiguous f64 lanes, in array order.
    let re = unsafe { std::mem::transmute::<F64x4, [f64; 4]>(re) };
    let im = unsafe { std::mem::transmute::<F64x4, [f64; 4]>(im) };
    for i in 0..N {
        *out += C::new(re[i], im[i]);
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn batch<const M: u8, const N: usize>(
    acc: &mut Ints,
    points: &[(V3, f64); N],
    x: V3,
    nx: V3,
    ny: V3,
    k: f64,
) {
    // Duplicate the last real point for a three-point rule. Its fourth
    // lane is never summed, and cannot introduce a spurious singularity.
    let [(a, wa), (b, wb), (c, wc), (d, wd)] = [points[0], points[1], points[2], points[N - 1]];
    let r = [0, 1, 2].map(|i| sub(splat(x[i]), _mm256_setr_pd(a[i], b[i], c[i], d[i])));
    let rr = _mm256_sqrt_pd(add(add(mul(r[0], r[0]), mul(r[1], r[1])), mul(r[2], r[2])));
    let Some((s, c)) = sin_cos(mul(splat(k), rr)) else {
        for &(y, w) in points {
            accumulate::<M>(acc, x, nx, y, ny, w, k);
        }
        return;
    };
    let ir = _mm256_div_pd(splat(1.0), rr);
    let gs = mul(mul(_mm256_setr_pd(wa, wb, wc, wd), splat(INV_4PI)), ir);
    let gr = mul(c, gs);
    let gi = mul(_mm256_xor_pd(s, splat(-0.0)), gs);
    if need_v(M) {
        sum::<N>(&mut acc.v, gr, gi);
    }
    let rny = dot3(r, ny);
    let rnx = dot3(r, nx);
    let hr = sub(mul(gr, ir), mul(gi, splat(k)));
    let hi = add(mul(gr, splat(k)), mul(gi, ir));
    if need_k(M) {
        let factor = mul(rny, ir);
        sum::<N>(&mut acc.k, mul(hr, factor), mul(hi, factor));
    }
    if need_kp(M) {
        let factor = _mm256_xor_pd(mul(rnx, ir), splat(-0.0));
        sum::<N>(&mut acc.kp, mul(hr, factor), mul(hi, factor));
    }
    if need_w(M) {
        let ir2 = mul(ir, ir);
        let nn = splat(dot(nx, ny));
        let prod = mul(mul(rnx, rny), ir2);
        let wr = sub(
            mul(ir2, nn),
            mul(sub(mul(splat(3.), ir2), splat(k * k)), prod),
        );
        let wi = sub(
            mul(mul(splat(k), ir), nn),
            mul(mul(splat(3. * k), ir), prod),
        );
        sum::<N>(
            &mut acc.w,
            sub(mul(gr, wr), mul(gi, wi)),
            add(mul(gr, wi), mul(gi, wr)),
        );
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn rule<const M: u8>(points: &[(V3, f64)], x: V3, nx: V3, ny: V3, k: f64) -> Ints {
    let mut acc = Ints::default();
    let (groups, tail) = points.as_chunks::<4>();
    for group in groups {
        batch::<M, 4>(&mut acc, group, x, nx, ny, k);
    }
    if let Ok(three) = tail.try_into() {
        batch::<M, 3>(&mut acc, three, x, nx, ny, k);
    } else {
        for &(y, w) in tail {
            accumulate::<M>(&mut acc, x, nx, y, ny, w, k);
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_reduction_agrees_at_quadrant_boundaries() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for i in [0, 1, 2, 3, 4, 13, 1024, 32767, 63660] {
            let x = (i as f64 + 0.5) * std::f64::consts::FRAC_PI_2;
            let phases = [x.next_down(), x, x.next_up(), PHASE_LIMIT.next_down()];
            // SAFETY: AVX2 was detected above. All three registers have
            // exactly the layout of four f64 lanes.
            let (s, c): ([f64; 4], [f64; 4]) = unsafe {
                let (s, c) = sin_cos(std::mem::transmute::<[f64; 4], F64x4>(phases)).unwrap();
                (
                    std::mem::transmute::<F64x4, [f64; 4]>(s),
                    std::mem::transmute::<F64x4, [f64; 4]>(c),
                )
            };
            for (j, phase) in phases.iter().enumerate() {
                assert_eq!((s[j], c[j]), fast_sin_cos(*phase));
            }
        }
    }

    fn compare<const M: u8>() {
        let x = [0.3, -1.4, 0.6];
        let nx = [0.36, -0.48, 0.8];
        let ny = [0., 0.8, 0.6];
        let points: Vec<_> = (0..169)
            .map(|i| {
                let t = i as f64 / 169.;
                ([t, t * t, 0.003 - t], 0.02 + t)
            })
            .collect();
        // Include mixed fast/slow phase batches, the static case and all
        // possible remainders, including the padded q3 and q7 tails.
        for k in [0., 1.5, 24., 50000., 1e6, -2.] {
            for n in [1, 2, 3, 4, 7, 8, 16, 25, 169] {
                let mut expected = Ints::default();
                for &(y, w) in &points[..n] {
                    accumulate::<M>(&mut expected, x, nx, y, ny, w, k);
                }
                // SAFETY: the caller checks AVX2 availability.
                let out = unsafe { rule::<M>(&points[..n], x, nx, ny, k) };
                assert_eq!(
                    [out.v, out.k, out.kp, out.w],
                    [expected.v, expected.k, expected.kp, expected.w],
                    "mode={M} k={k} n={n}"
                );
            }
        }
    }

    #[test]
    fn regular_rules_match_scalar_in_all_modes() {
        if std::arch::is_x86_feature_detected!("avx2") {
            compare::<MODE_ALL>();
            compare::<MODE_MATRIX>();
            compare::<MODE_RHS>();
            compare::<MODE_FIELD>();
        }
    }
}
