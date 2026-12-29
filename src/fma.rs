//! `a * b + c` rounded once. The hardware instruction where the build may use one, else the same
//! bits in software.

#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "fma")
    ))
))]
mod soft;

/// `a * b + c`, rounded once. Same result as `f32::mul_add`.
///
/// ```
/// let x = 1.0 + f32::EPSILON;
/// assert_eq!(mantissa::mul_add(x, x, -1.0), x.mul_add(x, -1.0));
/// ```
#[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
#[inline]
#[allow(unsafe_code)]
pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    use core::arch::x86_64::{_mm_cvtss_f32, _mm_fmadd_ss, _mm_set_ss};
    // SAFETY: the build has the `fma` feature on.
    unsafe { _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))) }
}

/// `a * b + c`, rounded once. Same result as `f32::mul_add`.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline]
#[allow(unsafe_code)]
pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    use core::arch::aarch64::{vdup_n_f32, vfma_f32, vget_lane_f32};
    // SAFETY: the build has the `neon` feature on.
    unsafe { vget_lane_f32::<0>(vfma_f32(vdup_n_f32(c), vdup_n_f32(a), vdup_n_f32(b))) }
}

/// `a * b + c`, rounded once. Same result as `f32::mul_add`.
///
/// ```
/// let x = 1.0 + f32::EPSILON;
/// assert_eq!(mantissa::mul_add(x, x, -1.0), x.mul_add(x, -1.0));
/// ```
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "neon"),
    all(target_arch = "x86_64", target_feature = "fma")
)))]
#[inline]
pub fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    soft::fused32(a, b, c)
}

/// `f64` version of the function in this file.
pub mod double {
    /// `a * b + c`, rounded once. Same result as `f64::mul_add`.
    #[cfg(all(target_arch = "x86_64", target_feature = "fma"))]
    #[inline]
    #[allow(unsafe_code)]
    pub fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        use core::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
        // SAFETY: the build has the `fma` feature on.
        unsafe { _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c))) }
    }

    /// `a * b + c`, rounded once. Same result as `f64::mul_add`.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline]
    #[allow(unsafe_code)]
    pub fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        use core::arch::aarch64::{vdup_n_f64, vfma_f64, vget_lane_f64};
        // SAFETY: the build has the `neon` feature on.
        unsafe { vget_lane_f64::<0>(vfma_f64(vdup_n_f64(c), vdup_n_f64(a), vdup_n_f64(b))) }
    }

    /// `a * b + c`, rounded once. Same result as `f64::mul_add`.
    #[cfg(not(any(
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "x86_64", target_feature = "fma")
    )))]
    #[inline]
    pub fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        super::soft::fused64(a, b, c)
    }
}

#[cfg(test)]
mod tests {
    use super::soft::{fused32, fused64};
    use super::{double, mul_add};
    use crate::narrow;
    use crate::tests::Lcg;

    fn same(got: f64, want: f64) -> bool {
        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
    }

    fn check64(a: f64, b: f64, c: f64) {
        let want = a.mul_add(b, c);
        for got in [fused64(a, b, c), double::mul_add(a, b, c)] {
            assert!(
                same(got, want),
                "{a:e} * {b:e} + {c:e}: {got:e}, std {want:e}"
            );
        }
    }

    fn check32(a: f32, b: f32, c: f32) {
        let want = a.mul_add(b, c);
        for got in [fused32(a, b, c), mul_add(a, b, c)] {
            assert!(
                same(got.into(), want.into()),
                "{a:e} * {b:e} + {c:e}: {got:e}, std {want:e}"
            );
        }
    }

    const ENDS: [f64; 13] = [
        0.0,
        1.0,
        1.5,
        f64::EPSILON,
        5e-324,
        1.5e-323,
        1e-310,
        f64::MIN_POSITIVE,
        1e-160,
        1e160,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
    ];

    #[test]
    fn fused_matches_std_at_the_edges() {
        let ends = || ENDS.iter().flat_map(|&v| [v, -v]);
        for a in ends() {
            for b in ends() {
                for c in ends() {
                    check64(a, b, c);
                    check32(narrow(a), narrow(b), narrow(c));
                }
            }
        }
    }

    #[test]
    fn fused_matches_std_on_any_bits() {
        let mut rng = Lcg::new(61);
        for _ in 0..400_000 {
            let (a, b, c) = (rng.finite64(), rng.finite64(), rng.finite64());
            check64(a, b, c);
            check32(rng.finite(), rng.finite(), rng.finite());
        }
    }

    /// The sum near the product, where bits cancel, and near half a unit of it, where a second
    /// rounding shows.
    #[test]
    fn fused_matches_std_near_the_product() {
        let mut rng = Lcg::new(67);
        for i in 0..400_000u32 {
            let scale = 2f64.powi((i % 2090) as i32 - 1060);
            let (a, b) = (rng.range64(-2.0, 2.0) * scale, rng.range64(-2.0, 2.0));
            let p = a * b;
            for c in [
                -p,
                -f64::from_bits(p.to_bits() + 1),
                p * f64::EPSILON * 0.5,
                p * 9_007_199_254_740_992.0,
                p,
            ] {
                check64(a, b, c);
                check64(b, a, -c);
            }
            let (a, b) = (
                rng.range(-2.0, 2.0),
                rng.range(-2.0, 2.0) * 2f32.powi((i % 270) as i32 - 140),
            );
            let p = a * b;
            for c in [-p, p * 5.960_464_5e-8, p * 16_777_216.0, 1e-45] {
                check32(a, b, c);
            }
        }
    }
}
