//! The error function and its complement.
//!
//! Up to 3/4 it is `x + x P(x^2)`. Above that the complement is `e^(-x^2) G(t) / (1 + 2x)`, where
//! `t = (x - c) / (x + c)` folds the long tail into [-1, 1]. All are Remez fits, a short set for
//! `f32` and a longer one for `f64`.

use super::exp::{exp_times, exp2_short, settle};
use super::table::{EXP_FIT, erf_table, exp2_table};
use super::{high, narrow, pick, poly};
use crate::round::double::copysign;
use core::f64::consts::LOG2_E;

/// Where the two forms meet.
const NEAR: f64 = 0.75;
/// `P` for `f32`, relative error 2^-41.3.
const NEAR32: [f64; 8] = [
    0.12837916709508435,
    -0.37612638893575046,
    0.11283791315395404,
    -0.026866120298017014,
    0.00522362590273953,
    -0.0008534902694610407,
    0.000117685583858917,
    -1.166004212992174e-05,
];
/// `P` for `f64`, relative error 2^-60.1.
const NEAR64: [f64; 11] = [
    0.1283791670955126,
    -0.37612638903183715,
    0.11283791670952481,
    -0.02686617064440249,
    0.005223977615122376,
    -0.000854832616909421,
    0.00012055288777287501,
    -1.4924176638370485e-05,
    1.6430388234261045e-06,
    -1.593760021104595e-07,
    1.1463758689717698e-08,
];
/// `G` for `f32` up to x = 10.5, relative error 2^-43.7.
const FAR32: [f64; 14] = [
    1.2530080582697123,
    -0.13562110612237746,
    -0.04756229434828599,
    0.12964515847477068,
    -0.11927366367144215,
    0.0683080341663628,
    -0.023770510057536807,
    0.0025293017951521384,
    0.0018886452952562784,
    -0.0007792218595565343,
    -0.00010493745703263145,
    0.0001228722806455083,
    4.3677271092996494e-06,
    -1.5888007680769348e-05,
];
const FAR32_CENTER: f64 = 3.0;
/// `G` for `f64` up to x = 28, relative error 2^-57.2.
const FAR64: [f64; 21] = [
    1.2329951186255526,
    -0.13962111684056236,
    0.015379652102622134,
    0.06809705425466815,
    -0.10103906603647193,
    0.09373283499941533,
    -0.06633036580769285,
    0.03716751551609767,
    -0.016197734119408804,
    0.0050319702156594965,
    -0.0007577728108008271,
    -0.0001992582954002029,
    0.00015061944772357423,
    -2.439239398358408e-05,
    -1.1215732293986192e-05,
    5.69117330785974e-06,
    2.835074853742013e-07,
    -7.939629275745656e-07,
    8.286575787499135e-08,
    7.931422597675281e-08,
    -1.886808664109523e-08,
];
const FAR64_CENTER: f64 = 4.0;

/// `erf x` for |x| up to 3/4.
#[inline]
fn erf_near<const N: usize>(x: f64, coeffs: &[f64; N]) -> f64 {
    x + x * poly(x * x, coeffs)
}

/// `G(t) / (1 + 2x)`: `erfc x` without its `e^(-x^2)`.
#[inline]
fn tail_factor<const N: usize>(x: f64, center: f64, coeffs: &[f64; N]) -> f64 {
    poly((x - center) / (x + center), coeffs) / (1.0 + 2.0 * x)
}

/// `erfc x` for x from 3/4 to 10.2, with the digits an `f32` needs.
#[inline]
fn far_short(x: f64, exp2: fn(f64) -> f64) -> f64 {
    exp2(x * x * -LOG2_E) * tail_factor(x, FAR32_CENTER, &FAR32)
}

/// `(erf |x|, erfc |x|)` for the `f32` functions. Both forms run and one is picked, so a loop
/// vectorizes.
#[inline]
fn both_short(x: f64) -> (f64, f64) {
    /// `erfc` rounds to 0 from here.
    const END: f64 = 10.2;
    let a = x.abs();
    let a = if a > END { END } else { a };
    let near = erf_near(a, &NEAR32);
    let far = far_short(a, exp2_short);
    let is_far = a > NEAR;
    (pick(near, 1.0 - far, is_far), pick(1.0 - near, far, is_far))
}

/// Error function, `2/sqrt(pi)` times the integral of `e^(-t^2)` from 0 to `x`. Within 1 ulp.
///
/// ```
/// // the exact GELU
/// let gelu = |x: f32| 0.5 * x * (1.0 + mantissa::erf(x * core::f32::consts::FRAC_1_SQRT_2));
/// assert!((gelu(1.0) - 0.8413447).abs() < 1e-6);
/// ```
#[inline]
pub fn erf(x: f32) -> f32 {
    /// It rounds to 1 before this.
    const END: f64 = 3.93;
    let a = f64::from(super::abs(x));
    let y = if a < END {
        settle(erf_table(a), a, long::erf)
    } else {
        long::erf(a)
    };
    super::copysign(y, x)
}

/// The forms without a table, for loops.
pub(crate) mod long {
    use super::{both_short, narrow, pick};
    use crate::copysign;

    #[inline]
    pub(crate) fn erf(x: f64) -> f32 {
        let y = narrow(both_short(x).0);
        copysign(y, narrow(x))
    }

    #[inline]
    pub(crate) fn erfc(x: f64) -> f32 {
        let (erf, erfc) = both_short(x);
        narrow(pick(erfc, 1.0 + erf, x < 0.0))
    }
}

/// `1 - erf(x)`, accurate where `erf` is near 1. Within 1 ulp.
///
/// ```
/// assert_eq!(mantissa::erf(5.0), 1.0);
/// assert!(mantissa::erfc(5.0) > 1.5e-12);
/// ```
#[inline]
pub fn erfc(x: f32) -> f32 {
    /// It rounds to 0 from here.
    const END: f64 = 10.2;
    /// From here down it rounds to 2.
    const LOW: f64 = -3.93;
    let x = f64::from(x);
    if x > NEAR && x < END {
        settle(far_short(x, |y| exp2_table(y, &EXP_FIT)), x, long::erfc)
    } else if x > LOW && x <= NEAR {
        settle(1.0 - copysign(erf_table(x.abs()), x), x, long::erfc)
    } else {
        long::erfc(x)
    }
}

/// `erfc x` for x above 3/4.
#[inline]
fn erfc_far(x: f64) -> f64 {
    /// It rounds to 0 from here.
    const END: f64 = 27.5;
    if x > END {
        return 0.0;
    }
    let factor = tail_factor(x, FAR64_CENTER, &FAR64);
    // x^2 in two parts: the square of the upper half is exact
    let head = high(x);
    exp_times(-(head * head), (head - x) * (head + x), factor)
}

/// `f64` versions of the functions in this file.
pub mod double {
    use super::{NEAR, NEAR64, erf_near, erfc_far};
    use crate::round::double::copysign;

    /// Error function. Within 2 ulp.
    #[inline]
    pub fn erf(x: f64) -> f64 {
        let a = x.abs();
        if a > NEAR {
            copysign(1.0 - erfc_far(a), x)
        } else {
            erf_near(x, &NEAR64)
        }
    }

    /// `1 - erf(x)`, accurate where `erf` is near 1. Within 6 ulp.
    #[inline]
    pub fn erfc(x: f64) -> f64 {
        if x > NEAR { erfc_far(x) } else { 1.0 - erf(x) }
    }
}

#[cfg(test)]
mod tests {
    use super::{erf, erfc};
    use crate::{double, narrow};
    use core::f64::consts::PI;

    /// `erfc x` from its continued fraction `e^(-x^2) / sqrt(pi) / (x + 1/2 / (x + 1 / (x + ...)))`,
    /// for x from 2 up.
    fn by_fraction(x: f64) -> f64 {
        let deep = (1..200)
            .rev()
            .fold(x, |below, k| x + 0.5 * f64::from(k) / below);
        double::exp(-x * x) / (double::sqrt(PI) * deep)
    }

    /// `erf b - erf a` by Simpson's rule over 256 steps.
    fn by_integral(a: f64, b: f64) -> f64 {
        let step = (b - a) / 256.0;
        let sum: f64 = (0..=256)
            .map(|i| {
                let t = a + step * f64::from(i);
                let weight = match i {
                    0 | 256 => 1.0,
                    i if i % 2 == 1 => 4.0,
                    _ => 2.0,
                };
                weight * double::exp(-t * t)
            })
            .sum();
        2.0 / double::sqrt(PI) * sum * step / 3.0
    }

    #[test]
    fn erf_grows_by_the_integral() {
        for i in -40..40 {
            let (a, b) = (f64::from(i) * 0.1, f64::from(i + 1) * 0.1);
            let want = by_integral(a, b);
            assert!(
                (double::erf(b) - double::erf(a) - want).abs() < 1e-14,
                "erf {a}..{b}"
            );
            assert!(
                (double::erfc(a) - double::erfc(b) - want).abs() < 1e-14,
                "erfc {a}..{b}"
            );
        }
    }

    #[test]
    fn the_tail_keeps_its_digits() {
        for i in 0..240 {
            let x = 2.0 + f64::from(i) * 0.1;
            let want = by_fraction(x);
            // `exp` of the rounded square is off by up to x^2 ulp here
            assert!((double::erfc(x) / want - 1.0).abs() < 3e-13, "erfc {x}");
        }
    }

    #[test]
    fn erf_edges() {
        for x in [
            0.0,
            -0.0,
            1e-310,
            f64::INFINITY,
            f64::NEG_INFINITY,
            30.0,
            -30.0,
        ] {
            let (e, c) = (double::erf(x), double::erfc(x));
            assert_eq!(e.is_sign_negative(), x.is_sign_negative());
            assert_eq!(c, 1.0 - e);
            assert_eq!(erf(narrow(x)).to_bits(), narrow(e).to_bits());
            assert_eq!(erfc(narrow(x)).to_bits(), narrow(c).to_bits());
        }
        assert!(erf(f32::NAN).is_nan() && erfc(f32::NAN).is_nan());
        assert!(double::erf(f64::NAN).is_nan() && double::erfc(f64::NAN).is_nan());
    }

    /// The `f32` ones have their own coefficients.
    #[test]
    fn f32_agrees_with_f64() {
        for i in -11_000i16..11_000 {
            let x = f32::from(i) * 0.001;
            for (got, want) in [
                (erf(x), narrow(double::erf(x.into()))),
                (erfc(x), narrow(double::erfc(x.into()))),
            ] {
                assert!(
                    got.to_bits().abs_diff(want.to_bits()) <= 1,
                    "at {x}: {got}, {want}"
                );
            }
        }
    }
}
