//! The gamma function and its logarithm.
//!
//! Between -12 and 12 the argument is stepped into [2, 3], where a Remez fit takes it. Above 12 it
//! is Stirling's series, and below -12 the reflection `gamma(-a) = -pi / (a sin(pi a) gamma(a))`.

use super::exp::{exp_times, ln_short};
use super::table::ln_fine;
use super::{high, narrow, poly};
use crate::exp::double::ln;
use crate::round::double::{abs, copysign, floor, fract};
use crate::trig::double::sin_pi;
use core::f64::consts::PI;

/// From here the series is used.
const STIRLING: f64 = 12.0;
/// `gamma(2.5 + t)` for |t| <= 1/2, relative error 2^-60.2.
const GAMMA: [f64; 18] = [
    1.329340388179137,
    0.9347345216260855,
    0.6545585779813362,
    0.25387124684114654,
    0.10967323400222137,
    0.028360780594619377,
    0.010392403423357056,
    0.0016074004908817221,
    0.0007544741818358872,
    3.941697404090045e-06,
    6.132935830468499e-05,
    -1.2800897756176005e-05,
    7.25807768127344e-06,
    -2.564126547090521e-06,
    1.0657076307447306e-06,
    -4.1369801190201125e-07,
    2.0569250501740932e-07,
    -8.697151784447018e-08,
];
/// `ln(gamma(1.5 + t)) / ((t + 1/2) (t - 1/2))`, relative error 2^-59.5.
const LN_GAMMA_1: [f64; 22] = [
    0.4831289505409809,
    -0.14595989591430608,
    0.06291140107456437,
    -0.03130848750100938,
    0.01679709863127601,
    -0.009425622448635457,
    0.005446457839031068,
    -0.0032120740693570783,
    0.0019229163152680283,
    -0.001164414679902756,
    0.0007115190304139871,
    -0.0004379918259179812,
    0.00027131407672614517,
    -0.00016892809049449118,
    0.00010535321845596255,
    -6.608805713871633e-05,
    4.3034175133769305e-05,
    -2.7371273298202783e-05,
    1.317377612278941e-05,
    -8.053109514625288e-06,
    1.2149816262459063e-05,
    -7.991042700685653e-06,
];
/// `ln(gamma(2.5 + t)) / ((t + 3/2) (t + 1/2))`, relative error 2^-59.2.
const LN_GAMMA_2: [f64; 17] = [
    0.37957716063055885,
    -0.07466357415449941,
    0.01990515430474318,
    -0.006018768527036939,
    0.001949057488948654,
    -0.0006586397065639181,
    0.00022905363740080356,
    -8.130229410109412e-05,
    2.9299284288563338e-05,
    -1.0682258920665087e-05,
    3.930576108979503e-06,
    -1.4575552392852068e-06,
    5.436555167017166e-07,
    -2.0150616374717828e-07,
    7.574059432016683e-08,
    -3.386125055322095e-08,
    1.296457794068359e-08,
];
/// Stirling's series in `1/x`, odd powers, from the Bernoulli numbers.
const SERIES: [f64; 8] = [
    0.08333333333333333,
    -0.002777777777777778,
    0.0007936507936507937,
    -0.0005952380952380953,
    0.0008417508417508417,
    -0.0019175269175269176,
    0.00641025641025641,
    -0.029550653594771242,
];

/// `SERIES` fitted for x from 3 up, relative error of `ln(gamma(x))` 2^-63.2.
const SERIES_LOW: [f64; 12] = [
    0.08333333333333301,
    -0.002777777777607551,
    0.0007936507606906674,
    -0.0005952347552780683,
    0.0008415449731835816,
    -0.0019091244454328819,
    0.006170101733243612,
    -0.0245264691658928,
    0.09904046757293426,
    -0.33304139329870286,
    0.7595061253358203,
    -0.840120876885915,
];

/// As `SERIES_LOW`, relative error 2^-51.
const SERIES_SHORT: [f64; 8] = [
    0.08333333333271832,
    -0.0027777776272351245,
    0.0007936372593415251,
    -0.0005946165443990373,
    0.000825047674608973,
    -0.001635045060959451,
    0.003235422632052923,
    -0.0038174025515467806,
];
const HALF_LN_2PI: f64 = 0.9189385332046728;

/// What `ln(gamma(x))` is above `(x - 1/2) ln x - x + ln(2 pi) / 2`, for x from 12 up
/// with `SERIES`, from 3 up with `SERIES_LOW`.
#[inline]
fn series<const N: usize>(x: f64, terms: &[f64; N]) -> f64 {
    let inverse = 1.0 / x;
    inverse * poly(inverse * inverse, terms)
}

/// `gamma x` for x from 12 to 180.
fn gamma_stirling(x: f64) -> f64 {
    const SQRT_2PI: f64 = 2.5066282746310002;
    let power = x - 0.5;
    let (head, tail) = ln_fine(x, 0.0);
    // power * ln x - x, the large part exact
    let power_head = high(power);
    let large = power_head * head;
    let exponent = large - x;
    let lost = (large - exponent) - x;
    let rest = (power - power_head) * head + power * tail;
    exp_times(exponent, lost + rest + series(x, &SERIES), SQRT_2PI)
}

/// `gamma x` by steps of 1 into [2, 3].
fn gamma_stepped(x: f64) -> f64 {
    let mut y = x;
    let mut product = 1.0;
    while y > 3.0 {
        y -= 1.0;
        product *= y;
    }
    let mut below = 1.0;
    while y < 2.0 {
        below *= y;
        y += 1.0;
    }
    poly(y - 2.5, &GAMMA) * product / below
}

/// `gamma x` for x from -185 to -12.
fn gamma_reflected(x: f64) -> f64 {
    /// `gamma` of more than this is close to overflow.
    const HIGH: f64 = 170.0;
    let a = -x;
    let front = PI / (x * sin_pi(a));
    if a < HIGH {
        return front / gamma_stirling(a);
    }
    // gamma(a) in two parts, so only the last division leaves the normal range
    let start = a - 20.0;
    let steps = (0..20).fold(1.0, |product, k| product * (start + f64::from(k)));
    front / gamma_stirling(start) / steps
}

/// Whether `x`, below 0, is whole or infinite: `gamma` has a pole or no value there.
#[inline]
fn is_pole(x: f64) -> bool {
    fract(x) == 0.0 || x.is_infinite()
}

/// `ln(gamma x)` for x from 1/2 to 3. Has its zeros at 1 and 2 as factors, so it keeps its digits
/// near them.
fn ln_gamma_near(x: f64) -> f64 {
    if x < 1.0 {
        // ln(gamma(x + 1)) - ln x
        x * (x - 1.0) * poly(x - 0.5, &LN_GAMMA_1) - ln(x)
    } else if x < 2.0 {
        (x - 1.0) * (x - 2.0) * poly(x - 1.5, &LN_GAMMA_1)
    } else {
        (x - 1.0) * (x - 2.0) * poly(x - 2.5, &LN_GAMMA_2)
    }
}

/// `ln(gamma x)` for x from 1/2 up.
fn ln_gamma_positive(x: f64) -> f64 {
    if x <= 3.0 {
        ln_gamma_near(x)
    } else {
        let (head, tail) = ln_fine(x, 0.0);
        let rest = HALF_LN_2PI - 0.5 * head + series(x, &SERIES_LOW);
        x * (head - 1.0) + ((x - 0.5) * tail + rest)
    }
}

/// `ln(gamma x)` for x from 3 up, with the digits an `f32` needs.
#[inline]
fn ln_gamma_short(x: f64) -> f64 {
    let l = ln_short(x);
    x * (l - 1.0) + (HALF_LN_2PI - 0.5 * l + series(x, &SERIES_SHORT))
}

/// `gamma x`, which is `(x - 1)!` for whole `x`. `NaN` for negative whole numbers, `inf` from 35.05
/// up. Within 1 ulp.
///
/// ```
/// assert_eq!(mantissa::gamma(5.0), 24.0);
/// ```
#[inline]
pub fn gamma(x: f32) -> f32 {
    narrow(double::gamma(x.into()))
}

/// `(ln |gamma x|, sign of gamma x)`, the sign as 1 or -1. Within 1 ulp above 0. Below 0 it crosses
/// 0 between whole numbers, and close to those crossings digits are lost.
///
/// ```
/// let (ln, sign) = mantissa::ln_gamma(100.0);
/// assert!((ln - 359.13422).abs() < 1e-4 && sign == 1);
/// ```
#[inline]
pub fn ln_gamma(x: f32) -> (f32, i32) {
    let x = f64::from(x);
    if x > 3.0 && x < f64::INFINITY {
        return (narrow(ln_gamma_short(x)), 1);
    }
    let (ln, sign) = double::ln_gamma(x);
    (narrow(ln), sign)
}

/// `f64` versions of the functions in this file.
pub mod double {
    use super::{
        PI, STIRLING, abs, copysign, floor, fract, gamma_reflected, gamma_stepped, gamma_stirling,
        is_pole, ln, ln_gamma_positive, sin_pi,
    };

    /// `gamma x`, which is `(x - 1)!` for whole `x`. `NaN` for negative whole numbers, `inf` from
    /// 171.63 up. Within 6 ulp.
    pub fn gamma(x: f64) -> f64 {
        /// `gamma` is finite below.
        const TOP: f64 = 172.0;
        /// Below this it rounds to 0.
        const BOTTOM: f64 = -185.0;
        if x == 0.0 {
            return copysign(f64::INFINITY, x);
        }
        if x < 0.0 && is_pole(x) {
            return f64::NAN;
        }
        if x >= TOP {
            f64::INFINITY
        } else if x >= STIRLING {
            gamma_stirling(x)
        } else if x < BOTTOM {
            copysign(0.0, sin_pi(x))
        } else if x < -STIRLING {
            gamma_reflected(x)
        } else {
            gamma_stepped(x)
        }
    }

    /// `(ln |gamma x|, sign of gamma x)`, the sign as 1 or -1. Within 5 ulp above 0. Below 0 it
    /// crosses 0 between whole numbers, and close to those crossings digits are lost.
    pub fn ln_gamma(x: f64) -> (f64, i32) {
        /// Below this `gamma x` rounds to `1/x`.
        const TINY: f64 = 1e-17;
        let a = abs(x);
        if x.is_nan() {
            return (x, 1);
        }
        if a < TINY {
            return (-ln(a), if x.is_sign_negative() { -1 } else { 1 });
        }
        if a.is_infinite() || (x < 0.0 && is_pole(x)) {
            return (f64::INFINITY, 1);
        }
        if x >= 0.5 {
            return (ln_gamma_positive(x), 1);
        }
        let sign = if x < 0.0 && fract(0.5 * floor(x)) != 0.0 {
            -1
        } else {
            1
        };
        if x > -STIRLING {
            (ln(abs(gamma_stepped(x))), sign)
        } else {
            (ln(PI / (a * abs(sin_pi(a)))) - ln_gamma_positive(a), sign)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{gamma, ln_gamma};
    use crate::{double, narrow};

    fn close(got: f64, want: f64, bound: f64) -> bool {
        (got / want - 1.0).abs() < bound
    }

    #[test]
    fn whole_numbers_give_factorials() {
        let mut factorial = 1.0f64;
        for n in 1..=170 {
            let x = f64::from(n);
            assert!(close(double::gamma(x), factorial, 2e-15), "gamma({n})");
            if n <= 35 {
                assert_eq!(gamma(narrow(x)), narrow(factorial), "gamma({n})");
            }
            factorial *= x;
        }
    }

    #[test]
    fn a_step_multiplies_by_x() {
        for i in -18_000i32..17_000 {
            let x = f64::from(i) * 0.01 + 0.003;
            let (here, next) = (double::gamma(x), double::gamma(x + 1.0));
            if here.is_normal() && next.is_normal() {
                // `x` itself is rounded, which weighs more next to a pole
                assert!(close(next, x * here, 3e-14 * (1.0 + x.abs())), "gamma({x})");
            }
        }
    }

    #[test]
    fn ln_gamma_is_the_logarithm() {
        for i in -1_700i32..1_700 {
            let x = f64::from(i) * 0.1 + 0.03;
            let (ln, sign) = double::ln_gamma(x);
            let value = double::gamma(x);
            assert!(
                (ln - double::ln(value.abs())).abs() < 1e-14 * (1.0 + ln.abs()),
                "{x}"
            );
            assert_eq!(sign == -1, value < 0.0, "{x}");
            assert_eq!(ln_gamma(narrow(x)).1, sign, "{x}");
        }
    }

    /// `ln(gamma(1 + d))` starts as `-0.5772... d`, and at 2 as `0.4227... d`.
    #[test]
    fn ln_gamma_keeps_its_digits_at_its_zeros() {
        const EULER: f64 = 0.577_215_664_901_532_9;
        for d in [1e-9, -1e-9, 1e-12, -1e-12] {
            // what `d` is after the addition
            let (one, two) = (1.0 + d, 2.0 + d);
            assert!(close(double::ln_gamma(one).0, -EULER * (one - 1.0), 2e-9));
            assert!(close(
                double::ln_gamma(two).0,
                (1.0 - EULER) * (two - 2.0),
                2e-9
            ));
        }
        assert_eq!(double::ln_gamma(1.0), (0.0, 1));
        assert_eq!(double::ln_gamma(2.0), (0.0, 1));
    }

    #[test]
    fn gamma_edges() {
        assert_eq!(double::gamma(0.0), f64::INFINITY);
        assert_eq!(double::gamma(-0.0), f64::NEG_INFINITY);
        assert_eq!(double::gamma(f64::INFINITY), f64::INFINITY);
        assert_eq!(double::gamma(200.0), f64::INFINITY);
        assert_eq!(double::gamma(-200.5).abs(), 0.0);
        for x in [-1.0, -30.0, -1e300, f64::NEG_INFINITY, f64::NAN] {
            assert!(double::gamma(x).is_nan(), "{x}");
        }
    }

    #[test]
    fn ln_gamma_edges() {
        assert_eq!(double::ln_gamma(0.0), (f64::INFINITY, 1));
        assert_eq!(double::ln_gamma(-0.0), (f64::INFINITY, -1));
        assert_eq!(double::ln_gamma(-3.0), (f64::INFINITY, 1));
        assert_eq!(double::ln_gamma(f64::NEG_INFINITY).0, f64::INFINITY);
        assert_eq!(ln_gamma(f32::INFINITY).0, f32::INFINITY);
        assert_eq!(double::ln_gamma(1e306).0, f64::INFINITY);
        assert!(double::ln_gamma(f64::NAN).0.is_nan());
    }
}
