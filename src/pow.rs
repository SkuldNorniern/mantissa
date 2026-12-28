//! `x` to the power `y`, as `2^(y log2 x)`.
//!
//! Both use the tables, as the shortest chain wins here. The `f64` one carries the logarithm in two
//! parts, as any error in it is multiplied by `y ln x`.

use super::exp::{is_positive_finite, limit, normalize};
use super::table::{EXP_FIT, LOG_FIT, exp_fine, exp2_table, ln_fine, log2_table};
use super::{high, narrow};

/// `x^y` for a positive finite `x`, for an `f32` result.
#[inline]
fn pow_short(x: f64, y: f64) -> f32 {
    let t = limit(y * log2_table(x, &LOG_FIT), -151.0, 128.0);
    narrow(exp2_table(t, &EXP_FIT))
}

/// `x^y` for positive finite `x` and finite `y`.
#[inline]
fn pow_positive(x: f64, y: f64) -> f64 {
    /// Past this `e^t` is `inf` or 0.
    const LIMIT: f64 = 750.0;
    let (x, extra) = normalize(x);
    let (head, tail) = ln_fine(x, extra);
    let rough = y * head;
    if rough > LIMIT {
        return f64::INFINITY;
    }
    if rough < -LIMIT {
        return 0.0;
    }
    let y_head = high(y);
    exp_fine(y_head * head, (y - y_head) * head + y * tail)
}

/// `x^y` where `x` is zero, negative or infinite, or either is infinite or `NaN`. `magnitude` is
/// `x^y` for a positive finite `x` and finite `y`.
#[allow(clippy::cast_possible_truncation)]
fn pow_edge(x: f64, y: f64, magnitude: fn(f64, f64) -> f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    let y_is_int = super::round::double::trunc(y) == y;
    if x < 0.0 && x.is_finite() && !y_is_int {
        return f64::NAN;
    }
    let odd = y_is_int && y.abs() < 9_007_199_254_740_992.0 && (y as i64) & 1 == 1;
    let ax = x.abs();
    let value = if ax == 1.0 {
        1.0
    } else if ax == 0.0 || ax.is_infinite() || y.is_infinite() {
        if (ax > 1.0) == (y > 0.0) {
            f64::INFINITY
        } else {
            0.0
        }
    } else {
        magnitude(ax, y)
    };
    if x.is_sign_negative() && odd {
        -value
    } else {
        value
    }
}

#[inline]
fn powf64(x: f64, y: f64) -> f64 {
    if is_positive_finite(x) && y.is_finite() {
        pow_positive(x, y)
    } else {
        pow_edge(x, y, pow_positive)
    }
}

/// `x` raised to `y`. NaN for a negative `x` with a non-integer `y`. Within 2 ulp of `f32::powf`
/// on finite operands (tested against `std`).
///
/// ```
/// assert_eq!(mantissa::powf(-2.0, 3.0), -8.0);
/// assert!((mantissa::powf(2.0, 0.5) - 2f32.sqrt()).abs() < 1e-6);
/// assert!(mantissa::powf(-8.0, 0.5).is_nan());
/// ```
#[inline]
pub fn powf(x: f32, y: f32) -> f32 {
    let (x, y) = (f64::from(x), f64::from(y));
    if is_positive_finite(x) && y.is_finite() {
        pow_short(x, y)
    } else {
        narrow(pow_edge(x, y, |x, y| f64::from(pow_short(x, y))))
    }
}

/// `f64` version of the function in this file.
pub mod double {
    use super::powf64;

    /// `x` raised to `y`. Within 2 ulp of `f64::powf` (tested against `std`).
    #[inline]
    pub fn powf(x: f64, y: f64) -> f64 {
        powf64(x, y)
    }
}
