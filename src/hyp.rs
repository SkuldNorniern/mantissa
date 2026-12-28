//! Hyperbolic functions, built from the exponential and logarithm kernels in `exp.rs`. Each
//! uses the form that stays accurate near zero (`expm1`, `ln_1p`) and avoids overflow for large
//! arguments.

use core::f64::consts::LN_2;

use super::{narrow, pick, poly};
use crate::exp::double::{exp, exp_m1, ln, ln_1p};
use crate::exp::{
    MANTISSA_BITS, exp64_near, expm1_long, expm1_mid, expm1_short, ln1p_short, settle,
};
use crate::round::double::copysign;
use crate::round::sqrt64;

/// Below this, `sinh x` and `tanh x` round to `x`, and `cosh x` to 1.
const TINY: f64 = 3.725290298461914e-9;
/// Above this, `tanh x` rounds to 1 and `sinh x` is `e^x / 2` to f64 precision.
const TANH_SATURATE: f64 = 22.0;
/// Above this, the asinh and acosh formulas reduce to `ln(2x)`.
const LARGE: f64 = 268_435_456.0;

#[inline]
fn with_sign(y: f64, x: f64) -> f64 {
    if x.is_sign_negative() { -y } else { y }
}

#[inline]
fn sinh64(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        return f64::NAN;
    }
    let y = if a < TINY {
        a
    } else if a > TANH_SATURATE {
        0.5 * exp(a)
    } else {
        let t = exp_m1(a);
        0.5 * (t + t / (t + 1.0))
    };
    with_sign(y, x)
}

/// `sinh64` for |x| up to `TANH_SATURATE`, without a branch.
#[inline]
pub(crate) fn sinh64_mid(x: f64) -> f64 {
    let a = x.abs();
    copysign(pick(sinh_from(expm1_mid(a)), a, a < TINY), x)
}

/// Whether `sinh64_mid` takes `x`.
#[inline]
pub(crate) fn is_sinh64_mid(x: f64) -> bool {
    x.abs() <= TANH_SATURATE
}

/// `tanh64` without a branch.
#[inline]
pub(crate) fn tanh64_long(x: f64) -> f64 {
    let a = x.abs();
    let top = if a > TANH_SATURATE { TANH_SATURATE } else { a };
    copysign(pick(tanh_from(expm1_mid(2.0 * top)), a, a < TINY), x)
}

/// `cosh64` where `is_exp64_near`, without a branch.
#[inline]
pub(crate) fn cosh64_near(x: f64) -> f64 {
    let a = x.abs();
    let t = exp64_near(a);
    pick(0.5 * (t + 1.0 / t), 1.0, a < TINY)
}

#[inline]
fn cosh64(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        return f64::NAN;
    }
    if a < TINY {
        return 1.0;
    }
    let t = exp(a);
    0.5 * (t + 1.0 / t)
}

#[inline]
fn tanh64(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        return f64::NAN;
    }
    let y = if a < TINY {
        a
    } else if a > TANH_SATURATE {
        1.0
    } else {
        let t = exp_m1(2.0 * a);
        t / (t + 2.0)
    };
    with_sign(y, x)
}

#[inline]
fn asinh64(x: f64) -> f64 {
    let a = x.abs();
    if a.is_nan() {
        return x;
    }
    let y = if a >= LARGE {
        ln(a) + LN_2
    } else if a > 2.0 {
        ln(2.0 * a + 1.0 / (sqrt64(a * a + 1.0) + a))
    } else {
        let t = a * a / (1.0 + sqrt64(1.0 + a * a));
        ln_1p(a + t)
    };
    with_sign(y, x)
}

#[inline]
fn acosh64(x: f64) -> f64 {
    if x.is_nan() || x < 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x >= LARGE {
        return ln(x) + LN_2;
    }
    if x > 2.0 {
        return ln(2.0 * x - 1.0 / (x + sqrt64(x * x - 1.0)));
    }
    let t = x - 1.0;
    ln_1p(t + sqrt64(2.0 * t + t * t))
}

/// Inverse hyperbolic tangent, with one division. `(1 + a) / (1 - a) = 2^k (1 + s) / (1 - s)`, so
/// `atanh a = k ln2 / 2 + atanh s`, with |s| below 0.2.
#[inline]
fn atanh64(x: f64) -> f64 {
    /// Put on the difference in bits, it gives `k` with the least |s|.
    const ROUND: u64 = 0x0008_00c9_a92f_bc80;
    /// `P` in `atanh s = s + s^3 P(s^2)` for |s| <= 0.2, relative error 2^-62.7.
    const FIT: [f64; 8] = [
        0.333333333333333,
        0.2000000000002773,
        0.14285714278058698,
        0.11111112132192298,
        0.090908338824588,
        0.07695525595535292,
        0.0658730341077128,
        0.06918150487567666,
    ];
    const ONE: u64 = 1.0f64.to_bits();
    let a = x.abs();
    if a.is_nan() || a >= 1.0 {
        return if a == 1.0 {
            copysign(f64::INFINITY, x)
        } else {
            f64::NAN
        };
    }
    let (up, down) = (1.0 + a, 1.0 - a);
    let steps = (up.to_bits() - down.to_bits() + ROUND) & !((1 << MANTISSA_BITS) - 1);
    let power = f64::from_bits(ONE + steps);
    let down = power * down;
    // with no step the difference is exact
    let s = pick(up - down, 2.0 * a, steps == 0) / (up + down);
    let z = s * s;
    let k = f64::from(u16::try_from(steps >> MANTISSA_BITS).unwrap_or(0));
    copysign(k * (0.5 * LN_2) + (s + s * z * poly(z, &FIT)), x)
}

/// `sinh a` from `t = e^a - 1`.
#[inline]
fn sinh_from(t: f64) -> f64 {
    0.5 * (t + t / (t + 1.0))
}

/// `cosh a` from `t = e^a - 1`.
#[inline]
fn cosh_from(t: f64) -> f64 {
    let t = 1.0 + t;
    0.5 * (t + 1.0 / t)
}

/// `tanh a` from `t = e^(2a) - 1`.
#[inline]
fn tanh_from(t: f64) -> f64 {
    t / (t + 2.0)
}

/// Past 10 `tanh` rounds to 1.
#[inline]
fn most_10(a: f64) -> f64 {
    if a > 10.0 { 10.0 } else { a }
}

#[inline]
fn sinh_long(a: f64) -> f32 {
    narrow(sinh_from(expm1_long(a)))
}

#[inline]
fn cosh_long(a: f64) -> f32 {
    narrow(cosh_from(expm1_long(a)))
}

#[inline]
fn tanh_long(a: f64) -> f32 {
    narrow(tanh_from(expm1_long(2.0 * most_10(a))))
}

/// As `exp::long`.
pub(crate) mod long {
    use crate::{copysign, narrow};

    #[inline]
    pub(crate) fn sinh(x: f64) -> f32 {
        copysign(super::sinh_long(x.abs()), narrow(x))
    }

    #[inline]
    pub(crate) fn cosh(x: f64) -> f32 {
        super::cosh_long(x.abs())
    }

    #[inline]
    pub(crate) fn tanh(x: f64) -> f32 {
        copysign(super::tanh_long(x.abs()), narrow(x))
    }
}

/// Hyperbolic sine. Within 1 ulp of `f32::sinh` (tested against `std`). `inf` for large `x`.
///
/// ```
/// assert_eq!(mantissa::sinh(0.0), 0.0);
/// assert!((mantissa::sinh(1.0) - 1.1752012).abs() < 1e-6);
/// ```
#[inline]
pub fn sinh(x: f32) -> f32 {
    let a = f64::from(super::abs(x));
    super::copysign(settle(sinh_from(expm1_short(a)), a, sinh_long), x)
}

/// Hyperbolic cosine. Within 1 ulp of `f32::cosh` (tested against `std`).
#[inline]
pub fn cosh(x: f32) -> f32 {
    let a = f64::from(super::abs(x));
    settle(cosh_from(expm1_short(a)), a, cosh_long)
}

/// Hyperbolic tangent. Within 1 ulp of `f32::tanh` (tested against `std`).
#[inline]
pub fn tanh(x: f32) -> f32 {
    let a = f64::from(super::abs(x));
    super::copysign(
        settle(tanh_from(expm1_short(2.0 * most_10(a))), a, tanh_long),
        x,
    )
}

/// Inverse hyperbolic sine. Within 2 ulp of `f32::asinh` (tested against `std`).
#[inline]
pub fn asinh(x: f32) -> f32 {
    let x = f64::from(x);
    let a = x.abs();
    if !a.is_finite() {
        return narrow(x);
    }
    // the squares fit
    let y = ln1p_short(a + a * a / (1.0 + sqrt64(1.0 + a * a)));
    narrow(copysign(y, x))
}

/// Inverse hyperbolic cosine. NaN below 1. Within 2 ulp of `f32::acosh` (tested against `std`).
#[inline]
pub fn acosh(x: f32) -> f32 {
    let t = f64::from(x) - 1.0;
    if t.is_nan() || t < 0.0 {
        return f32::NAN;
    }
    narrow(ln1p_short(t + sqrt64(2.0 * t + t * t)))
}

/// Inverse hyperbolic tangent. `NaN` outside [-1, 1], `inf` at +-1. Within 1 ulp of `f64::atanh`
/// rounded to `f32` for |x| < 0.99 (tested). Near 1 it is correctly rounded, where `f32::atanh`
/// can be off by 24 ulp.
#[inline]
pub fn atanh(x: f32) -> f32 {
    narrow(atanh64(f64::from(x)))
}

/// `f64` versions of the functions in this file.
pub mod double {
    /// Hyperbolic sine. Within 4 ulp of `f64::sinh` (tested against `std`).
    #[inline]
    pub fn sinh(x: f64) -> f64 {
        super::sinh64(x)
    }

    /// Hyperbolic cosine. Within 4 ulp of `f64::cosh` (tested against `std`).
    #[inline]
    pub fn cosh(x: f64) -> f64 {
        super::cosh64(x)
    }

    /// Hyperbolic tangent. Within 4 ulp of `f64::tanh` (tested against `std`).
    #[inline]
    pub fn tanh(x: f64) -> f64 {
        super::tanh64(x)
    }

    /// Inverse hyperbolic sine. Within 4 ulp of `f64::asinh` (tested against `std`).
    #[inline]
    pub fn asinh(x: f64) -> f64 {
        super::asinh64(x)
    }

    /// Inverse hyperbolic cosine. NaN below 1. Within 4 ulp of `f64::acosh` (tested).
    #[inline]
    pub fn acosh(x: f64) -> f64 {
        super::acosh64(x)
    }

    /// Inverse hyperbolic tangent. NaN outside [-1, 1]. Within 32 ulp of `f64::atanh`
    /// for |x| < 0.99 (tested).
    #[inline]
    pub fn atanh(x: f64) -> f64 {
        super::atanh64(x)
    }
}
