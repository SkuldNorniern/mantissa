//! The `f64` functions over a whole slice, in place. As [`crate::slice`], which has them for `f32`.
//!
//! ```
//! let mut xs = [0.0, 1.0, 2.0];
//! mantissa::double::slice::exp2(&mut xs);
//! assert_eq!(xs, [1.0, 2.0, 4.0]);
//! ```

use super::{map, map_blocks, over_slices};
use crate::double as one;
use crate::exp::{
    cbrt64_near, exp2_64_near, exp64_near, expm1_mid, is_cbrt64_near, is_exp2_64_near,
    is_exp64_near, is_expm1_mid, is_ln1p_near, is_normal_positive, ln1p_64_near, ln64_near,
    log2_64_near,
};
use crate::hyp::{cosh64_near, is_sinh64_mid, sinh64_mid, tanh64};
use crate::trig::long::atan64;
use crate::trig::{cos64_fast, is_fast64, sin64_fast};

/// `fast` where every angle is small enough for it.
#[inline(always)]
fn map_near(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_fast64, fast, one);
}

#[inline(always)]
fn map_exp(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_exp64_near, fast, one);
}

#[inline(always)]
fn map_exp2(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_exp2_64_near, fast, one);
}

#[inline(always)]
fn map_cbrt(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_cbrt64_near, fast, one);
}

#[inline(always)]
fn map_log(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_normal_positive, fast, one);
}

#[inline(always)]
fn map_ln1p(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_ln1p_near, fast, one);
}

#[inline(always)]
fn map_expm1(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_expm1_mid, fast, one);
}

#[inline(always)]
fn map_sinh(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_sinh64_mid, fast, one);
}

/// `long` on every value, it gives the same bits as the function for one number.
#[inline(always)]
fn map_long(xs: &mut [f64], long: impl Fn(f64) -> f64, _one: fn(f64) -> f64) {
    map(xs, long);
}

over_slices! {
    f64;
    /// Square root of each value.
    sqrt: map;
    /// Each value rounded down.
    floor: map;
    /// Each value rounded up.
    ceil: map;
    /// Each value rounded to the nearest whole number, halves away from zero.
    round: map;
    /// Each value without its fraction.
    trunc: map;
    /// `e` raised to each value.
    exp: map_exp(exp64_near);
    /// `2` raised to each value.
    exp2: map_exp2(exp2_64_near);
    /// `e^x - 1` of each value.
    exp_m1: map_expm1(expm1_mid);
    /// Natural logarithm of each value.
    ln: map_log(ln64_near);
    /// `ln(1 + x)` of each value.
    ln_1p: map_ln1p(ln1p_64_near);
    /// Base-2 logarithm of each value.
    log2: map_log(log2_64_near);
    /// Cube root of each value.
    cbrt: map_cbrt(cbrt64_near);
    /// Arc tangent of each value.
    atan: map_long(atan64);
    /// Hyperbolic sine of each value.
    sinh: map_sinh(sinh64_mid);
    /// Hyperbolic cosine of each value.
    cosh: map_exp(cosh64_near);
    /// Hyperbolic tangent of each value.
    tanh: map_long(tanh64);
    /// Sine of each value, in radians.
    sin: map_near(sin64_fast);
    /// Cosine of each value, in radians.
    cos: map_near(cos64_fast);
}
