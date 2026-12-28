//! The `f64` functions over a whole slice, in place. As [`crate::slice`], which has them for `f32`.
//!
//! ```
//! let mut xs = [0.0, 1.0, 2.0];
//! mantissa::double::slice::exp2(&mut xs);
//! assert_eq!(xs, [1.0, 2.0, 4.0]);
//! ```

use super::{map, map_blocks, over_slices};
use crate::double as one;
use crate::exp::{expm1_mid, is_expm1_mid};
use crate::hyp::{is_sinh64_mid, sinh64_mid, tanh64_long};
use crate::trig::{cos64_fast, is_fast64, sin64_fast};

/// `fast` where every angle is small enough for it.
#[inline(always)]
fn map_near(xs: &mut [f64], fast: impl Fn(f64) -> f64, one: fn(f64) -> f64) {
    map_blocks(xs, is_fast64, fast, one);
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
    exp: map;
    /// `2` raised to each value.
    exp2: map;
    /// `e^x - 1` of each value.
    exp_m1: map_expm1(expm1_mid);
    /// Natural logarithm of each value.
    ln: map;
    /// `ln(1 + x)` of each value.
    ln_1p: map;
    /// Base-2 logarithm of each value.
    log2: map;
    /// Cube root of each value.
    cbrt: map;
    /// Arc tangent of each value.
    atan: map;
    /// Hyperbolic sine of each value.
    sinh: map_sinh(sinh64_mid);
    /// Hyperbolic cosine of each value.
    cosh: map;
    /// Hyperbolic tangent of each value.
    tanh: map_long(tanh64_long);
    /// Sine of each value, in radians.
    sin: map_near(sin64_fast);
    /// Cosine of each value, in radians.
    cos: map_near(cos64_fast);
}
