//! The `f32` functions over a whole slice, in place.
//!
//! On x86 the CPU is asked once which vector instructions it has, and AVX, AVX2 or AVX-512 is used,
//! also when the build is for older ones. ARM64 always has NEON. Elsewhere it is what the build
//! allows. Every value gets the same bits as from the function for one number.
//!
//! ```
//! let mut xs = [0.0, 1.0, 2.0];
//! mantissa::slice::exp2(&mut xs);
//! assert_eq!(xs, [1.0, 2.0, 4.0]);
//! ```

use super::{map, map_blocks, over_slices};
use crate as one;
use crate::erf::long as erf_long;
use crate::exp::long as exp_long;
use crate::hyp::long as hyp_long;
use crate::trig::long as trig_long;
use crate::trig::{cos_fast, is_fast, sin_fast};

/// `long` on every value, it gives the same bits as the function for one number.
#[inline(always)]
fn map_long(xs: &mut [f32], long: impl Fn(f64) -> f32, _one: fn(f32) -> f32) {
    map(xs, |x| long(f64::from(x)));
}

/// `fast` where every angle is small enough for it.
#[inline(always)]
fn map_near(xs: &mut [f32], fast: impl Fn(f32) -> f32, one: fn(f32) -> f32) {
    map_blocks(xs, is_fast, fast, one);
}

over_slices! {
    f32;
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
    exp: map_long(exp_long::exp);
    /// `2` raised to each value.
    exp2: map_long(exp_long::exp2);
    /// `10` raised to each value.
    exp10: map_long(exp_long::exp10);
    /// `e^x - 1` of each value.
    exp_m1: map_long(exp_long::exp_m1);
    /// Natural logarithm of each value.
    ln: map_long(exp_long::ln);
    /// `ln(1 + x)` of each value.
    ln_1p: map_long(exp_long::ln_1p);
    /// Base-2 logarithm of each value.
    log2: map_long(exp_long::log2);
    /// Base-10 logarithm of each value.
    log10: map_long(exp_long::log10);
    /// Cube root of each value.
    cbrt: map_long(exp_long::cbrt);
    /// Arc tangent of each value.
    atan: map_long(trig_long::atan);
    /// Hyperbolic sine of each value.
    sinh: map_long(hyp_long::sinh);
    /// Hyperbolic cosine of each value.
    cosh: map_long(hyp_long::cosh);
    /// Hyperbolic tangent of each value.
    tanh: map_long(hyp_long::tanh);
    /// Error function of each value.
    erf: map_long(erf_long::erf);
    /// `1 - erf(x)` of each value.
    erfc: map_long(erf_long::erfc);
    /// Sine of each value, in radians.
    sin: map_near(sin_fast);
    /// Cosine of each value, in radians.
    cos: map_near(cos_fast);
}
