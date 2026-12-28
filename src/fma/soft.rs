//! The fused operation from plain float and integer ones.

use crate::narrow;

const MANTISSA_BITS: u32 = 52;
const IMPLICIT_BIT: u64 = 1 << MANTISSA_BITS;
const SIGN: u64 = 1 << 63;

/// `x + y` as the rounded sum and its error, exact while nothing overflows.
#[inline]
fn two_sum(x: f64, y: f64) -> (f64, f64) {
    let sum = x + y;
    let from_y = sum - x;
    (sum, (x - (sum - from_y)) + (y - from_y))
}

/// `x * y` as the rounded product and its error, for a product away from the ends of the range.
#[inline]
fn two_product(x: f64, y: f64) -> (f64, f64) {
    /// 2^27 + 1: splits a number into halves of 26 bits, by Veltkamp's method.
    const SPLITTER: f64 = 134_217_729.0;
    let split = |v: f64| {
        let wide = SPLITTER * v;
        let high = wide - (wide - v);
        (high, v - high)
    };
    let product = x * y;
    let ((xh, xl), (yh, yl)) = (split(x), split(y));
    (product, ((xh * yh - product) + xh * yl + xl * yh) + xl * yl)
}

/// `x + y` rounded to odd: an inexact sum takes the neighbor whose last bit is set. Rounding that
/// again to at least two bits less gives what one rounding of the exact sum would.
#[inline]
fn sum_to_odd(x: f64, y: f64) -> f64 {
    let (sum, error) = two_sum(x, y);
    let bits = sum.to_bits();
    // `NaN` errors, from an infinite sum, stay out
    if error.abs() > 0.0 && bits & 1 == 0 {
        let away = (error > 0.0) == (sum > 0.0);
        f64::from_bits(if away { bits + 1 } else { bits - 1 })
    } else {
        sum
    }
}

#[inline]
pub(super) fn fused32(a: f32, b: f32, c: f32) -> f32 {
    // the product of two `f32` is exact in `f64`
    narrow(sum_to_odd(f64::from(a) * f64::from(b), f64::from(c)))
}

/// Whether the magnitude of `x` is in `[2^low, 2^high)`.
#[inline]
fn within(x: f64, low: u64, high: u64) -> bool {
    let exponent = (x.to_bits() & !SIGN) >> MANTISSA_BITS;
    exponent.wrapping_sub(1023u64.wrapping_add(low)) < high.wrapping_sub(low)
}

#[inline]
pub(super) fn fused64(a: f64, b: f64, c: f64) -> f64 {
    const LOW: u64 = 0u64.wrapping_sub(400);
    const LOWEST: u64 = 0u64.wrapping_sub(900);
    if within(a, LOW, 400) && within(b, LOW, 400) && within(c, LOWEST, 1000) {
        // nothing here over- or underflows, so every error term is exact
        let (product, low) = two_product(a, b);
        let (tail, tail_error) = two_sum(c, low);
        let (head, head_error) = two_sum(product, tail);
        head + sum_to_odd(tail_error, head_error)
    } else {
        fused_wide(a, b, c)
    }
}

/// A nonzero finite number as `significand * 2^exponent`, the significand's top bit at 52.
fn parts(x: f64) -> (u64, i32) {
    let magnitude = x.to_bits() & !SIGN;
    let biased = (magnitude >> MANTISSA_BITS) as i32;
    if biased == 0 {
        let shift = magnitude.leading_zeros() - 11;
        (magnitude << shift, -1074 - shift as i32)
    } else {
        (
            (magnitude & (IMPLICIT_BIT - 1)) | IMPLICIT_BIT,
            biased - 1075,
        )
    }
}

/// `v` shifted right, with the last bit set when any bit fell off.
fn shift_sticky(v: u128, by: u32) -> u128 {
    if by == 0 {
        v
    } else if by >= 128 {
        u128::from(v != 0)
    } else {
        (v >> by) | u128::from(v << (128 - by) != 0)
    }
}

/// `v * 2^exponent`, rounded to nearest, ties to even. The last bit of `v` may be sticky.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // both fit after the shift
fn round_to_f64(v: u128, exponent: i32) -> f64 {
    let top = 127 - v.leading_zeros() as i32;
    // the unit in the last place, no smaller than a subnormal's
    let unit = (top + exponent - 52).max(-1074);
    if unit > 971 {
        return f64::INFINITY;
    }
    // two bits below the unit: half, and sticky
    let drop = unit - 2 - exponent;
    let kept = if drop >= 0 {
        shift_sticky(v, drop.unsigned_abs())
    } else {
        v << drop.unsigned_abs()
    } as u64;
    let up = u64::from(kept & 3 > 2 || kept & 7 == 6);
    // a carry out of the significand goes on into the exponent, also up to infinity
    let significand = (kept >> 2) + up;
    f64::from_bits((((unit + 1074) as u64) << MANTISSA_BITS) + significand)
}

/// The operation in integers, for any input.
fn fused_wide(a: f64, b: f64, c: f64) -> f64 {
    let zero = a == 0.0 || b == 0.0;
    if zero || !(a.is_finite() && b.is_finite() && c.is_finite()) {
        // an infinite or zero product is exact, and a finite one must not overflow into `c`
        return if c.is_infinite() && a.is_finite() && b.is_finite() {
            c
        } else {
            a * b + c
        };
    }
    let ((ma, ea), (mb, eb)) = (parts(a), parts(b));
    let negative = a.is_sign_negative() != b.is_sign_negative();
    // 106 bits, moved up to leave the top two for the carry
    let product = (u128::from(ma) * u128::from(mb)) << 20;
    let exponent = ea + eb - 20;
    let sign = |v: f64, minus: bool| if minus { -v } else { v };
    if c == 0.0 {
        return sign(round_to_f64(product, exponent), negative);
    }
    let (mc, ec) = parts(c);
    let addend = u128::from(mc) << 73;
    let addend_exponent = ec - 73;
    let common = exponent.max(addend_exponent);
    let product = shift_sticky(product, common.abs_diff(exponent));
    let addend = shift_sticky(addend, common.abs_diff(addend_exponent));
    if negative == c.is_sign_negative() {
        return sign(round_to_f64(product + addend, common), negative);
    }
    if product == addend {
        return 0.0;
    }
    let flipped = addend > product;
    sign(
        round_to_f64(product.abs_diff(addend), common),
        negative != flipped,
    )
}
