//! Exponential, logarithm and the functions built on them. Kernels run in `f64`; the `f32`
//! functions round once to `f32`.
//!
//! The `f32` kernels use a short polynomial, error below 2^-43, the `f64` ones a longer one, below
//! 2^-55. All are Remez fits done in 80-digit arithmetic. The `f32` ones do not branch on the
//! input, so a loop over a slice vectorizes. One `f32` at a time goes through `table.rs`.
//!
//! `LN2_HI` is ln 2 cut to 32 significant bits, so `k * LN2_HI` is exact for |k| < 2^21, and
//! `LN2_LO` is the remainder.

use core::f64::consts::{LN_2, LOG2_10, LOG2_E, LOG10_2, LOG10_E};

use super::table::{
    EXP_FIT, EXP_FIT_SHORT, LOG_FIT, LOG_FIT_SHORT, cbrt_table, exp_fine, exp2_table, exp2m1_table,
    ln_fine, log2_table, rounds_clearly,
};
use super::{high, narrow, pick, poly};

pub(crate) const LN2_HI: f64 = 0.6931471803691238;
pub(crate) const LN2_LO: f64 = 1.9082149292705877e-10;
/// 1.5 * 2^52: `(x + MAGIC) - MAGIC` rounds `x` to the nearest integer while |x| < 2^51, and the
/// low bits of `x + MAGIC` are that integer.
pub(crate) const MAGIC: f64 = 6_755_399_441_055_744.0;
const TWO_52: f64 = 4_503_599_627_370_496.0;
const TWO_54: f64 = 18_014_398_509_481_984.0;
pub(crate) const MANTISSA_BITS: u32 = 52;
const EXPONENT_BIAS: u64 = 1023;
/// Bits of sqrt(1/2), where `split` cuts the significand range.
const SQRT_HALF_BITS: u64 = 0x3fe6_a09e_667f_3bcd;

/// `Q` in `2^f = 1 + f Q(f)` on [-1/2, 1/2], relative error of `2^f - 1` 2^-43.5.
const EXP32: [f64; 9] = [
    0.6931471805599377,
    0.24022650695814085,
    0.0555041086657343,
    0.009618129159051619,
    0.0013333557983896999,
    0.00015403456133162452,
    1.5252811900419009e-05,
    1.3255160724556539e-06,
    1.0178087174648749e-07,
];
/// `P` in `e^r = 1 + r + r^2 P(r)` on [-ln2/2, ln2/2], relative error of `e^r - 1` 2^-55.6.
const EXP64: [f64; 10] = [
    0.5000000000000006,
    0.16666666666666588,
    0.04166666666657682,
    0.008333333333389512,
    0.001388888893154154,
    0.00019841269719053124,
    2.480150530433882e-05,
    2.755740754249504e-06,
    2.7626024911728263e-07,
    2.5053760769514735e-08,
];
/// `Q` in `2 atanh(s) = s Q(s^2)` for |s| <= (sqrt2 - 1) / (sqrt2 + 1), relative error 2^-45.
const LOG32: [f64; 6] = [
    1.9999999999999467,
    0.6666666667965137,
    0.39999994872197303,
    0.2857216801604653,
    0.22174177229677156,
    0.19609084018850423,
];
/// `P` in `atanh(s) = s + s^3 P(s^2)` on the same range, relative error 2^-59.5.
pub(crate) const LOG64: [f64; 7] = [
    0.3333333333333367,
    0.19999999999707346,
    0.14285714371192554,
    0.11111099286675989,
    0.09091782160408457,
    0.07657025311745462,
    0.07397974739240729,
];

/// `x` limited to `[lo, hi]`, `NaN` for `NaN`.
#[inline]
pub(crate) fn limit(x: f64, lo: f64, hi: f64) -> f64 {
    let x = if x < lo { lo } else { x };
    if x > hi { hi } else { x }
}

/// `2^k` for `shifted = k + MAGIC`, k in [-1022, 1023].
#[inline]
fn pow2(shifted: f64) -> f64 {
    f64::from_bits(shifted.to_bits().wrapping_add(EXPONENT_BIAS) << MANTISSA_BITS)
}

/// `v * 2^k` for k in [-2044, 2046], of which only the low 12 bits count. The factor is split in two, so each
/// is a normal power of two and the only rounding is in the last product.
#[inline]
pub(crate) fn scale(v: f64, k: u64) -> f64 {
    const TOP: u64 = 2 * EXPONENT_BIAS;
    let biased = k.wrapping_add(TOP) & 0xfff;
    let half = biased >> 1;
    v * f64::from_bits(half << MANTISSA_BITS) * f64::from_bits((biased - half) << MANTISSA_BITS)
}

/// Splits `x = k ln2 + r` with |r| <= ln2/2. Returns `(k + MAGIC, r)`.
#[inline]
fn reduce(x: f64) -> (f64, f64) {
    let shifted = x * LOG2_E + MAGIC;
    let k = shifted - MAGIC;
    (shifted, (x - k * LN2_HI) - k * LN2_LO)
}

/// `e^r - 1` for |r| <= ln2/2.
#[inline]
fn expm1_near(r: f64) -> f64 {
    r + r * r * poly(r, &EXP64)
}

/// `2^x` with the digits an `f32` needs, for |x| <= 1000.
#[inline]
pub(crate) fn exp2_short(x: f64) -> f64 {
    let (shifted, f) = reduce2(x);
    (1.0 + f * poly(f, &EXP32)) * pow2(shifted)
}

/// `2^x` for an `f32` result: past the limits it rounds to `inf` or 0.
#[inline]
fn exp2_narrow(x: f64) -> f32 {
    narrow(exp2_short(limit(x, -151.0, 128.0)))
}

/// `exp2_narrow` for one number.
#[inline]
fn exp2_single(x: f64) -> f32 {
    /// The two forms are off by less than 2^-41 together, this is 2^-40 or more.
    const MARGIN: u64 = 1 << 13;
    /// Below -126 the result is subnormal and rounds elsewhere.
    const NORMAL: f64 = 125.0;
    if x.abs() < NORMAL {
        let y = exp2_table(x, &EXP_FIT_SHORT);
        if rounds_clearly(y, MARGIN) {
            return narrow(y);
        }
    }
    exp2_rare(x)
}

#[cold]
fn exp2_rare(x: f64) -> f32 {
    exp2_narrow(x)
}

/// `e^x` for |x| up to 708.
#[inline]
pub(crate) fn exp64_near(x: f64) -> f64 {
    let (shifted, r) = reduce(x);
    (1.0 + expm1_near(r)) * pow2(shifted)
}

/// Whether `exp64_near` takes `x`: its result and the power of two in it are normal.
#[inline]
pub(crate) fn is_exp64_near(x: f64) -> bool {
    x.abs() <= 708.0
}

/// `e^x` in `f64`.
#[inline]
fn exp64(x: f64) -> f64 {
    if is_exp64_near(x) {
        return exp64_near(x);
    }
    let (shifted, r) = reduce(limit(x, -746.0, 710.0));
    scale(1.0 + expm1_near(r), shifted.to_bits())
}

/// `e^(x + tail) * factor` in `f64`, for a `tail` far below `x`. A result below the normal range
/// is rounded once.
#[inline]
pub(crate) fn exp_times(x: f64, tail: f64, factor: f64) -> f64 {
    let (shifted, r) = reduce(x);
    scale(factor + factor * expm1_near(r + tail), shifted.to_bits())
}

/// Splits `x = k + f` with |f| <= 1/2, exact. Returns `(k + MAGIC, f)`.
#[inline]
fn reduce2(x: f64) -> (f64, f64) {
    let shifted = x + MAGIC;
    (shifted, x - (shifted - MAGIC))
}

/// `2^x` for |x| up to 1022.
#[inline]
pub(crate) fn exp2_64_near(x: f64) -> f64 {
    let (shifted, f) = reduce2(x);
    (1.0 + expm1_near(f * LN_2)) * pow2(shifted)
}

/// Whether `exp2_64_near` takes `x`.
#[inline]
pub(crate) fn is_exp2_64_near(x: f64) -> bool {
    x.abs() <= 1022.0
}

/// `2^x` in `f64`.
#[inline]
fn exp2_64(x: f64) -> f64 {
    if is_exp2_64_near(x) {
        return exp2_64_near(x);
    }
    let (shifted, f) = reduce2(limit(x, -1076.0, 1024.0));
    scale(1.0 + expm1_near(f * LN_2), shifted.to_bits())
}

/// `10^x` in `f64`.
#[inline]
fn exp10_64(x: f64) -> f64 {
    /// ln 10 cut to 26 bits, and the rest.
    const LN10_HI: f64 = 2.3025850653648376;
    const LN10_LO: f64 = 2.7629208037533617e-08;
    let x = limit(x, -330.0, 310.0);
    let head = high(x);
    exp_fine(head * LN10_HI, (x - head) * LN10_HI + x * LN10_LO)
}

/// `e^x - 1` for one `f32`, else as `expm1_long`. Off by less than 2^-41.
#[inline]
pub(crate) fn expm1_short(x: f64) -> f64 {
    exp2m1_table(limit(x * LOG2_E, -60.0, 130.0), &EXP_FIT)
}

/// `e^x - 1` for the `f32` functions. Far out it is -1, or too large for an `f32`.
#[inline]
pub(crate) fn expm1_long(x: f64) -> f64 {
    let (shifted, f) = reduce2(limit(x * LOG2_E, -60.0, 130.0));
    let p = pow2(shifted);
    p * (f * poly(f, &EXP32)) + (p - 1.0)
}

/// `e^x - 1` in `f64`. The sign of zero is kept.
#[inline]
fn expm1_64(x: f64) -> f64 {
    if x > EXPM1_TOP {
        exp64(x)
    } else {
        expm1_mid(x)
    }
}

/// Above this `e^x - 1` rounds as `e^x`.
const EXPM1_TOP: f64 = 50.0;

/// `e^x - 1` for x up to `EXPM1_TOP`, without a branch.
#[inline]
pub(crate) fn expm1_mid(x: f64) -> f64 {
    // below -50 it is -1
    let (shifted, r) = reduce(limit(x, -50.0, EXPM1_TOP));
    let p = pow2(shifted);
    super::round::double::copysign(p * expm1_near(r) + (p - 1.0), x)
}

/// Whether `expm1_mid` takes `x`.
#[inline]
pub(crate) fn is_expm1_mid(x: f64) -> bool {
    x <= EXPM1_TOP
}

/// Splits a normal positive `x = 2^k m`, with m from the number whose bits are `start` to twice
/// that. Returns `(k, m)`.
#[inline]
pub(crate) fn split_from(x: f64, start: u64) -> (f64, f64) {
    let bits = x.to_bits();
    let above = bits
        .wrapping_sub(start)
        .wrapping_add(EXPONENT_BIAS << MANTISSA_BITS);
    let biased = above >> MANTISSA_BITS;
    let m = f64::from_bits(bits.wrapping_sub(biased.wrapping_sub(EXPONENT_BIAS) << MANTISSA_BITS));
    // `biased` below 2^52 sits in the significand of 2^52 as is
    let k = f64::from_bits(TWO_52.to_bits() | biased) - (TWO_52 + 1023.0);
    (k, m)
}

/// Splits a normal positive `x = 2^k (1 + f)` with 1 + f in [sqrt(1/2), sqrt2). Returns `(k, f)`.
#[inline]
pub(crate) fn split(x: f64) -> (f64, f64) {
    let (k, m) = split_from(x, SQRT_HALF_BITS);
    (k, m - 1.0)
}

/// `ln(1 + f)` for `f` from `split`, for the `f32` functions.
#[inline]
fn ln1p_near(f: f64) -> f64 {
    let s = f / (2.0 + f);
    s * poly(s * s, &LOG32)
}

/// What `ln(1 + f)` is below `f`.
#[inline]
fn ln1p_gap(f: f64) -> f64 {
    let s = f / (2.0 + f);
    let z = s * s;
    s * (f - 2.0 * z * poly(z, &LOG64))
}

/// `log2 x` of a widened positive finite `f32`. Exact for powers of two.
#[inline]
fn log2_near(x: f64) -> f64 {
    let (k, f) = split(x);
    k + ln1p_near(f) * LOG2_E
}

/// `log` where `x` is a positive finite number, else `-inf` at 0, `NaN` below and `inf` at `inf`.
/// Picked by masks, so a loop vectorizes.
#[inline]
fn log_or_edge(x: f64, log: f64) -> f64 {
    let log = pick(log, x, x == f64::INFINITY);
    let log = pick(log, f64::NEG_INFINITY, x == 0.0);
    pick(f64::NAN, log, x >= 0.0)
}

#[inline]
pub(crate) fn is_positive_finite(x: f64) -> bool {
    // one comparison: numbers below 0 have the top bit, and 0 wraps to the end
    x.to_bits().wrapping_sub(1) < f64::INFINITY.to_bits() - 1
}

/// `ln x` of a widened `f32`, never subnormal in `f64`. No branch, for loops.
#[inline]
fn ln_long(x: f64) -> f64 {
    let (k, f) = split(x);
    log_or_edge(x, k * LN_2 + ln1p_near(f))
}

/// `ln x` for the `f32` functions, with more digits than an `f32`.
#[inline]
pub(crate) fn ln_short(x: f64) -> f64 {
    if is_positive_finite(x) {
        log2_table(x, &LOG_FIT) * LN_2
    } else {
        log_or_edge(x, x)
    }
}

/// From here up `1 + x` is exact in `f64` for an `f32` `x`, below it `ln(1 + x)` rounds to `x`.
const TINY: f64 = 1.0 / 536_870_912.0;

/// Rounds `y`, which is off by less than 2^-39, or takes `long(x)` where that may round elsewhere.
#[inline]
pub(crate) fn settle(y: f64, x: f64, long: fn(f64) -> f32) -> f32 {
    /// 2^-38 or more.
    const MARGIN: u64 = 1 << 15;
    /// Smaller results round at another place.
    const NORMAL: f64 = 1.2e-38;
    if rounds_clearly(y, MARGIN) && y.abs() > NORMAL {
        narrow(y)
    } else {
        rare(x, long)
    }
}

/// `log2 x * unit` for one widened `f32`, `long` where the table does not settle it.
#[inline]
fn log_single(x: f64, unit: f64, long: fn(f64) -> f32) -> f32 {
    /// The two forms are off by less than 2^-36 together, this is 2^-35 or more.
    const MARGIN: u64 = 1 << 18;
    if is_positive_finite(x) {
        let y = log2_table(x, &LOG_FIT_SHORT) * unit;
        if rounds_clearly(y, MARGIN) {
            return narrow(y);
        }
    }
    rare(x, long)
}

#[cold]
fn rare(x: f64, long: fn(f64) -> f32) -> f32 {
    long(x)
}

/// Positive finite `x` as a normal number and the power of two taken out of it.
#[inline]
pub(crate) fn normalize(x: f64) -> (f64, f64) {
    if x < f64::MIN_POSITIVE {
        (x * TWO_54, -54.0)
    } else {
        (x, 0.0)
    }
}

/// `k ln2 + ln(1 + f)`.
#[inline]
fn ln_sum(k: f64, f: f64) -> f64 {
    k * LN2_HI + (f - (ln1p_gap(f) - k * LN2_LO))
}

/// `ln x` where `is_normal_positive`.
#[inline]
pub(crate) fn ln64_near(x: f64) -> f64 {
    let (k, f) = split(x);
    ln_sum(k, f)
}

/// `log2 x` where `is_normal_positive`.
#[inline]
pub(crate) fn log2_64_near(x: f64) -> f64 {
    let (k, f) = split(x);
    k + (f - ln1p_gap(f)) * LOG2_E
}

#[inline]
pub(crate) fn is_normal_positive(x: f64) -> bool {
    (f64::MIN_POSITIVE..f64::INFINITY).contains(&x)
}

/// `ln(1 + x)` where `is_ln1p_near`.
#[inline]
pub(crate) fn ln1p_64_near(x: f64) -> f64 {
    let u = 1.0 + x;
    pick(ln64_near(u) + (x - (u - 1.0)) / u, x, u == 1.0)
}

#[inline]
pub(crate) fn is_ln1p_near(x: f64) -> bool {
    (x > -1.0) & (x < f64::INFINITY)
}

/// `ln x` in `f64`.
#[inline]
fn ln64(x: f64) -> f64 {
    if !is_positive_finite(x) {
        return log_or_edge(x, x);
    }
    let (x, extra) = normalize(x);
    let (k, f) = split(x);
    ln_sum(k + extra, f)
}

/// `log2 x` in `f64`. Exact for powers of two.
#[inline]
fn log2_64(x: f64) -> f64 {
    if !is_positive_finite(x) {
        return log_or_edge(x, x);
    }
    let (x, extra) = normalize(x);
    let (k, f) = split(x);
    (k + extra) + (f - ln1p_gap(f)) * LOG2_E
}

/// `log10 x` in `f64`, from `ln x` in two parts. Exact for powers of ten.
#[inline]
fn log10_64(x: f64) -> f64 {
    /// log10 e cut to 26 bits, and the rest.
    const LOG10_E_HI: f64 = 0.4342944771051407;
    const LOG10_E_LO: f64 = 4.798111141615973e-09;
    if !is_positive_finite(x) {
        return log_or_edge(x, x);
    }
    let (x, extra) = normalize(x);
    let (head, tail) = ln_fine(x, extra);
    head * LOG10_E_HI + (head * LOG10_E_LO + tail * LOG10_E)
}

/// `ln x / ln base`, each in two parts.
#[inline]
fn log_base(x: f64, base: f64) -> f64 {
    if !is_positive_finite(x) || !is_positive_finite(base) || base == 1.0 {
        return ln64(x) / ln64(base);
    }
    let ((x, x_out), (base, base_out)) = (normalize(x), normalize(base));
    let (top, top_tail) = ln_fine(x, x_out);
    let (under, under_tail) = ln_fine(base, base_out);
    let whole = under + under_tail;
    let q = (top + top_tail) / whole;
    // what `q` misses, the products of the upper halves are exact
    let head = high(q);
    let rest = (top - head * under) - (q - head) * under;
    q + (rest + (top_tail - q * under_tail)) / whole
}

/// `ln(1 + x)`. Rounds `1 + x` once and corrects by the rounding error, so tiny `x` keeps its
/// digits. `ln` is only given normal positive numbers.
#[inline]
fn ln1p_by(x: f64, ln: fn(f64) -> f64) -> f64 {
    let u = 1.0 + x;
    if u == 1.0 {
        return x;
    }
    if !is_positive_finite(u) {
        return log_or_edge(u, u);
    }
    ln(u) + (x - (u - 1.0)) / u
}

/// `ln(1 + x)` for the `f32` functions, `x` with more digits than an `f32`.
#[inline]
pub(crate) fn ln1p_short(x: f64) -> f64 {
    ln1p_by(x, ln_short)
}

#[inline]
fn ln1p_64(x: f64) -> f64 {
    ln1p_by(x, ln64)
}

/// Cube root of a normal positive `a`, relative error 2^-44. A third of the exponent and
/// significand bits is within 3.2%, and each Halley step cubes the error.
#[inline]
fn cbrt_normal(a: f64) -> f64 {
    const THIRD_BIAS: u64 = 715_093_535;
    /// 2^33 / 3 rounded up. The product and shift is `/ 3` for 32 bits, and vectorizes on NEON too.
    const THIRD: u64 = 0xaaaa_aaab;
    let third = ((a.to_bits() >> 32) * THIRD) >> 33;
    let mut y = f64::from_bits((third + THIRD_BIAS) << 32);
    for _ in 0..2 {
        let cube = y * y * y;
        y *= (cube + 2.0 * a) / (2.0 * cube + a);
    }
    y
}

/// Cube root where `is_cbrt64_near`: one more Newton step.
#[inline]
pub(crate) fn cbrt64_near(x: f64) -> f64 {
    let a = x.abs();
    let y = cbrt_normal(a);
    super::round::double::copysign(y + (a / (y * y) - y) / 3.0, x)
}

/// Whether `cbrt64_near` takes `x`: the cubes in it need room on both ends.
#[inline]
pub(crate) fn is_cbrt64_near(x: f64) -> bool {
    let a = x.abs();
    // both are looked at, so a loop vectorizes
    (a > 1e-290) & (a < 1e290)
}

/// Cube root in `f64`.
#[inline]
fn cbrt64(x: f64) -> f64 {
    /// 2^18, the cube root of 2^54.
    const TWO_18: f64 = 262_144.0;
    if is_cbrt64_near(x) {
        cbrt64_near(x)
    } else if x == 0.0 || !x.is_finite() {
        x
    } else if x.abs() < 1.0 {
        cbrt64_near(x * TWO_54) / TWO_18
    } else {
        cbrt64_near(x / TWO_54) * TWO_18
    }
}

/// The forms without a table, for loops. They take a widened `f32` and give the same bits as the
/// function for one number.
pub(crate) mod long {
    use super::{LOG2_10, LOG2_E, LOG10_E};
    use super::{
        cbrt_normal, exp2_narrow, expm1_long, ln_long, log_or_edge, log2_near, narrow, pick,
    };
    use crate::copysign;

    #[inline]
    pub(crate) fn cbrt(x: f64) -> f32 {
        let a = x.abs();
        let keeps = x == 0.0 || !x.is_finite();
        copysign(narrow(pick(cbrt_normal(a), a, keeps)), narrow(x))
    }

    #[inline]
    pub(crate) fn exp(x: f64) -> f32 {
        exp2_narrow(x * LOG2_E)
    }

    #[inline]
    pub(crate) fn exp2(x: f64) -> f32 {
        exp2_narrow(x)
    }

    #[inline]
    pub(crate) fn exp10(x: f64) -> f32 {
        exp2_narrow(x * LOG2_10)
    }

    #[inline]
    pub(crate) fn ln(x: f64) -> f32 {
        narrow(ln_long(x))
    }

    #[inline]
    pub(crate) fn exp_m1(x: f64) -> f32 {
        copysign(narrow(expm1_long(x)), narrow(x))
    }

    #[inline]
    pub(crate) fn ln_1p(x: f64) -> f32 {
        narrow(pick(ln_long(1.0 + x), x, x.abs() < super::TINY))
    }

    #[inline]
    pub(crate) fn log2(x: f64) -> f32 {
        narrow(log_or_edge(x, log2_near(x)))
    }

    #[inline]
    pub(crate) fn log10(x: f64) -> f32 {
        narrow(ln_long(x) * LOG10_E)
    }
}

/// `e` raised to `x`. Within 1 ulp of `f32::exp` on every finite input (tested against `std`).
/// `inf` or `0` past the `f32` range.
///
/// ```
/// assert_eq!(mantissa::exp(0.0), 1.0);
/// assert!((mantissa::exp(1.0) - core::f32::consts::E).abs() < 1e-6);
/// ```
#[inline]
pub fn exp(x: f32) -> f32 {
    exp2_single(f64::from(x) * LOG2_E)
}

/// `2` raised to `x`. Within 1 ulp of `f32::exp2` (tested against `std`).
#[inline]
pub fn exp2(x: f32) -> f32 {
    exp2_single(f64::from(x))
}

/// `10` raised to `x`. Within 1 ulp.
///
/// ```
/// assert_eq!(mantissa::exp10(3.0), 1000.0);
/// ```
#[inline]
pub fn exp10(x: f32) -> f32 {
    exp2_single(f64::from(x) * LOG2_10)
}

/// `e^x - 1`, accurate for small `x`. Within 2 ulp of `f32::exp_m1` (tested against `std`).
#[inline]
pub fn exp_m1(x: f32) -> f32 {
    let wide = f64::from(x);
    super::copysign(settle(expm1_short(wide), wide, long::exp_m1), x)
}

/// Natural logarithm. Within 1 ulp of `f32::ln` (tested against `std`). `NaN` below 0, `-inf` at 0.
///
/// ```
/// assert_eq!(mantissa::ln(1.0), 0.0);
/// assert!((mantissa::ln(10.0) - 2.3025851).abs() < 1e-6);
/// ```
#[inline]
pub fn ln(x: f32) -> f32 {
    log_single(f64::from(x), LN_2, long::ln)
}

/// `ln(1 + x)`, accurate for small `x`. Within 1 ulp of `f32::ln_1p` (tested against `std`).
#[inline]
pub fn ln_1p(x: f32) -> f32 {
    let wide = f64::from(x);
    if wide.abs() < TINY {
        return x;
    }
    settle(ln_short(1.0 + wide), wide, long::ln_1p)
}

/// Logarithm in base `base`, as `ln(x) / ln(base)`. Within 2 ulp of `f32::log` (tested).
#[inline]
pub fn log(x: f32, base: f32) -> f32 {
    narrow(ln_short(f64::from(x)) / ln_short(f64::from(base)))
}

/// Base-2 logarithm. Within 1 ulp of `f32::log2` (tested against `std`).
#[inline]
pub fn log2(x: f32) -> f32 {
    log_single(f64::from(x), 1.0, long::log2)
}

/// Base-10 logarithm. Within 1 ulp of `f32::log10` (tested against `std`).
#[inline]
pub fn log10(x: f32) -> f32 {
    log_single(f64::from(x), LOG10_2, long::log10)
}

/// Cube root. Within 1 ulp.
#[inline]
pub fn cbrt(x: f32) -> f32 {
    let a = f64::from(super::abs(x));
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    super::copysign(settle(cbrt_table(a), a, long::cbrt), x)
}

/// `f64` versions of the functions in this file.
pub mod double {
    use super::{
        cbrt64, exp2_64, exp10_64, exp64, expm1_64, ln1p_64, ln64, log_base, log2_64, log10_64,
    };

    /// `e` raised to `x`. Within 4 ulp of `f64::exp` (tested against `std`).
    #[inline]
    pub fn exp(x: f64) -> f64 {
        exp64(x)
    }

    /// `2` raised to `x`. Within 4 ulp of `f64::exp2` (tested against `std`).
    #[inline]
    pub fn exp2(x: f64) -> f64 {
        exp2_64(x)
    }

    /// `10` raised to `x`. Within 2 ulp.
    #[inline]
    pub fn exp10(x: f64) -> f64 {
        exp10_64(x)
    }

    /// `e^x - 1`, accurate for small `x`. Within 4 ulp of `f64::exp_m1` (tested against `std`).
    #[inline]
    pub fn exp_m1(x: f64) -> f64 {
        expm1_64(x)
    }

    /// Natural logarithm. Within 4 ulp of `f64::ln` (tested against `std`).
    #[inline]
    pub fn ln(x: f64) -> f64 {
        ln64(x)
    }

    /// `ln(1 + x)`, accurate for small `x`. Within 4 ulp of `f64::ln_1p` (tested against `std`).
    #[inline]
    pub fn ln_1p(x: f64) -> f64 {
        ln1p_64(x)
    }

    /// Logarithm in base `base`, whole where `x` is a whole power of it that `f64` holds. Within
    /// 8 ulp of `f64::log` (tested), which is off by more than this one.
    #[inline]
    pub fn log(x: f64, base: f64) -> f64 {
        log_base(x, base)
    }

    /// Base-2 logarithm. Within 4 ulp of `f64::log2` (tested against `std`).
    #[inline]
    pub fn log2(x: f64) -> f64 {
        log2_64(x)
    }

    /// Base-10 logarithm. Exact for powers of ten, else within 2 ulp of `f64::log10` (tested against
    /// `std`).
    #[inline]
    pub fn log10(x: f64) -> f64 {
        log10_64(x)
    }

    /// Cube root. Within 4 ulp of `f64::cbrt` (tested against `std`).
    #[inline]
    pub fn cbrt(x: f64) -> f64 {
        cbrt64(x)
    }
}
