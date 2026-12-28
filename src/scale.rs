//! Powers of two put in and taken out, exact but for results below the normal range.

use super::narrow;

/// `x * 2^n`, rounded once.
///
/// ```
/// assert_eq!(mantissa::ldexp(1.5, 4), 24.0);
/// ```
#[inline]
pub fn ldexp(x: f32, n: i32) -> f32 {
    // past 300 every `f32` is at 0 or `inf`, and in `f64` nothing rounds before `narrow`
    narrow(double::ldexp(x.into(), n.clamp(-300, 300)))
}

/// Splits `x` into `(m, n)` with `x = m * 2^n` and |m| in [0.5, 1). Zero, infinity and `NaN` come
/// back as they are, with 0.
///
/// ```
/// assert_eq!(mantissa::frexp(24.0), (0.75, 5));
/// ```
#[inline]
pub fn frexp(x: f32) -> (f32, i32) {
    let (m, n) = double::frexp(x.into());
    (narrow(m), n)
}

/// `f64` versions of the functions in this file.
pub mod double {
    const MANTISSA_BITS: u32 = 52;
    const EXPONENT_MASK: u64 = 0x7ff;
    const TWO_54: f64 = 18_014_398_509_481_984.0;

    /// `2^n` for n in [-1022, 1023].
    #[allow(clippy::cast_sign_loss)] // not negative in that range
    #[inline]
    fn pow2(n: i32) -> f64 {
        f64::from_bits(((n + 1023) as u64) << MANTISSA_BITS)
    }

    /// `x * 2^n`, rounded once.
    #[inline]
    pub fn ldexp(x: f64, n: i32) -> f64 {
        /// A step down leaves 53 bits of room above the subnormals, so only the last one rounds.
        const DOWN: i32 = -969;
        let (mut x, mut n) = (x, n);
        for _ in 0..2 {
            if n > 1023 {
                x *= pow2(1023);
                n -= 1023;
            } else if n < -1022 {
                x *= pow2(DOWN);
                n -= DOWN;
            }
        }
        x * pow2(n.clamp(-1022, 1023))
    }

    /// Splits `x` into `(m, n)` with `x = m * 2^n` and |m| in [0.5, 1). Zero, infinity and `NaN`
    /// come back as they are, with 0.
    #[inline]
    pub fn frexp(x: f64) -> (f64, i32) {
        if x == 0.0 || !x.is_finite() {
            return (x, 0);
        }
        let (x, extra) = if x.is_subnormal() {
            (x * TWO_54, -54)
        } else {
            (x, 0)
        };
        let bits = x.to_bits();
        let biased = ((bits >> MANTISSA_BITS) & EXPONENT_MASK) as i32;
        let m = (bits & !(EXPONENT_MASK << MANTISSA_BITS)) | (1022 << MANTISSA_BITS);
        (f64::from_bits(m), biased - 1022 + extra)
    }
}

#[cfg(test)]
mod tests {
    use super::{double, frexp, ldexp};
    use crate::tests::Lcg;

    #[test]
    fn frexp_and_ldexp_undo_each_other() {
        let mut rng = Lcg::new(71);
        for x in (0..200_000)
            .map(|_| rng.finite64())
            .chain([5e-324, -5e-324, f64::MAX, 1.0])
        {
            let (m, n) = double::frexp(x);
            assert!((0.5..1.0).contains(&m.abs()), "{x:e}: {m}");
            assert_eq!(double::ldexp(m, n).to_bits(), x.to_bits(), "{x:e}");
        }
        for x in (0..200_000).map(|_| rng.finite()).chain([1e-45, f32::MAX]) {
            let (m, n) = frexp(x);
            assert_eq!(ldexp(m, n).to_bits(), x.to_bits(), "{x:e}");
        }
        for x in [0.0, -0.0, f64::INFINITY] {
            assert_eq!(double::frexp(x), (x, 0));
        }
    }

    #[test]
    fn ldexp_rounds_once() {
        // 1.5 units and a bit: a second rounding would go up to 2 from the tie
        let x = f64::from_bits((1.5f64).to_bits() - 1);
        assert_eq!(double::ldexp(x, -1074), 5e-324);
        assert_eq!(double::ldexp(1.5, -1074), 1e-323);
        assert_eq!(double::ldexp(1.0, i32::MIN), 0.0);
        assert_eq!(double::ldexp(1.0, i32::MAX), f64::INFINITY);
        assert_eq!(double::ldexp(5e-324, 2097), f64::from_bits(2046 << 52));
        assert_eq!(ldexp(1.0, i32::MIN), 0.0);
        assert_eq!(ldexp(1e-45, 276), 2f32.powi(127));
    }
}
