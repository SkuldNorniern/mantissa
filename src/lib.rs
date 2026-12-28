//! Float math from `core` alone. No platform math library is called, so results are the same
//! with and without `std` and on every target.
//!
//! The `f32` functions are at the crate root. The `f64` functions are in [`double`]. Transcendental
//! functions evaluate in `f64` and round once to `f32`. [`mod@slice`] and
//! [`mod@double::slice`] run them over many numbers with the vector instructions the CPU has.
//!
//! [`sqrt`] and [`double::sqrt`] use the hardware instruction where the target has one. Both are
//! correctly rounded.
//!
//! ```
//! assert_eq!(mantissa::sqrt(16.0), 4.0);
//! assert_eq!(mantissa::hypot(3.0, 4.0), 5.0);
//! assert!((mantissa::sin(0.5) - 0.5f32.sin()).abs() < 1e-6);
//! ```

#![no_std]
#![deny(unsafe_code)]

mod erf;
mod exp;
mod fma;
mod gamma;
mod hyp;
mod pow;
mod rem;
mod round;
mod scale;
mod slices;
mod table;
mod trig;

#[cfg(test)]
mod tests;

pub use erf::{erf, erfc};
pub use exp::{cbrt, exp, exp_m1, exp2, exp10, ln, ln_1p, log, log2, log10};
pub use fma::mul_add;
pub use gamma::{gamma, ln_gamma};
pub use hyp::{acosh, asinh, atanh, cosh, sinh, tanh};
pub use pow::powf;
pub use round::{
    abs, ceil, copysign, div_euclid, floor, fract, hypot, powi, rem_euclid, round, round_ties_even,
    signum, sqrt, trunc,
};
pub use scale::{frexp, ldexp};
pub use slices::single as slice;
pub use trig::{acos, asin, atan, atan2, cos, sin, sin_cos, tan};

#[cfg(test)]
use round::{sqrt_soft, sqrt64_soft};

/// `f64` versions of every function at the crate root, with the same names.
///
/// ```
/// use mantissa::double;
///
/// assert_eq!(double::floor(-1.5), -2.0);
/// assert!((double::exp(1.0) - core::f64::consts::E).abs() < 1e-14);
/// ```
pub mod double {
    pub use crate::erf::double::{erf, erfc};
    pub use crate::exp::double::{cbrt, exp, exp_m1, exp2, exp10, ln, ln_1p, log, log2, log10};
    pub use crate::fma::double::mul_add;
    pub use crate::gamma::double::{gamma, ln_gamma};
    pub use crate::hyp::double::{acosh, asinh, atanh, cosh, sinh, tanh};
    pub use crate::pow::double::powf;
    pub use crate::round::double::{
        abs, ceil, copysign, div_euclid, floor, fract, hypot, powi, rem_euclid, round,
        round_ties_even, signum, sqrt, trunc,
    };
    pub use crate::scale::double::{frexp, ldexp};
    pub use crate::slices::double as slice;
    pub use crate::trig::double::{acos, asin, atan, atan2, cos, sin, sin_cos, tan};
}

/// Rounds an `f64` to the nearest `f32`.
#[allow(clippy::cast_possible_truncation)]
#[inline]
fn narrow(x: f64) -> f32 {
    x as f32
}

/// `x` cut to 26 significant bits: the product of two such numbers is exact.
#[inline]
fn high(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !((1 << 27) - 1))
}

/// Chooses `b` when `use_b`, else `a`, without a branch: which one is as good as random.
#[inline]
fn pick(a: f64, b: f64, use_b: bool) -> f64 {
    // written with xor: an and-or mask is turned back into a branch
    let (a, b) = (a.to_bits(), b.to_bits());
    f64::from_bits(a ^ ((a ^ b) & 0u64.wrapping_sub(u64::from(use_b))))
}

/// Evaluates `c[0] + c[1] u + ... + c[N-1] u^(N-1)` by Estrin's scheme: pairs are combined with
/// powers `u, u^2, u^4, ...`, so the dependency chain is about log2(N) multiplies long.
#[inline]
fn poly<const N: usize>(u: f64, c: &[f64; N]) -> f64 {
    let mut v = *c;
    let mut n = N;
    let mut p = u;
    while n > 1 {
        let half = n.div_ceil(2);
        for i in 0..half {
            v[i] = if 2 * i + 1 < n {
                v[2 * i] + p * v[2 * i + 1]
            } else {
                v[2 * i]
            };
        }
        n = half;
        p *= p;
    }
    v[0]
}
