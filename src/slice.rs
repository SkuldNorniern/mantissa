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

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod cpu;

use crate::exp::long as exp_long;
use crate::hyp::long as hyp_long;
use crate::trig::{cos_fast, is_fast, sin_fast};

#[inline(always)]
fn map(xs: &mut [f32], one: impl Fn(f32) -> f32) {
    for x in xs {
        *x = one(*x);
    }
}

/// `long` on every value, it gives the same bits as the function for one number.
#[inline(always)]
fn map_long(xs: &mut [f32], long: impl Fn(f64) -> f32, _one: fn(f32) -> f32) {
    map(xs, |x| long(f64::from(x)));
}

/// `fast` on blocks where every value is in its range, `one` on the others.
#[inline(always)]
fn map_blocks(xs: &mut [f32], fast: impl Fn(f32) -> f32, one: fn(f32) -> f32) {
    for block in xs.chunks_mut(64) {
        // no early exit, so this vectorizes too
        if block.iter().fold(true, |all, &x| all & is_fast(x)) {
            map(block, &fast);
        } else {
            map(block, one);
        }
    }
}

/// One public function per line, its loop built once for each level. `sin: map_blocks(sin_fast)`
/// runs `map_blocks(xs, sin_fast, sin)`.
macro_rules! over_slices {
    ($($(#[$doc:meta])* $name:ident: $map:ident $(($($fast:tt)+))?;)*) => {$(
        $(#[$doc])*
        pub fn $name(xs: &mut [f32]) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            levels::$name(cpu::level(), xs);
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            loops::$name(xs);
        }
    )*
        mod loops {
            use super::{cos_fast, exp_long, hyp_long, map, map_blocks, map_long, sin_fast};
            $(#[inline(always)]
            pub(super) fn $name(xs: &mut [f32]) {
                $map(xs, $($($fast)+,)? crate::$name);
            })*
        }
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        mod levels {
            use super::{cpu::Level, loops};
            $(#[allow(unsafe_code)]
            pub(super) fn $name(level: Level, xs: &mut [f32]) {
                #[target_feature(enable = "avx")]
                fn avx(xs: &mut [f32]) {
                    loops::$name(xs);
                }
                #[target_feature(enable = "avx2")]
                fn avx2(xs: &mut [f32]) {
                    loops::$name(xs);
                }
                #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
                fn avx512(xs: &mut [f32]) {
                    loops::$name(xs);
                }
                // SAFETY: a level is only given where the CPU and the system have it.
                unsafe {
                    match level {
                        Level::Build => loops::$name(xs),
                        Level::Avx => avx(xs),
                        Level::Avx2 => avx2(xs),
                        Level::Avx512 => avx512(xs),
                    }
                }
            })*
        }
        #[cfg(test)]
        const ALL: &[(&str, fn(&mut [f32]), fn(f32) -> f32)] =
            &[$((stringify!($name), $name, crate::$name)),*];
        #[cfg(all(test, any(target_arch = "x86", target_arch = "x86_64")))]
        const ALL_LEVELS: &[(&str, fn(cpu::Level, &mut [f32]), fn(f32) -> f32)] =
            &[$((stringify!($name), levels::$name, crate::$name)),*];
    };
}

over_slices! {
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
    cbrt: map;
    /// Arc tangent of each value.
    atan: map;
    /// Hyperbolic sine of each value.
    sinh: map_long(hyp_long::sinh);
    /// Hyperbolic cosine of each value.
    cosh: map_long(hyp_long::cosh);
    /// Hyperbolic tangent of each value.
    tanh: map_long(hyp_long::tanh);
    /// Error function of each value.
    erf: map;
    /// `1 - erf(x)` of each value.
    erfc: map;
    /// Sine of each value, in radians.
    sin: map_blocks(sin_fast);
    /// Cosine of each value, in radians.
    cos: map_blocks(cos_fast);
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::ALL;
    use crate::tests::Lcg;
    use std::vec::Vec;

    /// Any bits, then a stretch of everyday numbers. Not a whole number of vectors.
    fn inputs() -> Vec<f32> {
        let mut rng = Lcg::new(73);
        let any = (0..20_003).map(|_| rng.finite()).collect::<Vec<_>>();
        let edges = [
            0.0,
            -0.0,
            1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-45,
        ];
        let near = (0..20_003).map(|_| rng.range(-9.0, 9.0));
        any.into_iter().chain(edges).chain(near).collect()
    }

    fn check(name: &str, run: impl Fn(&mut [f32]), one: fn(f32) -> f32) {
        let inputs = inputs();
        let mut out = inputs.clone();
        run(&mut out);
        for (x, got) in inputs.into_iter().zip(out) {
            let want = one(x);
            let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
            assert!(same, "{name}({x:e}): {got:e} in a slice, {want:e} alone");
        }
    }

    #[test]
    fn a_slice_gets_the_same_bits() {
        for &(name, run, one) in ALL {
            check(name, run, one);
            run(&mut []);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn every_level_gets_the_same_bits() {
        super::cpu::each_level(|level| {
            for &(name, run, one) in super::ALL_LEVELS {
                check(name, |xs| run(level, xs), one);
            }
        });
    }
}
