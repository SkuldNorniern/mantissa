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

use crate::trig::{cos_fast, is_fast, sin_fast};

#[inline(always)]
fn map(xs: &mut [f32], one: impl Fn(f32) -> f32) {
    for x in xs {
        *x = one(*x);
    }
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
    ($($(#[$doc:meta])* $name:ident: $map:ident $(($fast:ident))?;)*) => {$(
        $(#[$doc])*
        pub fn $name(xs: &mut [f32]) {
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            levels::$name(cpu::level(), xs);
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            loops::$name(xs);
        }
    )*
        mod loops {
            use super::{cos_fast, map, map_blocks, sin_fast};
            $(#[inline(always)]
            pub(super) fn $name(xs: &mut [f32]) {
                $map(xs, $($fast,)? crate::$name);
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
    exp: map;
    /// `2` raised to each value.
    exp2: map;
    /// `10` raised to each value.
    exp10: map;
    /// `e^x - 1` of each value.
    exp_m1: map;
    /// Natural logarithm of each value.
    ln: map;
    /// `ln(1 + x)` of each value.
    ln_1p: map;
    /// Base-2 logarithm of each value.
    log2: map;
    /// Base-10 logarithm of each value.
    log10: map;
    /// Cube root of each value.
    cbrt: map;
    /// Arc tangent of each value.
    atan: map;
    /// Hyperbolic sine of each value.
    sinh: map;
    /// Hyperbolic cosine of each value.
    cosh: map;
    /// Hyperbolic tangent of each value.
    tanh: map;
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
