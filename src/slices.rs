//! Loops over slices. Each is built once for every x86 level in `cpu`, and the best one the CPU has
//! is run. Builds without SSE2 are soft-float or x87, and get the plain loops only.

#[cfg(all(
    any(target_arch = "x86", target_arch = "x86_64"),
    target_feature = "sse2"
))]
mod cpu;
pub mod double;
pub mod single;

#[inline(always)]
fn map<T: Copy>(xs: &mut [T], one: impl Fn(T) -> T) {
    for x in xs {
        *x = one(*x);
    }
}

/// `fast` on blocks where every value `fits` it, `one` on the others.
#[inline(always)]
fn map_blocks<T: Copy>(
    xs: &mut [T],
    fits: impl Fn(T) -> bool,
    fast: impl Fn(T) -> T,
    one: fn(T) -> T,
) {
    for block in xs.chunks_mut(64) {
        // no early exit, so this vectorizes too
        if block.iter().fold(true, |all, &x| all & fits(x)) {
            map(block, &fast);
        } else {
            map(block, one);
        }
    }
}

/// One public function per line, for slices of the given type. `sin: near(sin_fast)` runs
/// `near(xs, sin_fast, sin)`. The module needs `one`, where the functions for one number are.
macro_rules! over_slices {
    ($num:ty; $($(#[$doc:meta])* $name:ident: $map:ident $(($($fast:tt)+))?;)*) => {$(
        $(#[$doc])*
        pub fn $name(xs: &mut [$num]) {
            #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
            levels::$name(super::cpu::level(), xs);
            #[cfg(not(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2")))]
            loops::$name(xs);
        }
    )*
        mod loops {
            $(#[inline(always)]
            pub(super) fn $name(xs: &mut [$num]) {
                super::$map(xs, $(super::$($fast)+,)? super::one::$name);
            })*
        }
        #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
        mod levels {
            use super::{super::cpu::Level, loops};
            $(#[allow(unsafe_code)]
            pub(super) fn $name(level: Level, xs: &mut [$num]) {
                #[target_feature(enable = "avx")]
                fn avx(xs: &mut [$num]) {
                    loops::$name(xs);
                }
                #[target_feature(enable = "avx2")]
                fn avx2(xs: &mut [$num]) {
                    loops::$name(xs);
                }
                #[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
                fn avx512(xs: &mut [$num]) {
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
        /// Runs every function on `inputs`, and on x86 on every level, against one call each.
        #[cfg(test)]
        pub(super) fn check_all(inputs: &[$num]) {
            let check = |name: &str, run: &dyn Fn(&mut [$num]), one: fn($num) -> $num| {
                let mut out = inputs.to_vec();
                run(&mut out);
                for (&x, got) in inputs.iter().zip(out) {
                    let want = one(x);
                    let same = got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan());
                    assert!(same, "{name}({x:e}): {got:e} in a slice, {want:e} alone");
                }
                run(&mut []);
            };
            $(check(stringify!($name), &$name, one::$name);
            #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), target_feature = "sse2"))]
            super::cpu::each_level(|level| {
                check(stringify!($name), &|xs| levels::$name(level, xs), one::$name);
            });)*
        }
    };
}
use over_slices;

#[cfg(test)]
mod tests {
    extern crate std;

    use crate::narrow;
    use crate::tests::Lcg;
    use std::vec::Vec;

    const EDGES: [f64; 8] = [
        0.0,
        -0.0,
        1.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        5e-324,
        1.4e-45,
    ];

    // any bits, then a stretch of everyday numbers, not a whole number of vectors
    #[test]
    fn f32_slices_get_the_same_bits() {
        let mut rng = Lcg::new(73);
        let any = (0..20_003).map(|_| rng.finite()).collect::<Vec<_>>();
        let near = (0..20_003).map(|_| rng.range(-9.0, 9.0));
        let edges = EDGES.map(narrow);
        super::single::check_all(&any.into_iter().chain(edges).chain(near).collect::<Vec<_>>());
    }

    #[test]
    fn f64_slices_get_the_same_bits() {
        let mut rng = Lcg::new(79);
        let any = (0..20_003).map(|_| rng.finite64()).collect::<Vec<_>>();
        let near = (0..20_003).map(|_| rng.range64(-9.0, 9.0));
        super::double::check_all(&any.into_iter().chain(EDGES).chain(near).collect::<Vec<_>>());
    }
}
