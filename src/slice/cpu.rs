//! Which vector instructions this x86 has. `std` has a check for that, `core` does not.

use core::sync::atomic::{AtomicU8, Ordering};

#[cfg(target_arch = "x86")]
use core::arch::x86::{__cpuid, __cpuid_count, _xgetbv};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__cpuid, __cpuid_count, _xgetbv};

/// Each level has all of those before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Level {
    /// What the build is for, SSE2 on most.
    Build = 1,
    Avx = 2,
    Avx2 = 3,
    Avx512 = 4,
}

/// The level found, 0 before the first look.
static FOUND: AtomicU8 = AtomicU8::new(0);

#[inline]
pub(super) fn level() -> Level {
    match FOUND.load(Ordering::Relaxed) {
        4 => Level::Avx512,
        3 => Level::Avx2,
        2 => Level::Avx,
        1 => Level::Build,
        _ => look(),
    }
}

#[cold]
fn look() -> Level {
    let found = detect();
    // two threads may both look, and find the same
    FOUND.store(found as u8, Ordering::Relaxed);
    found
}

/// Which registers the system saves on a thread switch.
#[target_feature(enable = "xsave")]
#[allow(unsafe_code)]
fn saved_registers() -> u64 {
    // SAFETY: the caller has seen that the system turned `xgetbv` on.
    unsafe { _xgetbv(0) }
}

#[allow(unsafe_code)]
#[allow(unused_unsafe)] // `__cpuid` is safe from Rust 1.92 on
fn detect() -> Level {
    const OSXSAVE_AND_AVX: u32 = 1 << 27 | 1 << 28;
    const AVX2: u32 = 1 << 5;
    /// F, DQ, BW and VL.
    const AVX512: u32 = 1 << 16 | 1 << 17 | 1 << 30 | 1 << 31;
    const YMM: u64 = 0b110;
    const ZMM: u64 = 0b1110_0110;
    // SAFETY: every x86 Rust builds for has `cpuid`.
    let (last, features) = unsafe { (__cpuid(0).eax, __cpuid(1).ecx) };
    if features & OSXSAVE_AND_AVX != OSXSAVE_AND_AVX {
        return Level::Build;
    }
    // SAFETY: OSXSAVE is set, checked above.
    let saved = unsafe { saved_registers() };
    if saved & YMM != YMM {
        return Level::Build;
    }
    if last < 7 {
        return Level::Avx;
    }
    // SAFETY: as above, and leaf 7 exists.
    let features = unsafe { __cpuid_count(7, 0).ebx };
    if features & AVX2 == 0 {
        Level::Avx
    } else if features & AVX512 == AVX512 && saved & ZMM == ZMM {
        Level::Avx512
    } else {
        Level::Avx2
    }
}

/// Every level this machine can run, for tests.
#[cfg(test)]
pub(super) fn each_level(mut run: impl FnMut(Level)) {
    let top = detect();
    for level in [Level::Build, Level::Avx, Level::Avx2, Level::Avx512] {
        if level <= top {
            run(level);
        }
    }
}
