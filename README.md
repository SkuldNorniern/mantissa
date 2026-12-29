# mantissa

Fast and accurate float math for `no_std`. No dependencies, no platform math library, so results are the same on every target.

```rust
assert_eq!(mantissa::sqrt(16.0), 4.0);
assert_eq!(mantissa::erf(0.0), 0.0);
```

`f32` functions are at the root, `f64` ones in `double`. All of `std`'s float math is there, and `exp10`, `erf`, `erfc`, `gamma`, `ln_gamma`, `ldexp` and `frexp`.

## Slices

`slice` has the `f32` functions over a whole slice, in place, and `double::slice` most of the `f64` ones:

```rust
let mut xs = [0.0, 1.0, 2.0];
mantissa::slice::exp2(&mut xs);
assert_eq!(xs, [1.0, 2.0, 4.0]);
```

- x86 and x86-64: AVX, AVX2 or AVX-512, picked when the program runs. SSE2 on older CPUs.
- ARM64: NEON
- others: what the build has turned on, such as `simd128` for wasm
- soft-float builds: no vector code

`sqrt`, `floor`, `ceil`, `round` and `trunc` are there too, 0.06 ns per `f32` on AVX-512 and 0.2 to 0.5 on SSE2.

Results are the same bits on all of them, and the same as one call at a time.

## Speed

ns per number, lower is better. The first four are slices, the last three are one call at a time:

| `f32` | SSE2 | AVX | AVX2 | AVX-512 | one call | `std` | `libm` crate |
|---|---|---|---|---|---|---|---|
| `exp` | 1.3 | 0.7 | 0.7 | 0.4 | 1.8 | 1.2 | 3.7 |
| `ln` | 1.4 | 0.8 | 0.7 | 0.4 | 2.0 | 1.7 | 2.9 |
| `sin` | 1.2 | 0.7 | 0.6 | 0.4 | 2.7 | 8.4 | 10 |
| `tan` | - | - | - | - | 3.1 | 8.3 | 9.0 |
| `tanh` | 1.7 | 1.0 | 1.0 | 0.5 | 3.6 | 6.1 | 10 |
| `atan` | 1.9 | 0.9 | 0.9 | 0.5 | 4.4 | 8.3 | 7.5 |
| `acos` | - | - | - | - | 2.4 | 9.3 | 6.8 |
| `cbrt` | 1.4 | 0.9 | 0.7 | 0.4 | 3.1 | 12 | 2.8 |
| `erf` | 3.4 | 1.8 | 1.8 | 0.9 | 3.1 | - | 13 |
| `powf` | - | - | - | - | 5.5 | 5.0 | 23 |

| `f64` | SSE2 | AVX | AVX2 | AVX-512 | one call | `std` | `libm` crate |
|---|---|---|---|---|---|---|---|
| `exp` | 1.4 | 0.8 | 0.7 | 0.4 | 3.2 | 2.1 | 5.3 |
| `ln` | 2.0 | 1.7 | 0.9 | 0.4 | 3.7 | 2.8 | 4.1 |
| `sin` | 2.2 | 1.2 | 1.1 | 0.5 | 5.1 | 8.5 | 13 |
| `tanh` | 2.6 | 1.3 | 1.2 | 0.6 | 5.8 | 9.8 | 12 |
| `atan` | 2.3 | 1.0 | 1.0 | 0.6 | 5.5 | 8.9 | 8.0 |
| `acos` | - | - | - | - | 3.5 | 9.6 | 8.0 |
| `cbrt` | 2.0 | 1.1 | 1.0 | 0.5 | 4.4 | 13 | 7.7 |
| `erf` | - | - | - | - | 9.8 | - | 14 |
| `powf` | - | - | - | - | 9.0 | 8.7 | 24 |

Ryzen 9 9900X, Windows, Rust 1.100, random inputs. `std` is the C library's, so it differs by system.

Most single `f32` calls look into a table, so a loop over them does not vectorize. Use `slice` there. `cargo bench` runs all of them.

## Accuracy

`f32` functions of one argument are within 1 ulp, and nearly always rounded right: `exp` is off by 1 ulp about once in 100 million inputs. For `f64` see the docs of each function, most are within 4 ulp of `std`.

## License

Apache-2.0
