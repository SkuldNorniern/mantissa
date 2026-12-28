# mantissa

Fast and accurate float math for `no_std`. No dependencies, no platform math library, so results are the same on every target.

```rust
assert_eq!(mantissa::sqrt(16.0), 4.0);
assert_eq!(mantissa::erf(0.0), 0.0);
```

`f32` functions are at the root, `f64` ones in `double`. All of `std`'s float math is there, and `exp10`, `erf`, `erfc`, `gamma`, `ln_gamma`, `ldexp` and `frexp`.

## Slices

`slice` has the `f32` functions over a whole slice, in place:

```rust
let mut xs = [0.0, 1.0, 2.0];
mantissa::slice::exp2(&mut xs);
assert_eq!(xs, [1.0, 2.0, 4.0]);
```

- x86 and x86-64: AVX, AVX2 or AVX-512, picked when the program runs. SSE2 on older CPUs.
- ARM64: NEON
- others: what the build has turned on, such as `simd128` for wasm

`sqrt`, `floor`, `ceil`, `round` and `trunc` are there too, 0.05 ns on AVX-512 and 0.2 to 0.5 on SSE2.

Results are the same bits on all of them, and the same as one call at a time.

## Speed

ns per `f32`, lower is better. The first four are `mantissa::slice`, `std` and `libm` run in a loop:

| | SSE2 | AVX | AVX2 | AVX-512 | `std` | `libm` crate |
|---|---|---|---|---|---|---|
| `exp` | 1.2 | 0.7 | 0.6 | 0.4 | 1.1 | 2.8 |
| `ln` | 1.4 | 0.8 | 0.7 | 0.4 | 1.5 | 2.4 |
| `sin` | 1.1 | 0.6 | 0.6 | 0.3 | 2.9 | 1.7 |
| `tanh` | 1.7 | 1.0 | 0.9 | 0.5 | 4.7 | 5.9 |
| `atan` | 2.1 | 1.0 | 1.1 | 0.6 | 2.6 | 2.0 |
| `cbrt` | 1.4 | 0.9 | 0.8 | 0.4 | 4.8 | 2.3 |
| `erf` | 3.4 | 1.8 | 1.8 | 0.9 | - | 6.3 |

Ryzen 9 9900X, Windows, Rust 1.100. `std` is the C library's, so it differs by system.

One call at a time is slower, `std` wins some there: `exp` 3.2 to 1.1, `ln` 4.2 to 1.7, `powf` 6.0 to 4.2. `sin`, `tanh`, `cbrt` and `exp10` are faster than `std`. `cargo bench` runs all of them.

## Accuracy

`f32` functions of one argument are within 1 ulp, and nearly always rounded right: `exp` is off by 1 ulp about once in 100 million inputs. For `f64` see the docs of each function, most are within 4 ulp of `std`.

## License

Apache-2.0
