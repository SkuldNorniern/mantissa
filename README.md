# mantissa

Fast and accurate float math for `no_std`. No dependencies, no platform math library, so results are the same on every target.

```rust
assert_eq!(mantissa::sqrt(16.0), 4.0);
assert_eq!(mantissa::erf(0.0), 0.0);
```

`f32` functions are at the root, `f64` ones in `double`. All of `std`'s float math is there, and `erf` and `erfc`.

## Speed

ns per `f32` in a loop over a slice, lower is better:

| | mantissa | mantissa, AVX2 | `std` | `libm` crate |
|---|---|---|---|---|
| `exp` | 1.2 | 0.6 | 1.2 | 2.8 |
| `ln` | 1.4 | 0.7 | 1.5 | 2.4 |
| `tanh` | 1.7 | 0.9 | 4.7 | 5.9 |
| `erf` | 3.5 | 1.8 | - | 6.3 |
| `atan` | 2.2 | 1.1 | 2.5 | 2.0 |
| `cbrt` | 2.8 | 0.9 | 4.8 | 2.3 |
| `sin` | 3.1 | 3.0 | 2.9 | 1.7 |
| `powf` | 5.3 | 4.9 | 3.9 | 21.7 |

Ryzen 9 9900X, Windows, Rust 1.100. AVX2 is `-C target-cpu=x86-64-v3`. `std` is the C library's, so it differs by system. One `exp` or `ln` call outside a loop takes about 3 to 4 ns, `std` 1 to 2. `cargo bench` runs more of them.

## Accuracy

`f32` functions of one argument are within 1 ulp, and nearly always rounded right: `exp` is off by 1 ulp about once in 100 million inputs. For `f64` see the docs of each function, most are within 4 ulp of `std`.

## License

Apache-2.0
