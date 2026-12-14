# TrinaryMatrix

TrinaryMatrix computes matrix-vector products with weights in `{-1, 0, +1}`.
Each weight subtracts, skips or adds the corresponding activation. The Rust
API validates inputs and dispatches to host CPU kernels. It also provides
an independent multiplication reference and a standalone TrinaryASM emitter.

| API | Input | Result |
|---|---|---|
| `Matrix::infer` | Dense row-major weights and `i64` activations | One checked `i64` per row |
| `PackedMatrix::apply` | Interleaved two-bit weights and `i8` activations | One `i32` per row in a caller-supplied buffer |
| `guest::compile` | A dense matrix and Word33 activations | TrinaryASM source, initial RAM and output addresses |

## Upgrading from the scalar API

Existing `Matrix::infer` calls use automatic CPU dispatch and keep the same
checked prefix arithmetic. Replace deprecated `m.infer_scalar(&x)` calls
with `m.infer(&x)`. For independent verification use `m.reference_infer(&x)`.
Packed storage is opt-in and requires `PackedMatrix`. Callers that match
`Error` exhaustively should handle the new variants `UnsupportedBackend`,
`PackedColumns`, `InvalidPackedTag` and `OutputLength`.

## Dense inference

```rust
use trinarymatrix::{Backend, Matrix};

let m = Matrix::new(1, 3, vec![1, 0, -1]).unwrap();
let x = [4, -2, 3];
assert_eq!(m.infer(&x).unwrap(), [1]);
assert_eq!(m.infer_with(Backend::Reference, &x).unwrap(), [1]);
println!("{:?}", m.selected_backend(&x).unwrap());
```

`infer` uses `Backend::Auto`. On AArch64 it chooses between Rust and
assembly based on the dimensions and activation range. On x86-64 it
selects the x86-64 backend. Other architectures use portable Rust.
`infer_with` also accepts `Rust`, `Arm64` and `X86_64` explicitly.
An unavailable architecture returns `UnsupportedBackend`.
See [CPU dispatch and arithmetic bounds](docs/ASSEMBLY.md).

`Matrix::new` checks positive dimensions, shape multiplication, exact
weight count and each mathematical weight in order. Every row prefix must
fit in `i64`. Overflow reports the first row and column even when later
terms would cancel it. No partial result escapes. The portable fallback
uses checked addition and subtraction. `reference_infer` multiplies in
`i128` and checks every prefix against the same `i64` limits.

## Packed inference

```rust
use trinarymatrix::{Backend, PackedInput, PackedMatrix};

// Four +1 tags per octet. One row of 128 weights.
let m = PackedMatrix::new(1, 128, vec![0xaa; 32]).unwrap();
let x = PackedInput::new(&[2; 128]).unwrap();
let mut out = [0];
m.apply(Backend::Auto, x, &mut out).unwrap();
assert_eq!(out, [256]);
```

Each 128-column block uses 32 octets. Octet `j` stores weights at block
offsets `j`, `j+32`, `j+64` and `j+96`, most significant pair first.
Tags 0, 1 and 2 mean −1, 0 and +1. Tag 3 is invalid. Width must be a
positive multiple of 128 up to `MAX_PACKED_COLUMNS`. Reuse a `PackedInput`
across compatible matrices, or call `PackedMatrix::infer` for an allocated
result. The caller handles quantization and scaling.

## TrinaryASM

[Guest program v1](docs/GUEST_V1.md) uses one PDOTX and one STORE per row.
The vector, packed balanced trits and results must fit together in 243
Word33 words. An external assembler and machine execute the program.
Only read the outputs after a successful HALT. The [3×3 example](examples/matrix3.tasm)
shows the instruction sequence. Host CPU measurements cannot establish
ternary device performance.

## Run

With rustup installed, `rust-toolchain.toml` selects Rust 1.99.1 and the rustfmt
and Clippy components. Cargo and rustdoc are included.

```sh
cargo run --locked --offline -- --check
cargo test --locked --offline
cargo fmt --all -- --check
cargo clippy --locked --offline --all-targets -- -D warnings
```

GitHub Actions runs these same checks on pull requests to `main` and pushes to
`main` or the scaffold development branch. The workflow uses a read-only
repository token and does not persist checkout credentials. Toolchain setup
requires a network connection. The dependency-free crate checks run offline.

The fixed demo checks the dispatched result against the reference and a
known answer. The CLI retains the original output labels.

```text
input: [4, -2, 3]
add/sub/skip output: [6, -3, 1]
multiply reference: [6, -3, 1]
check: passed (host simulation; no physical performance claim)
```

`cargo test` includes the executable API documentation example as well as the
integration tests. Tests compare all 729 two-by-three ternary matrices against
all 125 vectors over `[-2, 2]`, exercise integer boundaries and invalid inputs,
and check the CLI's success and failure paths. Architecture-specific tests
require the corresponding target. Allocation and process failures remain
host concerns.

For release checks, run `cargo test --locked --offline --release` on
each supported target as well. The [dispatch tests](tests/dispatch.rs)
check the target's dense selection policy, exact errors and packed input
reuse against independent multiplication. Run on AArch64 with dotprod and
x86-64 with SSSE3 to exercise the accelerated paths. A passing fallback
run only covers the code available on that machine.

See [the coverage map](docs/TRINARYASM_COVERAGE.md) for explicit host/guest
boundaries and [the native-stack sequence](docs/NATIVE_STACK.md) for future gates.
The crate has no external dependencies and is marked `publish = false` to avoid
accidental registry publication.
