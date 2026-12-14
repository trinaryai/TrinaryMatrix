# Host CPU kernels and TrinaryASM

## Dense dispatch

`Matrix::infer` calls `infer_with(Backend::Auto, input)`.
`selected_backend` checks the input length and returns the same choice
without evaluating the matrix. `infer_with` checks length before dispatch.
Forcing another architecture returns `UnsupportedBackend`.
`Backend::available` reports which backends the target includes. Each
backend checks optional instruction support separately.

| Build target | Automatic dense selection |
|---|---|
| AArch64 | Choose Arm64 for complete 4×32 tiles. For other shapes choose Rust when all activations fit signed bytes and the column count is 16 through 16,777,215. Choose Arm64 for the remaining cases. |
| x86-64 | Choose X86_64. Input range, width and SSSE3 support determine the kernel. |
| Other | Choose portable Rust. |

The contract is the first overflowing `i64` prefix in row-major order.
Kernels may reorder additions only when a magnitude bound proves all
prefixes fit. A failure reports its zero-based row and column and discards
the partial buffer. The deprecated `infer_scalar` remains available for
historical comparisons. Production callers should use `infer`.
`Backend::Reference` uses `reference_infer` with independent
`i128` multiplication and prefix checks.

Dense `Weight` uses one host octet with tags 0, 1 and 2 for −1, 0 and +1.
All dense kernels read the same stored weights. For tags `t` and activations
`x`, the mathematical result is `sum(t * x) - sum(x)`.

### AArch64

The AArch64 paths target little-endian systems with NEON. The vector
dot-product kernels additionally require runtime `dotprod` support.

The [ARM wrapper](../src/arm64.rs) exposes `Matrix::infer_asm` for
[assembly](../src/matrix_arm64.s) and `Matrix::infer_fast_rust` for Rust
intrinsics and checked arithmetic. These are also the explicit Arm64 and
Rust selections on this target. Both check the same input bounds.

When all activations fit signed bytes and rows contain 16 through 16,777,215
terms, a processor with dot-product support can use SDOT. Every subset of
products has absolute sum at most 128 times the column count, below 2³¹.
The four interleaved sums, their horizontal addition and the scalar tail are
therefore exact even for −128.

When the row count is divisible by four and the column count by 32, each
activation load serves four rows. Each weight tag equals the weight plus
one. Dotting the raw tags and subtracting the sum of the inputs once per row
removes the need to convert each tag. A lane sees at most N/4 products of
magnitude 256 for N columns. Each lane fits in 32 signed bits. The horizontal
sum widens to 64 bits before removing the common offset.

A separate 3×3 path uses direct multiply-adds when all input magnitudes
are at most 2⁶¹. Outside these cases, the Rust implementation checks wide
products and the assembly implementation uses a checked 64-bit loop.
Subtraction adds the inverted activation with carry, so it
also works when negating the activation alone would overflow. The first
overflow returns its flat offset and the wrapper discards all partial output.

### x86-64

The [inline assembly](../src/x86.rs) uses SSSE3 for signed-byte inputs
with 16 through 8,388,607 columns. PMADDUBSW combines adjacent unsigned
tags and signed activations. Their pair sum has magnitude at most 512,
so the instruction cannot saturate. PMADDWD and PADDD combine products
in 32-bit lanes. The scalar tail handles fewer than 16 remaining terms.
With `N` columns, even the uncorrected total has magnitude at most
`256 * N`, which fits in `i32`. Subtracting the input sum gives the exact
signed result.

All other x86-64 cases use a checked assembly loop. The loop tests overflow
immediately after ADD or SUB and handles `i64::MIN` directly. Explicit Rust
on this target uses the private checked portable loop.

## Packed host projections

[PackedMatrix](../src/packed.rs) stores exactly `rows * (columns / 4)`
octets. Each 128-column block uses 32 octets. Within a block, octet `j`
holds tags for columns `j`, `j+32`, `j+64` and `j+96` in bit pairs
7–6, 5–4, 3–2 and 1–0. The constructor rejects a reserved tag 3 in any
pair. There are no scale fields or padding. Each activation is a signed
octet. Quantization, scaling and token selection belong to the caller.

`PackedInput::new` borrows the input and computes its sum once.
`PackedMatrix::apply` validates the input length, output length and backend
before writing the caller's output. `PackedMatrix::infer` prepares the
input, allocates an output vector and calls `apply` with Auto.

| Target and feature | Auto or matching architecture | Explicit Rust |
|---|---|---|
| AArch64 with dotprod | [SDOT assembly](../src/packed_arm64.s) | NEON dot-product intrinsics |
| x86-64 with SSSE3 | [Shift, mask and PMADDUBSW assembly](../src/x86.rs) | Portable loop |
| Other targets or missing feature | Scalar Rust | Portable loop |

Packed widths are positive multiples of 128 through
`MAX_PACKED_COLUMNS = 8,388,480`. This is the largest aligned width with
`256 * N <= i32::MAX`. Every subset of raw products fits in `i32`.
The corrected result has magnitude at most `128 * N`. Reference mode
extracts individual tags and multiplies signed mathematical weights in
`i64`. The packed host API uses a separate layout from the
[Word33 guest program](GUEST_V1.md).

## Compare on Apple silicon

Use the repository's pinned toolchain or specify a compatible Rust toolchain
and record its version. Use identical compiler flags for all paths.

```sh
export RUSTFLAGS="-C target-cpu=native"
cargo test --locked --offline --release
cargo build --locked --offline --release --example compare
target/release/examples/compare > samples.csv 2> summary.txt
```

The [dense comparison](../examples/compare.rs) requires macOS on Apple
silicon with dotprod. It measures the scalar, optimized Rust and assembly
methods directly. Auto dispatch, packed calls and full decoder performance
require separate measurements. The benchmark checks every output against
the independent wide multiply reference. It measures warm single-thread calls,
including length and range
checks, activation conversion, output allocation, equality checks and drop.
Construction, warmup and reference generation are outside timing. Each case
uses a fixed resident matrix and vector. Each method gets its own repetition
count to give the energy counter about 300 ms to update. The benchmark
normalizes time and energy per complete matrix call. Twelve rounds cover all
six method orders twice. The summary reports the median of the paired time
ratios. Energy savings compare the mean per-call macOS process CPU energy
over all rounds. An unavailable reading invalidates
the energy comparison for the affected path. The counter covers attributed
process CPU energy. It cannot establish wall power, model-level joules per
token or ternary hardware efficiency.

For the historical v1 control, run
`tools/build-original-comparison.sh NEW_DIRECTORY` from the repository root,
then `NEW_DIRECTORY/compare > samples.csv 2> summary.txt`. This links the
original library from f98d58b as a separate crate after verifying its SHA-256.
Both libraries receive the same flags and copies of identical input data.
A source archive without Git history can pass the original src/lib.rs as a
second argument. The Cargo example uses the preserved scalar method from
the current crate when built without this script.

## Ternary example

[Guest program v1](GUEST_V1.md) generalizes the original fixed example.
[matrix3.tasm](../examples/matrix3.tasm) accepts three Word33 inputs in RAM 0 through 2 and
one packed Word33 per row at 3 through 5, least significant trit first.
Set the first six words to 4, −2, 3, −2, 11, −8. The expected output
at addresses 6 through 8 is 6, −3, 1. Select Word33, nine registers,
66-trit accumulation, Trap, local reductions, 243 RAM words and Mixed
packets explicitly. The program uses existing instructions and assumes
initialized RAM. The caller handles loading and output publication.
Each mathematical result must fit Word33. The example has no general i64
interface or hardware timing model. It is independent of the Apple benchmark.
