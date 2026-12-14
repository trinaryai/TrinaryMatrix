# TrinaryASM coverage

## Current library

The [host kernels](ASSEMBLY.md) run on binary CPUs. Only the
[Word33/66 program](GUEST_V1.md) targets TrinaryASM. The tables below
identify implementation paths and checks. Execution results require a
run tied to the source revision and target.

### Host entry points

| Path | Implementation and limits | Checks and remaining gaps |
|---|---|---|
| H13 `Backend::available` | Reports compiled architecture support. Auto, Rust and Reference are always available. | [Packed tests](../tests/packed.rs) check unsupported architectures before output writes. Optional instruction support requires a runtime check. |
| H14 `Matrix::selected_backend` | Checks length. AArch64 uses shape and signed-byte range. Other targets select x86-64 or Rust by architecture. | [Dispatch tests](../tests/dispatch.rs) check shape, range, length and selected backend on the running target. |
| H15 `Matrix::infer`, `Matrix::infer_with` | Auto or explicit host backend. Preserve H04's checked prefix semantics. A wrong architecture returns `UnsupportedBackend`. | [Inference](../tests/inference.rs) covers length, integer limits and exhaustive small products. [Packed tests](../tests/packed.rs) check dense overflow and minimum subtraction on available backends. |
| H16 `Matrix::infer_scalar`, `Matrix::reference_infer` | Deprecated scalar compatibility entry and independent H05 multiply reference. Auto dispatch never calls the deprecated entry. The portable fallback still uses checked add/subtract. | [Dispatch tests](../tests/dispatch.rs) and [AArch64 tests](../tests/assembly.rs) explicitly check the deprecation and equivalence. These are host controls. |
| H17 `Matrix::infer_asm`, `Matrix::infer_fast_rust` | [AArch64 wrapper](../src/arm64.rs) generalizes H10/H11. Bounded 3×3, dotprod when supported, checked wide paths otherwise. | AArch64 tests cover tails, signed extremes, cancellation and the SIMD width limit. Platform qualification remains target-specific. |
| H18 x86-64 dense | [SSSE3 and checked assembly](../src/x86.rs) for signed-byte and general inputs respectively. Width and CPU checks precede SIMD. | [x86-64 tests](../tests/x86.rs) cover tails, wide inputs, length and first-fault location. Running on a different architecture does not exercise this path. |
| H19 `PackedInput::new`, `values`, `sum` | Borrow signed octets, validate aligned width and compute the shared input sum. | Packed tests check empty, misaligned, oversized and maximum-width inputs and both signed extremes. |
| H20 `PackedMatrix::new`, `rows`, `columns`, `as_bytes` | Positive row count, width 128 through 8,388,480 in steps of 128, exact octet count and validated two-bit tags. | Packed tests check shape overflow, length, first reserved tag in all four positions and exact stored bytes. No guest two-bit import routine. |
| H21 `PackedMatrix::apply`, `infer` | Write exact `i32` row results to caller storage or allocate and use Auto. Reference extracts each tag independently. ARM SDOT, x86 SSSE3 and Rust paths share the host layout. | Packed tests check guard words and refusal before writes. [Dispatch tests](../tests/dispatch.rs) reuse a prepared input across two matrices and compare Auto and explicit backends to dense multiplication. Quantization and scaling stay with the caller. |
| H22 `guest::compile`, `Program`, `CompileError` | [Host emitter](../src/guest.rs) checks length, 243-word capacity and Word33 values, then packs each row low trit first. No arithmetic fallback. | [Emitter tests](../tests/guest.rs) check the original demo, padding, exact capacity, first excluded shapes and input range. Host compilation and initialization supply no guest loader. |

### Guest routine G02

The standalone row product uses the existing 18-operation ISA. CONST
sets r0 to zero. Each PDOTX reads one complete packed row and the input
vector into an exact reduction with a 66-trit result in r1. STORE fits
that result to a signed Word33. HALT follows all rows. This uses one
reduction per row instead of explicit per-weight extraction and MAC.
The machine needs nine registers, local reductions, Trap and 243 Word33
RAM words. Admission requires `c + r * (ceil(c / 33) + 1) <= 243` for
positive columns `c` and rows `r`. No new opcode is proposed.

Encoded verification requires a separate assembler and functional machine.
Check Fixed18, Fixed27 and Mixed9/18/27 round trips, agreement with both
the matrix reference and instruction oracle, exact capacity, multiword
rows and cancellation. Reject truncated packets. An invalid row index or
either sign of STORE overflow must preserve the faulting instruction's
entire pre-state, including earlier successful stores. For Mixed, repeat
the exhaustive two-row products from H04 with a zero third row using
generated source and RAM. The fixed G01 example alone cannot qualify G02.

Guest construction from arbitrary input, whole-matrix atomic publication,
host `i64` compatibility, protected recovery, full-model decoding and
physical device performance remain open. ISA v0.2 remains open.

## Historical public scaffold scope 0.1

Original scope 0.1 consists only of the host mathematical simulator below. In that scope no guest
executable, assembler, native device, or TrinaryASM instruction sequence is
included. **H** means host-only evidence outside the guest boundary; **G** means
a native path remains a gap. Host success is not native execution evidence.

| API / feature | Current semantics and implementation | Success / failure evidence | Native path, limits, remaining gap |
|---|---|---|---|
| H01 `Weight::try_from` | Host `i8` values -1/0/+1 become typed mathematical weights; other values return `InvalidWeight`. | `all_weight_values_are_checked` covers all 256 host input values. | H; G: no target trit encoding, load, validation routine, or fault protocol. |
| H02 `Weight::value` | Host enum converts to mathematical host `i8`. No stable representation or storage packing is promised. | H01 round-trips all valid values. | H; G: target representation and external interchange boundary are undefined. |
| H03 `Matrix::new` | Positive host `usize` dimensions; checked product; exact row-major element count; H01 validates elements. Returns `ZeroDimension`, `ShapeOverflow`, `WeightCount`, or indexed `InvalidWeight`; host allocation failure is outside the model. | `constructor_rejects_invalid_shapes_and_values`; valid matrices in exhaustive and boundary tests; the `Matrix::infer` doctest constructs a model through the public API. | H; G: native word/index widths, memory layout/allocation, guest constructor and errors. |
| H04 `Matrix::infer` | Immutable host `i64` input; exact column count; per-row add/subtract/skip; every prefix must fit `i64`; indexed overflow returns no partial output. | `synthetic_fixture_and_zero_weight`, `exhaustive_small_matrices_match_independent_reference` (91,125 fixtures), `boundary_results_and_prefix_overflow_agree` (441 boundary fixtures plus explicit negation/prefix faults), `shape_mismatch_is_reported_before_execution`, `failure_does_not_mutate_model_or_input`; the public API doctest checks `[1]` and a short-input error through `cargo test`. | H; G: native activation/accumulator widths, checked arithmetic/overflow protocol, indexing/control, guest routine, encoded execution and fault evidence. Add/subtract/skip is a mathematical candidate only; no new opcode is proposed. |
| H05 `Matrix::reference_infer` | Separate host `i128` multiply-and-sum implementation checks each prefix fits host `i64`. Uses the same validated model but does not call H04. | H04 differential fixtures; explicit known output `[1, -3]`. | H verification helper; intentionally outside guest scope. Its existence supplies no native multiplication or inference capability. |
| H06 input-length validation | Private host helper shared by H04/H05 rejects any vector whose length differs from columns before arithmetic. | `shape_mismatch_is_reported_before_execution` covers empty, short, and long vectors. | H implementation helper; G remains for native bounds and explicit guest error handling. |
| H07 diagnostics / error traits | Host `Display`, Rust error traits, and generated trait helpers expose diagnostics/comparisons; they do not define target status words. | CLI invalid-argument test; typed constructor, shape, and arithmetic assertions. Individual wording is not a target contract. | H tooling only; G: guest status representation, text, and output device contract. |
| H08 CLI demo | Host OS arguments select a fixed synthetic fixture; compare H04/H05 and known output; print result and return process status. Unknown arguments, including non-Unicode arguments, fail with usage text and exit status 1. | `check_demo_succeeds`, `invalid_arguments_fail`, Unix-only `non_unicode_arguments_fail_without_panicking` (invalid argument alone or after `--check`; exact usage diagnostic, status 1 and empty stdout); `cargo run -- --check`. | H tooling only; G: native boot, loader, program arguments, console and process exit. In that scope no guest service is silently supplied. |
| H09 pinned toolchain and CI | `rust-toolchain.toml` selects host Rust 1.99.1 with rustfmt and Clippy. `.github/workflows/ci.yml` checks formatting, denied-warning lints, full tests including rustdoc examples, and the synthetic CLI on an Ubuntu host. The repository token is read-only and checkout credentials are not persisted. | The same format/lint/test/demo commands pass locally. [GitHub CI run 2](https://github.com/Gyfted/TrinaryMatrix/actions/runs/40699582711) passes all four checks at commit `566657e`, including 9 integration tests and 1 doctest. Setup/download failure, command failure, or the ten-minute timeout fails the job; those workflow failure paths have not been fault-injected. | H development tooling only; toolchain downloads require network access, while the dependency-free crate commands use `--locked --offline`. In that scope no guest toolchain, boot, native execution, device behavior, or physical efficiency is established. |

All target capabilities remain G until a versioned native scope specifies their
contracts and proves their paths through encoded TrinaryASM execution, guest
routines, or a declared native device. Do not infer native capability from Rust
types, binary host arithmetic, host files, or the host test harness.

Before selecting an instruction, compare a proved sequence of existing operations
against alternatives, specify width/overflow/errors, and gather success/failure
and relevant fault evidence. Routine names do not justify dedicated opcodes.
No instruction set completeness, native platform completeness, or full guest
software-stack completeness is claimed. ISA v0.2 remains open.

## Historical assembly experiment v1

See [the two distinct execution profiles](ASSEMBLY.md). The 0.1 entries
describe the original scope. This extension adds no opcode.

| Path | Behavior | Verification and limits |
|---|---|---|
| H10 Matrix::infer_asm | Apple arm64 SDOT, bounded MADD or checked i64 ADCS after length validation. Report the first prefix overflow. | tests/assembly.rs checks exhaustive small fixtures, signed extremes, strides, tail lengths, 32-bit accumulation bound and cancellation. Host only. |
| H11 Matrix::infer_fast_rust | Same inputs, admission and output as H10, using Rust vector intrinsics or a checked wide product. | Same tests. Independent of guest execution. |
| H12 compare | Paired host timing and Darwin process energy with output checks. | Requires release arm64 macOS and dotprod. Missing counter data suppresses savings. No calibrated physical device claim. |
| G01 matrix3 | One CONST, three PDOTX/STORE pairs, HALT. Three packed rows, three scalar inputs. Each exact row fits a 66-trit register, then a Word33 store or Trap. | [Emitter tests](../tests/guest.rs) compare generated instructions and initial RAM to the example. Encoded execution and fault checks require an external machine. General input handling, host i64 semantics, atomic whole-matrix publication and physical execution remain gaps. |
