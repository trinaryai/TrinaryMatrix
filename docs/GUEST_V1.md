# TrinaryASM matrix program v1

`guest::compile` emits one standalone matrix-vector product. A host caller
supplies a validated `Matrix` and the input vector. The compiler emits
assembly and initial data without computing any row results.

```rust
use trinarymatrix::{guest, Matrix};

let matrix = Matrix::new(3, 3, vec![1, -1, 0, -1, 1, 1, 1, 0, -1]).unwrap();
let program = guest::compile(&matrix, &[4, -2, 3]).unwrap();
assert_eq!(program.memory, [4, -2, 3, -2, 11, -8, 0, 0, 0]);
assert_eq!((program.output_start, program.output_len), (6, 3));
println!("{}", program.assembly);
```

This reproduces [matrix3.tasm](../examples/matrix3.tasm). Load each
`memory[i]` as the signed value of Word33 at RAM address `i`. Assemble
`assembly` for the functional Word33/66 profile with nine registers, local
reductions, Trap and 243 Word33 RAM words. Run from PC zero. Read the three
words starting at address six only after a successful HALT. In this example
the expected results are 6, −3 and 1.

## Layout and limits

For positive row and column counts `r` and `c`, set `s = ceil(c / 33)`.
The layout uses exactly `c + r * (s + 1)` Word33 RAM words. The compiler
checks input length first, then capacity, then each activation in order.
An error returns no program. A single row fits up to 234 columns. At one
column the maximum is 121 rows. Both limiting cases end at address 242.

| Region | First address | Word33 words | Encoding |
|---|---:|---:|---|
| Activations | 0 | c | One signed scalar per column |
| Weights | c | r × s | One balanced trit per weight, low trit first, row aligned, high padding zero |
| Results | c + r × s | r | Zero on initialization, one signed scalar per row on success |

The host `i128` values are numeric carriers. All RAM quantities count Word33
words. A tryte remains six trits and magnitude prefixes scale by 729.
Program storage is separate. This bare program reserves no boot or task
workspace. The host two-bit weight format has a separate layout.

## Execution and failure

The program uses `2 * r + 2` instructions. CONST sets writable r0 to zero.
Each PDOTX uses r0 for both the activation offset and the index within one
complete packed row, then writes the exact result to r1 at width 66. STORE
writes r1 to its assigned Word33 result address. HALT ends the program.
This uses one packed reduction per row and avoids a LOAD, SLICE and MAC
loop. The count stays inside the existing 1 through 729 limit.

The maximum signed Word33 magnitude is `(3^33 - 1) / 2`. Every prefix fits
`33 + ceil(log₃(c))` trits, at most 38 here. A prefix can exceed Word33 and
still cancel before the final STORE. A final value outside Word33 traps at
that STORE. The faulting instruction leaves memory, registers, PC and
counters unchanged. Earlier rows remain committed. The caller must discard
the partial result on failure.

[Public tests](../tests/guest.rs) cover source generation, row packing,
capacity and input rejection. Encoded execution requires an external
assembler and machine. Check Fixed18, Fixed27 and Mixed9/18/27 against the
independent multiplication reference, including multiword rows and exact
capacity. Reject truncated packets and check fault atomicity on an invalid
row index and both signs of STORE overflow. See the [coverage
map](TRINARYASM_COVERAGE.md) for verification scope.

ISA v0.2 remains open. The compiler adds no opcode. It does not supply a
guest loader, protected recovery, arbitrary host i64 arithmetic, whole-matrix
atomicity or a full-model execution environment. Functional emulation
cannot establish physical throughput or energy efficiency.
