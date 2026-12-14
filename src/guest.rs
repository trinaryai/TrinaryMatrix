//! Compile a single matrix-vector product to the TrinaryASM Word33/66 profile.
//! The caller loads RAM, assembles the program and checks for a successful HALT.

use crate::Matrix;
use std::fmt::{self, Write};

/// Word33 memory capacity of the standalone Native243 profile.
pub const RAM_WORDS: usize = 243;
const WORD_TRITS: usize = 33;
/// Maximum magnitude of a Word33 input or stored result.
pub const WORD_MAX: i64 = (3_i64.pow(WORD_TRITS as u32) - 1) / 2;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Program {
    /// TrinaryASM source starting at PC 0.
    pub assembly: String,
    /// Initial Word33 values indexed by RAM address, including zeroed outputs.
    pub memory: Vec<i128>,
    /// First Word33 result address.
    pub output_start: usize,
    /// Number of consecutive Word33 results on successful HALT.
    pub output_len: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompileError {
    InputLength { expected: usize, actual: usize },
    Capacity { rows: usize, columns: usize },
    Activation { column: usize, value: i64 },
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InputLength { expected, actual } => {
                write!(f, "expected {expected} activations, got {actual}")
            }
            Self::Capacity { rows, columns } => {
                write!(
                    f,
                    "{rows} by {columns} matrix exceeds {RAM_WORDS} Word33 RAM words"
                )
            }
            Self::Activation { column, value } => {
                write!(f, "activation {value} at column {column} exceeds Word33")
            }
        }
    }
}

impl std::error::Error for CompileError {}

/// Emit an initialized program for nine registers, local reductions and Trap.
///
/// The packed rows and scalar inputs and outputs must fit in 243 Word33 words.
/// Every PDOTX computes an exact sum. A result outside Word33 traps at STORE.
/// Previously completed rows can remain visible after a fault.
pub fn compile(m: &Matrix, input: &[i64]) -> Result<Program, CompileError> {
    let (rows, columns) = (m.rows, m.columns);
    if input.len() != columns {
        return Err(CompileError::InputLength {
            expected: columns,
            actual: input.len(),
        });
    }
    let stride = columns.div_ceil(WORD_TRITS);
    // Compare before adding or multiplying host dimensions. Positive dimensions
    // and this bound also imply the PDOTX count is within 1..=729.
    if columns > RAM_WORDS || rows > (RAM_WORDS - columns) / (stride + 1) {
        return Err(CompileError::Capacity { rows, columns });
    }
    let output_start = columns + rows * stride;
    let mut memory = Vec::with_capacity(output_start + rows);
    for (column, &value) in input.iter().enumerate() {
        if !(-WORD_MAX..=WORD_MAX).contains(&value) {
            return Err(CompileError::Activation { column, value });
        }
        memory.push(i128::from(value));
    }

    let mut assembly = String::from("CONST r0, 0, 33\n");
    for (row, weights) in m.weights.chunks_exact(columns).enumerate() {
        let base = memory.len();
        for group in weights.chunks(WORD_TRITS) {
            // The first logical weight occupies the least significant trit.
            let word = group
                .iter()
                .rev()
                .fold(0_i128, |word, weight| word * 3 + i128::from(weight.value()));
            memory.push(word);
        }
        writeln!(
            assembly,
            "PDOTX r1, r0, r0, 0, {columns}, {base}, {stride}, {columns}, 66"
        )
        .unwrap();
        writeln!(assembly, "STORE r1, {}", output_start + row).unwrap();
    }
    assembly.push_str("HALT\n");
    memory.resize(output_start + rows, 0);
    Ok(Program {
        assembly,
        memory,
        output_start,
        output_len: rows,
    })
}
