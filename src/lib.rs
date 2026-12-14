//! Checked ternary matrix inference with host kernels and a separate guest emitter.
//!
//! A row computes `sum(weight[column] * input[column])` in column order.
//! Activations and partial sums use checked host `i64` arithmetic. A prefix
//! overflow is an error even if a later term could cancel it.

use std::fmt;

pub mod guest;
mod packed;
pub use packed::{PackedInput, PackedMatrix, MAX_PACKED_COLUMNS};

/// CPU engine selection. Guest program generation is separate via [guest::compile].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Backend {
    /// Choose a supported kernel using the shape, input range and architecture.
    #[default]
    Auto,
    /// Independent checked multiplication.
    Reference,
    /// Portable Rust with NEON intrinsics on supported ARM64 CPUs.
    Rust,
    /// Handwritten AArch64 kernels.
    Arm64,
    /// Handwritten x86-64 kernels.
    X86_64,
}
impl Backend {
    pub fn available(self) -> bool {
        match self {
            Self::Auto | Self::Reference | Self::Rust => true,
            Self::Arm64 => cfg!(target_arch = "aarch64"),
            Self::X86_64 => cfg!(target_arch = "x86_64"),
        }
    }
}

/// Mathematical ternary weights. This enum has no target storage encoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum Weight {
    Negative,
    Zero,
    Positive,
}

impl Weight {
    pub const fn value(self) -> i8 {
        match self {
            Self::Negative => -1,
            Self::Zero => 0,
            Self::Positive => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InvalidWeight(pub i8);

impl fmt::Display for InvalidWeight {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "weight {} is outside -1, 0, +1", self.0)
    }
}

impl std::error::Error for InvalidWeight {}

impl TryFrom<i8> for Weight {
    type Error = InvalidWeight;

    fn try_from(value: i8) -> Result<Self, Self::Error> {
        match value {
            -1 => Ok(Self::Negative),
            0 => Ok(Self::Zero),
            1 => Ok(Self::Positive),
            other => Err(InvalidWeight(other)),
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Error {
    UnsupportedBackend(Backend),
    PackedColumns(usize),
    InvalidPackedTag { byte: usize },
    OutputLength { expected: usize, actual: usize },
    ZeroDimension,
    ShapeOverflow,
    WeightCount { expected: usize, actual: usize },
    InvalidWeight { index: usize, value: i8 },
    InputLength { expected: usize, actual: usize },
    ArithmeticOverflow { row: usize, column: usize },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedBackend(b) => write!(f, "backend {b:?} unavailable on this CPU"),
            Self::PackedColumns(n) => write!(
                f,
                "packed width {n} must be a positive multiple of 128 up to {MAX_PACKED_COLUMNS}"
            ),
            Self::InvalidPackedTag { byte } => write!(f, "reserved two-bit tag in octet {byte}"),
            Self::OutputLength { expected, actual } => {
                write!(f, "expected {expected} output slots, got {actual}")
            }
            Self::ZeroDimension => write!(f, "matrix dimensions must be positive"),
            Self::ShapeOverflow => write!(f, "matrix dimensions overflow the host index range"),
            Self::WeightCount { expected, actual } => {
                write!(f, "expected {expected} row-major weights, got {actual}")
            }
            Self::InvalidWeight { index, value } => {
                write!(f, "weight {index} has invalid value {value}")
            }
            Self::InputLength { expected, actual } => {
                write!(f, "expected {expected} activations, got {actual}")
            }
            Self::ArithmeticOverflow { row, column } => {
                write!(f, "partial sum overflow at row {row}, column {column}")
            }
        }
    }
}

impl std::error::Error for Error {}

/// A dense row-major matrix with validated ternary weights.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Matrix {
    rows: usize,
    columns: usize,
    weights: Vec<Weight>,
}

impl Matrix {
    /// Validate dimensions, count, then each weight in row-major order.
    ///
    /// Allocations use Rust's host allocator; allocation failure is not modeled
    /// as a recoverable simulator error.
    pub fn new(rows: usize, columns: usize, weights: Vec<i8>) -> Result<Self, Error> {
        if rows == 0 || columns == 0 {
            return Err(Error::ZeroDimension);
        }
        let expected = rows.checked_mul(columns).ok_or(Error::ShapeOverflow)?;
        if weights.len() != expected {
            return Err(Error::WeightCount {
                expected,
                actual: weights.len(),
            });
        }
        let weights = weights
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                Weight::try_from(value).map_err(|_| Error::InvalidWeight { index, value })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            rows,
            columns,
            weights,
        })
    }

    /// Evaluate with automatic host dispatch and checked prefix arithmetic.
    ///
    /// No partial output is returned on failure. Inputs and matrix are immutable.
    ///
    /// ```
    /// use trinarymatrix::{Error, Matrix};
    ///
    /// let matrix = Matrix::new(1, 3, vec![1, 0, -1])?;
    /// assert_eq!(matrix.infer(&[4, -2, 3])?, vec![1]);
    /// assert_eq!(
    ///     matrix.infer(&[4, -2]),
    ///     Err(Error::InputLength { expected: 3, actual: 2 }),
    /// );
    /// # Ok::<(), Error>(())
    /// ```
    pub fn infer(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.infer_with(Backend::Auto, input)
    }

    /// Choose the host kernel without doing inference.
    pub fn selected_backend(&self, input: &[i64]) -> Result<Backend, Error> {
        self.validate_input(input)?;
        #[cfg(target_arch = "aarch64")]
        {
            // The row-tail workload favored Rust, while assembly reduced the
            // cost of small 3x3 and checked wide-input workloads.
            let vector_shape = self.rows.is_multiple_of(4) && self.columns.is_multiple_of(32);
            if !vector_shape
                && (16..=16_777_215).contains(&self.columns)
                && input.iter().all(|&x| i8::try_from(x).is_ok())
            {
                return Ok(Backend::Rust);
            }
            Ok(Backend::Arm64)
        }
        #[cfg(target_arch = "x86_64")]
        {
            Ok(Backend::X86_64)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Ok(Backend::Rust)
        }
    }

    /// A forced backend never substitutes a different CPU architecture.
    pub fn infer_with(&self, backend: Backend, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.validate_input(input)?;
        let choice = if backend == Backend::Auto {
            self.selected_backend(input)?
        } else {
            backend
        };
        match choice {
            Backend::Reference => self.reference_infer(input),
            #[cfg(target_arch = "aarch64")]
            Backend::Rust => self.infer_fast_rust(input),
            #[cfg(not(target_arch = "aarch64"))]
            Backend::Rust => self.checked_portable(input),
            #[cfg(target_arch = "aarch64")]
            Backend::Arm64 => self.infer_asm(input),
            #[cfg(target_arch = "x86_64")]
            Backend::X86_64 => x86::infer(self, input),
            _ => Err(Error::UnsupportedBackend(choice)),
        }
    }

    /// Compatibility entry point for historical scalar measurements.
    #[deprecated(
        note = "use Matrix::infer for automatic CPU dispatch or Matrix::reference_infer for verification"
    )]
    pub fn infer_scalar(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.validate_input(input)?;
        self.checked_portable(input)
    }

    // Call only after input validation. This is also the checked fallback
    // for targets without a specialized Rust kernel.
    fn checked_portable(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        let mut output = Vec::with_capacity(self.rows);
        for (row, weights) in self.weights.chunks_exact(self.columns).enumerate() {
            let mut sum = 0_i64;
            for (column, (&weight, &activation)) in weights.iter().zip(input).enumerate() {
                sum = match weight {
                    Weight::Negative => sum.checked_sub(activation),
                    Weight::Zero => Some(sum),
                    Weight::Positive => sum.checked_add(activation),
                }
                .ok_or(Error::ArithmeticOverflow { row, column })?;
            }
            output.push(sum);
        }
        Ok(output)
    }

    /// Independent multiply-based host reference with the same prefix limits.
    ///
    /// Each product and sum is computed in `i128`, then the prefix is checked
    /// against `i64`. This deliberately does not call the add/sub/skip kernel.
    pub fn reference_infer(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.validate_input(input)?;
        let mut output = Vec::with_capacity(self.rows);
        for row in 0..self.rows {
            let mut sum = 0_i128;
            for (column, &activation) in input.iter().enumerate() {
                let weight = self.weights[row * self.columns + column].value();
                sum += i128::from(weight) * i128::from(activation);
                if i64::try_from(sum).is_err() {
                    return Err(Error::ArithmeticOverflow { row, column });
                }
            }
            output.push(i64::try_from(sum).map_err(|_| Error::ArithmeticOverflow {
                row,
                column: self.columns - 1,
            })?);
        }
        Ok(output)
    }

    fn validate_input(&self, input: &[i64]) -> Result<(), Error> {
        if input.len() != self.columns {
            return Err(Error::InputLength {
                expected: self.columns,
                actual: input.len(),
            });
        }
        Ok(())
    }
}

#[cfg(target_arch = "aarch64")]
mod arm64;
#[cfg(target_arch = "x86_64")]
mod x86;
