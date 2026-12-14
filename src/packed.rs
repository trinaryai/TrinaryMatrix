//! Interleaved 2-bit host format for quantized projections. This representation
//! is separate from the Word33 guest layout. No unsafe calls on untrusted sizes.
use super::{Backend, Error};

/// At most 256 in absolute value per uncorrected product, including tag 2 × −128.
pub const MAX_PACKED_COLUMNS: usize = (i32::MAX as usize / 256 / 128) * 128;

fn check_width(n: usize) -> Result<(), Error> {
    if n == 0 || n > MAX_PACKED_COLUMNS || !n.is_multiple_of(128) {
        return Err(Error::PackedColumns(n));
    }
    Ok(())
}

/// Compute the offset once, then share the immutable vector across row shards.
#[derive(Clone, Copy)]
pub struct PackedInput<'a> {
    values: &'a [i8],
    sum: i32,
}
impl<'a> PackedInput<'a> {
    pub fn new(values: &'a [i8]) -> Result<Self, Error> {
        check_width(values.len())?;
        let sum = values.iter().map(|&v| i32::from(v)).sum();
        Ok(Self { values, sum })
    }
    pub fn values(self) -> &'a [i8] {
        self.values
    }
    pub fn sum(self) -> i32 {
        self.sum
    }
}

/// Validated row-major two-bit weights. Groups of 128 terms occupy 32 octets.
/// Octet j stores terms j, j+32, j+64, j+96 from most to least significant.
/// Tags 0, 1 and 2 stand for −1, 0 and 1. No padding or scale bytes are allowed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedMatrix {
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}
impl PackedMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<u8>) -> Result<Self, Error> {
        if rows == 0 || cols == 0 {
            return Err(Error::ZeroDimension);
        }
        check_width(cols)?;
        let expected = rows.checked_mul(cols / 4).ok_or(Error::ShapeOverflow)?;
        if data.len() != expected {
            return Err(Error::WeightCount {
                expected,
                actual: data.len(),
            });
        }
        if let Some(byte) = data.iter().position(|&b| b & (b >> 1) & 0x55 != 0) {
            return Err(Error::InvalidPackedTag { byte });
        }
        Ok(Self { rows, cols, data })
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn columns(&self) -> usize {
        self.cols
    }
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }
    /// Multiply and write all rows. Validate the entire request before storing.
    pub fn apply(
        &self,
        backend: Backend,
        x: PackedInput<'_>,
        out: &mut [i32],
    ) -> Result<(), Error> {
        if x.values.len() != self.cols {
            return Err(Error::InputLength {
                expected: self.cols,
                actual: x.values.len(),
            });
        }
        if out.len() != self.rows {
            return Err(Error::OutputLength {
                expected: self.rows,
                actual: out.len(),
            });
        }
        if !backend.available() {
            return Err(Error::UnsupportedBackend(backend));
        }
        match backend {
            Backend::Reference => self.reference(x.values, out),
            #[cfg(target_arch = "aarch64")]
            Backend::Auto | Backend::Arm64
                if std::arch::is_aarch64_feature_detected!("dotprod") =>
            {
                // SAFETY: The validated allocation spans exactly rows * columns/4
                // bytes. Inputs, rows and sizes are nonempty and outputs disjoint.
                unsafe {
                    arm::tm_packed(
                        self.data.as_ptr(),
                        x.values.as_ptr(),
                        out.as_mut_ptr(),
                        self.rows,
                        self.cols,
                        x.sum,
                    );
                }
            }
            #[cfg(target_arch = "aarch64")]
            Backend::Rust if std::arch::is_aarch64_feature_detected!("dotprod") => {
                // SAFETY: Feature checked here. Layout validated in new and apply.
                unsafe {
                    arm::rust(&self.data, x, out);
                }
            }
            #[cfg(target_arch = "x86_64")]
            Backend::Auto | Backend::X86_64 => super::x86::packed(&self.data, x.values, x.sum, out),
            _ => self.portable(x, out),
        }
        Ok(())
    }
    pub fn infer(&self, input: &[i8]) -> Result<Vec<i32>, Error> {
        let x = PackedInput::new(input)?;
        let mut out = vec![0; self.rows];
        self.apply(Backend::Auto, x, &mut out)?;
        Ok(out)
    }
    fn reference(&self, x: &[i8], out: &mut [i32]) {
        for (row, y) in self.data.chunks_exact(self.cols / 4).zip(out) {
            let mut sum = 0i64;
            for (i, &v) in x.iter().enumerate() {
                let raw = row[i / 128 * 32 + i % 32];
                let tag = (raw >> (6 - 2 * ((i / 32) % 4))) & 3;
                sum += (i64::from(tag) - 1) * i64::from(v);
            }
            *y = sum as i32;
        }
    }
    fn portable(&self, x: PackedInput<'_>, out: &mut [i32]) {
        for (row, y) in self.data.chunks_exact(self.cols / 4).zip(out) {
            let mut total = 0i32;
            for (tags, a) in row
                .as_chunks::<32>()
                .0
                .iter()
                .zip(x.values.as_chunks::<128>().0)
            {
                for (j, &b) in tags.iter().enumerate() {
                    total += i32::from(b >> 6) * i32::from(a[j])
                        + i32::from((b >> 4) & 3) * i32::from(a[32 + j])
                        + i32::from((b >> 2) & 3) * i32::from(a[64 + j])
                        + i32::from(b & 3) * i32::from(a[96 + j]);
                }
            }
            *y = total - x.sum;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::PackedInput;
    use std::arch::{aarch64::*, global_asm};
    global_asm!(include_str!("packed_arm64.s"), options(raw));
    unsafe extern "C" {
        #[cfg_attr(not(target_vendor = "apple"), link_name = "_tm_packed")]
        pub(super) fn tm_packed(
            w: *const u8,
            x: *const i8,
            y: *mut i32,
            rows: usize,
            cols: usize,
            offset: i32,
        );
    }
    #[target_feature(enable = "dotprod")]
    pub(super) unsafe fn rust(data: &[u8], x: PackedInput<'_>, out: &mut [i32]) {
        let mask = vdupq_n_u8(3);
        for (row, y) in data.chunks_exact(x.values.len() / 4).zip(out) {
            let mut acc = [vdupq_n_s32(0); 4];
            for (tags, v) in row
                .as_chunks::<32>()
                .0
                .iter()
                .zip(x.values.as_chunks::<128>().0)
            {
                // SAFETY: Groups contain exactly 32 packed and 128 input bytes.
                unsafe {
                    for h in [0, 16] {
                        let b = vld1q_u8(tags.as_ptr().add(h));
                        let planes = [
                            vshrq_n_u8::<6>(b),
                            vandq_u8(vshrq_n_u8::<4>(b), mask),
                            vandq_u8(vshrq_n_u8::<2>(b), mask),
                            vandq_u8(b, mask),
                        ];
                        for (j, p) in planes.into_iter().enumerate() {
                            acc[j] = vdotq_s32(
                                acc[j],
                                vreinterpretq_s8_u8(p),
                                vld1q_s8(v.as_ptr().add(j * 32 + h)),
                            );
                        }
                    }
                }
            }
            *y = vaddvq_s32(vaddq_s32(
                vaddq_s32(acc[0], acc[1]),
                vaddq_s32(acc[2], acc[3]),
            )) - x.sum;
        }
    }
}
