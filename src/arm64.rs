//! AArch64 implementations. Both operate on the very same matrix as
//! Matrix::infer. Weight has byte tags 0,1,2, so the math weight is tag - 1.
use super::{Error, Matrix, Weight};
use std::arch::{aarch64::*, global_asm, is_aarch64_feature_detected};

global_asm!(include_str!("matrix_arm64.s"), options(raw));

unsafe extern "C" {
    #[cfg_attr(not(target_vendor = "apple"), link_name = "_tm_three")]
    fn tm_three(tags: *const Weight, input: *const i64, out: *mut i64);
    #[cfg_attr(not(target_vendor = "apple"), link_name = "_tm_four")]
    fn tm_four(
        tags: *const Weight,
        input: *const i8,
        out: *mut i64,
        rows: usize,
        cols: usize,
        offset: i64,
    );
    #[cfg_attr(not(target_vendor = "apple"), link_name = "_tm_checked")]
    fn tm_checked(
        tags: *const Weight,
        input: *const i64,
        out: *mut i64,
        rows: usize,
        cols: usize,
    ) -> usize;
    #[cfg_attr(not(target_vendor = "apple"), link_name = "_tm_bytes")]
    fn tm_bytes(tags: *const Weight, input: *const i8, out: *mut i64, rows: usize, cols: usize);
}

// Even the sum of absolute products is <= 128*N. This also bounds every
// prefix, lane and horizontal intermediate. No cancellation can mask a fault.
const MAX_BYTE_COLS: usize = i32::MAX as usize / 128;

impl Matrix {
    /// ARM64 assembly, with checked scalar arithmetic outside the SIMD domain.
    pub fn infer_asm(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.arm::<true>(input)
    }

    /// Same dispatch and input conversion as infer_asm, using Rust intrinsics.
    pub fn infer_fast_rust(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.arm::<false>(input)
    }

    fn arm<const ASM: bool>(&self, input: &[i64]) -> Result<Vec<i64>, Error> {
        self.validate_input(input)?;
        let mut out = Vec::<i64>::with_capacity(self.rows);
        let tags = self.weights.as_ptr();
        if self.columns == 3 && self.rows == 3 && input.iter().all(|&v| v.unsigned_abs() <= 1 << 61)
        {
            // Every partial sum (including the three-tag correction) is
            // bounded by 3 * 2^61. This case accepts arbitrary 3x3 weights.
            if ASM {
                // SAFETY: Exactly nine tags, three inputs and three free slots.
                unsafe {
                    tm_three(tags, input.as_ptr(), out.as_mut_ptr());
                    out.set_len(3);
                }
            } else {
                for w in self.weights.as_chunks::<3>().0 {
                    out.push(
                        i64::from(w[0].value()) * input[0]
                            + i64::from(w[1].value()) * input[1]
                            + i64::from(w[2].value()) * input[2],
                    );
                }
            }
        } else if (16..=MAX_BYTE_COLS).contains(&self.columns)
            && is_aarch64_feature_detected!("dotprod")
            && input.iter().all(|&a| (-128..=127).contains(&a))
        {
            let narrow: Vec<i8> = input.iter().map(|&a| a as i8).collect();
            // SAFETY: Matrix construction proved the nonzero row/column product
            // and tag count. Input has exactly cols bytes. Both kernels write
            // exactly rows i64s in this distinct allocation, including tails.
            // This dispatch checks the required CPU feature and arithmetic bound.
            unsafe {
                if self.rows.is_multiple_of(4) && self.columns.is_multiple_of(32) {
                    let offset: i64 = narrow.iter().map(|&x| i64::from(x)).sum();
                    if ASM {
                        tm_four(
                            tags,
                            narrow.as_ptr(),
                            out.as_mut_ptr(),
                            self.rows,
                            self.columns,
                            offset,
                        );
                    } else {
                        dot_four(&self.weights, &narrow, out.as_mut_ptr(), offset);
                    }
                } else if ASM {
                    tm_bytes(
                        tags,
                        narrow.as_ptr(),
                        out.as_mut_ptr(),
                        self.rows,
                        self.columns,
                    );
                } else {
                    dot_rows(&self.weights, &narrow, out.as_mut_ptr());
                }
                out.set_len(self.rows);
            }
        } else if ASM {
            // SAFETY: Same shape and distinct storage protections. A return
            // below weights.len() identifies the first faulting element.
            // The partial buffer is never exposed on that path.
            let end = unsafe {
                tm_checked(
                    tags,
                    input.as_ptr(),
                    out.as_mut_ptr(),
                    self.rows,
                    self.columns,
                )
            };
            if end < self.weights.len() {
                return Err(Error::ArithmeticOverflow {
                    row: end / self.columns,
                    column: end % self.columns,
                });
            }
            // SAFETY: The assembly returns the full length only after all stores.
            unsafe { out.set_len(self.rows) };
        } else {
            for (row, weights) in self.weights.chunks_exact(self.columns).enumerate() {
                let mut sum = 0i64;
                for (column, (&w, &x)) in weights.iter().zip(input).enumerate() {
                    // Negating i64::MIN must be done after widening.
                    let next = i128::from(sum) + i128::from(w.value()) * i128::from(x);
                    sum = i64::try_from(next)
                        .map_err(|_| Error::ArithmeticOverflow { row, column })?;
                }
                out.push(sum);
            }
        }
        Ok(out)
    }
}

#[target_feature(enable = "dotprod")]
unsafe fn dot_rows(weights: &[Weight], input: &[i8], out: *mut i64) {
    let one = vdupq_n_s8(1);
    for (r, row) in weights.chunks_exact(input.len()).enumerate() {
        let mut acc = [vdupq_n_s32(0); 4];
        let mut i = 0;
        let dot = |s, i| {
            // SAFETY: Called only with a full 16-byte chunk in both slices.
            // Weight is repr(u8). All tags are in 0..=2. Loads may be unaligned.
            unsafe {
                let raw = vld1q_s8(row.as_ptr().add(i).cast());
                vdotq_s32(s, vsubq_s8(raw, one), vld1q_s8(input.as_ptr().add(i)))
            }
        };
        while i + 64 <= row.len() {
            for (j, a) in acc.iter_mut().enumerate() {
                *a = dot(*a, i + 16 * j);
            }
            i += 64;
        }
        let mut total = vaddq_s32(vaddq_s32(acc[0], acc[1]), vaddq_s32(acc[2], acc[3]));
        while i + 16 <= row.len() {
            total = dot(total, i);
            i += 16;
        }
        let mut sum = vaddvq_s32(total);
        for (&w, &x) in row[i..].iter().zip(&input[i..]) {
            sum += i32::from(w.value()) * i32::from(x);
        }
        // SAFETY: The caller supplies one vacant output slot per row.
        unsafe { out.add(r).write(i64::from(sum)) };
    }
}

// Operate directly on tags 0,1,2 and subtract sum(input) once per row.
// Each lane sees exactly N/4 products of magnitude <= 256, below 2^30
// in all. Widen the final horizontal reduction before removing the offset.
#[target_feature(enable = "dotprod")]
unsafe fn dot_four(weights: &[Weight], input: &[i8], out: *mut i64, offset: i64) {
    let n = input.len();
    for (g, group) in weights.chunks_exact(4 * n).enumerate() {
        let mut acc = [[vdupq_n_s32(0); 2]; 4];
        for i in (0..n).step_by(32) {
            // SAFETY: The caller requires a multiple of 32 columns and
            // complete groups of four rows. Both loads end inside each row.
            unsafe {
                let x = vld1q_s8(input.as_ptr().add(i));
                let y = vld1q_s8(input.as_ptr().add(i + 16));
                for (j, pair) in acc.iter_mut().enumerate() {
                    let tags = group.as_ptr().add(j * n + i).cast::<i8>();
                    pair[0] = vdotq_s32(pair[0], vld1q_s8(tags), x);
                    pair[1] = vdotq_s32(pair[1], vld1q_s8(tags.add(16)), y);
                }
            }
        }
        for (j, [a, b]) in acc.into_iter().enumerate() {
            let result = vaddlvq_s32(vaddq_s32(a, b)) - offset;
            // SAFETY: One distinct slot per row in the output allocation.
            unsafe { out.add(4 * g + j).write(result) };
        }
    }
}
