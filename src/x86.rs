//! Host x86-64 kernels. Inline operands let the compiler preserve the platform ABI.
use super::{Error, Matrix, Weight};
use std::arch::asm;

// Even a prefix of *raw tags* times activations fits in i32 at this bound.
// PMADDUBSW cannot saturate: each adjacent pair has magnitude at most 512.
const MAX_RAW_TERMS: usize = i32::MAX as usize / 256;

pub(super) fn infer(m: &Matrix, x: &[i64]) -> Result<Vec<i64>, Error> {
    m.validate_input(x)?;
    let mut out = Vec::with_capacity(m.rows);
    if (16..=MAX_RAW_TERMS).contains(&x.len())
        && is_x86_feature_detected!("ssse3")
        && x.iter().all(|&v| i8::try_from(v).is_ok())
    {
        let bytes: Vec<i8> = x.iter().map(|&v| v as i8).collect();
        let offset: i32 = bytes.iter().map(|&v| i32::from(v)).sum();
        for row in m.weights.chunks_exact(m.columns) {
            // SAFETY: SSSE3 was detected and each row matches the admitted input length.
            let raw = unsafe { raw_tags(row, &bytes) };
            out.push(i64::from(raw - offset));
        }
    } else {
        for (row, tags) in m.weights.chunks_exact(m.columns).enumerate() {
            let sum =
                checked(tags, x).map_err(|column| Error::ArithmeticOverflow { row, column })?;
            out.push(sum);
        }
    }
    Ok(out)
}

fn checked(tags: &[Weight], x: &[i64]) -> Result<i64, usize> {
    assert!(!x.is_empty() && tags.len() == x.len());
    let column: usize;
    let sum: i64;
    // SAFETY: both loads use an index in 0..len. OF is tested immediately after
    // each add/sub. Subtract directly so that MIN need never be negated.
    unsafe {
        asm!(
            "xor {index:e}, {index:e}",
            "xor {sum:e}, {sum:e}",
            "2:",
            "movzx {tag:e}, byte ptr [{tags} + {index}]",
            "cmp {tag:e}, 1",
            "je 4f",
            "jb 3f",
            "add {sum}, qword ptr [{x} + {index} * 8]",
            "jo 5f",
            "jmp 4f",
            "3:",
            "sub {sum}, qword ptr [{x} + {index} * 8]",
            "jo 5f",
            "4:",
            "inc {index}",
            "cmp {index}, {len}",
            "jb 2b",
            "5:",
            tags = in(reg) tags.as_ptr(),
            x = in(reg) x.as_ptr(),
            len = in(reg) x.len(),
            index = out(reg) column,
            sum = out(reg) sum,
            tag = out(reg) _,
            options(nostack, readonly),
        );
    }
    if column == x.len() {
        Ok(sum)
    } else {
        Err(column)
    }
}

#[target_feature(enable = "ssse3")]
unsafe fn raw_tags(tags: &[Weight], x: &[i8]) -> i32 {
    let end = x.len() / 16 * 16;
    let mut sum: i32;
    // SAFETY: caller supplies matching slices of length >=16. Each load reads
    // one complete 16-byte chunk. The tail is handled separately below.
    unsafe {
        asm!(
            "pxor xmm0, xmm0",
            "pcmpeqw xmm1, xmm1",
            "psrlw xmm1, 15",
            "xor {i:e}, {i:e}",
            "2:",
            "movdqu xmm2, [{tags} + {i}]",
            "movdqu xmm3, [{x} + {i}]",
            "pmaddubsw xmm2, xmm3",
            "pmaddwd xmm2, xmm1",
            "paddd xmm0, xmm2",
            "add {i}, 16",
            "cmp {i}, {end}",
            "jb 2b",
            "phaddd xmm0, xmm0",
            "phaddd xmm0, xmm0",
            "movd {sum:e}, xmm0",
            tags = in(reg) tags.as_ptr(),
            x = in(reg) x.as_ptr(),
            end = in(reg) end,
            i = out(reg) _,
            sum = lateout(reg) sum,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
            options(nostack, readonly),
        );
    }
    for (&tag, &v) in tags[end..].iter().zip(&x[end..]) {
        sum += i32::from(tag as u8) * i32::from(v);
    }
    sum
}

pub(super) fn packed(weights: &[u8], x: &[i8], offset: i32, out: &mut [i32]) {
    assert!((128..=MAX_RAW_TERMS).contains(&x.len()) && x.len().is_multiple_of(128));
    let stride = x.len() / 4;
    assert_eq!(out.len().checked_mul(stride), Some(weights.len()));
    let rows = weights.chunks_exact(stride).zip(out);
    if is_x86_feature_detected!("ssse3") {
        for (row, dst) in rows {
            // SAFETY: checked dimensions give four activations per byte and at
            // least one complete block. The caller validates all packed tags.
            *dst = unsafe { raw_packed(row, x) } - offset;
        }
    } else {
        for (row, dst) in rows {
            let mut sum = 0;
            for (block, values) in row.as_chunks::<32>().0.iter().zip(x.as_chunks::<128>().0) {
                for (shift, plane) in [6, 4, 2, 0].into_iter().zip(values.as_chunks::<32>().0) {
                    for (&byte, &v) in block.iter().zip(plane) {
                        sum += (i32::from((byte >> shift) & 3) - 1) * i32::from(v);
                    }
                }
            }
            *dst = sum;
        }
    }
}

// Each word shift moves two adjacent bytes at once. The mask removes any
// spill from the high byte before the unsigned tag × signed input multiply.
macro_rules! plane {
    ($shift:literal, $offset:literal) => {
        concat!(
            "movdqa xmm3, xmm2\n",
            "psrlw xmm3, ",
            $shift,
            "\n",
            "pand xmm3, xmm4\n",
            "movdqu xmm5, [{x} + {col} + ",
            $offset,
            "]\n",
            "pmaddubsw xmm3, xmm5\n",
            "pmaddwd xmm3, xmm1\n",
            "paddd xmm0, xmm3"
        )
    };
}

#[target_feature(enable = "ssse3")]
unsafe fn raw_packed(row: &[u8], x: &[i8]) -> i32 {
    let sum: i32;
    // SAFETY: per 32-byte block, read halves at offsets 0 and 16. Each
    // activation plane is 32 bytes wide, so the last load ends at byte 127.
    unsafe {
        asm!(
            "pxor xmm0, xmm0",
            "pcmpeqw xmm1, xmm1",
            "psrlw xmm1, 15",
            "mov {i:e}, 0x03030303",
            "movd xmm4, {i:e}",
            "pshufd xmm4, xmm4, 0",
            "xor {i:e}, {i:e}",
            "xor {col:e}, {col:e}",
            "2:",
            "movdqu xmm2, [{row} + {i}]",
            plane!(6, 0),
            plane!(4, 32),
            plane!(2, 64),
            plane!(0, 96),
            "add {i}, 16",
            "add {col}, 16",
            "test {i}, 16",
            "jnz 2b",
            "add {col}, 96",
            "cmp {i}, {len}",
            "jb 2b",
            "phaddd xmm0, xmm0",
            "phaddd xmm0, xmm0",
            "movd {sum:e}, xmm0",
            row = in(reg) row.as_ptr(),
            x = in(reg) x.as_ptr(),
            len = in(reg) row.len(),
            i = out(reg) _,
            col = out(reg) _,
            sum = lateout(reg) sum,
            out("xmm0") _, out("xmm1") _, out("xmm2") _, out("xmm3") _,
            out("xmm4") _, out("xmm5") _,
            options(nostack, readonly),
        );
    }
    sum
}

#[cfg(test)]
mod tests {
    #[test]
    fn packed_unaligned_planes_and_signed_extremes() {
        let n = 3 * 128;
        let mut bytes = vec![0; 1 + 5 * n / 4];
        let x: Vec<i8> = (0..=n).map(|i| (i * 79) as i8).collect();
        let mut expected = [0; 5];
        for (row, sum) in expected.iter_mut().enumerate() {
            for (col, &v) in x[1..].iter().enumerate() {
                let tag = if row < 3 {
                    row
                } else {
                    (col + col / 13 + row) % 3
                };
                let index = row * (n / 4) + col / 128 * 32 + col % 32;
                bytes[1 + index] |= (tag as u8) << (6 - 2 * (col / 32 % 4));
                *sum += (tag as i32 - 1) * i32::from(v);
            }
        }
        let mut got = [0; 5];
        super::packed(
            &bytes[1..],
            &x[1..],
            x[1..].iter().map(|&n| i32::from(n)).sum(),
            &mut got,
        );
        assert_eq!(got, expected);
        super::packed(&[0xaa; 32], &[-128; 128], -128 * 128, &mut got[..1]);
        assert_eq!(got[0], -128 * 128);
    }
}
