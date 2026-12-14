//! Differential checks for the two host fast paths against the original APIs.
#![cfg(target_arch = "aarch64")]

use trinarymatrix::{Error, Matrix};

fn compare(matrix: &Matrix, input: &[i64]) {
    let expected = matrix.reference_infer(input);
    #[expect(deprecated, reason = "compare the archived scalar algorithm")]
    let original = matrix.infer_scalar(input);
    assert_eq!(original, expected, "original");
    assert_eq!(matrix.infer_fast_rust(input), expected, "optimized Rust");
    assert_eq!(matrix.infer_asm(input), expected, "assembly");
}

#[test]
fn exhaustive_small_matrices_and_integer_limits() {
    // 729 matrices times 125 vectors, as in the original differential suite.
    for mut code in 0..3_usize.pow(6) {
        let weights = (0..6)
            .map(|_| {
                let w = (code % 3) as i8 - 1;
                code /= 3;
                w
            })
            .collect();
        let matrix = Matrix::new(2, 3, weights).unwrap();
        for a in -2..=2 {
            for b in -2..=2 {
                for c in -2..=2 {
                    compare(&matrix, &[a, b, c]);
                }
            }
        }
    }
    let limits = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    for left in -1..=1 {
        for right in -1..=1 {
            let matrix = Matrix::new(1, 2, vec![left, right]).unwrap();
            for a in limits {
                for b in limits {
                    compare(&matrix, &[a, b]);
                }
            }
        }
    }
}

#[test]
fn vector_tails_row_strides_and_signed_byte_limits() {
    // Each slice starts eight bytes off a 16-byte boundary but is aligned for i64.
    #[repr(align(16))]
    struct Buffer([i64; 258]);
    let mut buf = Buffer([0; 258]);
    for (i, v) in buf.0.iter_mut().enumerate() {
        *v = ((i * 37) % 256) as i64 - 128;
    }
    for columns in 1..=257 {
        let input = &buf.0[1..=columns];
        let weights = (0..columns * 9)
            .map(|i| ((i * 17 + i / 5 + i / columns) % 3) as i8 - 1)
            .collect();
        let matrix = Matrix::new(9, columns, weights).unwrap();
        compare(&matrix, input);
        for last in [-129, -128, 127, 128, 256, 1_i64 << 40] {
            let mut changed = input.to_vec();
            changed[columns - 1] = last;
            compare(&matrix, &changed);
        }
    }
}

#[test]
fn prefix_errors_preserve_location_and_inputs() {
    let columns = 133;
    for c in [1, 15, 16, 31, 32, 63, 64, 127, 128, 131] {
        // The first two rows succeed. A later term would cancel the overflowing
        // prefix of row 2. For i64::MIN, row 3 would fault at column 0 if reached.
        let mut weights = vec![0; columns * 4];
        weights[0] = 1;
        weights[columns + c] = 1;
        weights[2 * columns] = 1;
        weights[2 * columns + c] = 1;
        weights[2 * columns + c + 1] = -1;
        weights[3 * columns] = -1;
        let matrix = Matrix::new(4, columns, weights).unwrap();
        let saved = matrix.clone();
        for (first, delta) in [(i64::MAX, 1), (i64::MIN, -1)] {
            let mut input = vec![0; columns];
            input[0] = first;
            input[c] = delta;
            input[c + 1] = delta;
            let before = input.clone();
            let error = Err(Error::ArithmeticOverflow { row: 2, column: c });
            assert_eq!(matrix.infer_asm(&input), error);
            assert_eq!(matrix.infer_fast_rust(&input), error);
            assert_eq!(input, before);
            assert_eq!(matrix, saved);
        }
        compare(&matrix, &vec![3; columns]);
    }
}

#[test]
fn length_errors_precede_reads_and_arithmetic() {
    let matrix = Matrix::new(3, 65, vec![-1; 195]).unwrap();
    for actual in [0, 1, 64, 66, 129] {
        let input = vec![i64::MIN; actual];
        let err = Err(Error::InputLength {
            expected: 65,
            actual,
        });
        assert_eq!(matrix.infer_asm(&input), err);
        assert_eq!(matrix.infer_fast_rust(&input), err);
    }
}

#[test]
fn large_dense_signed_projection_and_reuse() {
    let (rows, columns) = (640, 2560);
    let mut state = 17_u32;
    let weights = (0..rows * columns)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 3) as i8 - 1
        })
        .collect();
    let matrix = Matrix::new(rows, columns, weights).unwrap();
    let saved = matrix.clone();
    let mut input = vec![-128; columns];
    for value in [-128, 127, 0, -129, 128] {
        input.fill(value);
        compare(&matrix, &input);
        assert!(input.iter().all(|&x| x == value));
        assert_eq!(matrix, saved);
    }
}

#[test]
fn exceeds_signed_32_bit_accumulation() {
    // 2^24 × 128 is exactly one past i32::MAX. An unchecked horizontal
    // reduction of byte products in 32 bits would return the wrong sign.
    let limit = 1 << 24;
    let input = vec![-128; limit];
    for columns in [limit - 1, limit] {
        let matrix = Matrix::new(1, columns, vec![-1; columns]).unwrap();
        let expected = Ok(vec![columns as i64 * 128]);
        assert_eq!(matrix.infer_asm(&input[..columns]), expected);
        assert_eq!(matrix.infer_fast_rust(&input[..columns]), expected);
    }
}

#[test]
fn three_by_three_and_four_row_dispatch() {
    let matrix = Matrix::new(3, 3, vec![1, -1, 0, -1, 1, 1, 1, 0, -1]).unwrap();
    compare(&matrix, &[4, -2, 3]);
    let edge = 1i64 << 61;
    compare(&matrix, &[-edge, edge, edge]);
    compare(&matrix, &[edge + 1, -edge, edge]);
    compare(&matrix, &[i64::MIN, 1, 1]);
    for rows in [4, 8, 12, 65] {
        for columns in [32, 64, 96, 256, 1024, 2560] {
            let tags = (0..rows * columns)
                .map(|i| ((i * 7 + i / 13) % 3) as i8 - 1)
                .collect();
            let matrix = Matrix::new(rows, columns, tags).unwrap();
            compare(&matrix, &vec![-128; columns]);
            let v: Vec<_> = (0..columns).map(|i| (i * 29) as i8 as i64).collect();
            compare(&matrix, &v);
        }
    }
}
