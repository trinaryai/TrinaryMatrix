#![cfg(target_arch = "x86_64")]

use trinarymatrix::{Backend, Error, Matrix};

fn compare(m: &Matrix, input: &[i64]) {
    assert_eq!(
        m.infer_with(Backend::X86_64, input),
        m.reference_infer(input)
    );
}

#[test]
fn x86_unaligned_rows_all_tails_and_wide_inputs() {
    let x: Vec<i64> = (0..=257).map(|i| i * 59 % 256 - 128).collect();
    for columns in 1..=257 {
        let weights = (0..7 * columns)
            .map(|i| ((i + i / 7 + i / columns) % 3) as i8 - 1)
            .collect();
        let m = Matrix::new(7, columns, weights).unwrap();
        let mut input = x[1..=columns].to_vec();
        compare(&m, &input);
        for v in [-129, 128, i64::MIN, i64::MAX] {
            input[columns - 1] = v;
            compare(&m, &input);
        }
    }
}

#[test]
fn x86_prefix_errors_and_length_validation() {
    let m = Matrix::new(3, 3, vec![0, 0, 0, 1, 1, -1, -1, 0, 0]).unwrap();
    for x in [[i64::MAX, 1, 1], [i64::MIN, -1, -1]] {
        assert_eq!(
            m.infer_with(Backend::X86_64, &x),
            Err(Error::ArithmeticOverflow { row: 1, column: 1 })
        );
        compare(&m, &x[..2]);
    }
    compare(&m, &[]);
    compare(&m, &[0; 4]);
    let limits = [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX - 1, i64::MAX];
    for left in -1..=1 {
        for right in -1..=1 {
            let m = Matrix::new(1, 2, vec![left, right]).unwrap();
            for a in limits {
                for b in limits {
                    compare(&m, &[a, b]);
                }
            }
        }
    }
}
