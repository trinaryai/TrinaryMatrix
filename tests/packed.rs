//! Public host API checks against mathematical rows generated before packing.
use trinarymatrix::{Backend, Error, Matrix, PackedInput, PackedMatrix, MAX_PACKED_COLUMNS};

const BACKENDS: [Backend; 5] = [
    Backend::Reference,
    Backend::Rust,
    Backend::Arm64,
    Backend::X86_64,
    Backend::Auto,
];

#[test]
fn reject_bad_shapes_and_reserved_tags() {
    for (rows, columns) in [(0, 128), (1, 0)] {
        assert_eq!(
            PackedMatrix::new(rows, columns, vec![]),
            Err(Error::ZeroDimension)
        );
    }
    assert_eq!(
        PackedMatrix::new(usize::MAX, 128, vec![]),
        Err(Error::ShapeOverflow)
    );
    for actual in [63, 65] {
        assert_eq!(
            PackedMatrix::new(2, 128, vec![0; actual]),
            Err(Error::WeightCount {
                expected: 64,
                actual
            })
        );
    }
    assert_eq!(PackedInput::new(&[]).err(), Some(Error::PackedColumns(0)));
    for n in [1, 127, 129, 255, MAX_PACKED_COLUMNS + 128] {
        assert_eq!(
            PackedMatrix::new(1, n, vec![]),
            Err(Error::PackedColumns(n))
        );
        assert_eq!(
            PackedInput::new(&vec![0; n]).err(),
            Some(Error::PackedColumns(n))
        );
    }
    // Test all four bit pairs and ensure the first offending octet is reported.
    for shift in [0, 2, 4, 6] {
        let mut bytes = vec![0x55; 64];
        bytes[47] |= 3 << shift;
        bytes[63] = 0xff;
        assert_eq!(
            PackedMatrix::new(2, 128, bytes),
            Err(Error::InvalidPackedTag { byte: 47 })
        );
    }
}

#[test]
fn apply_rejects_before_writing() {
    let matrix = PackedMatrix::new(3, 128, vec![0xaa; 96]).unwrap();
    let x = PackedInput::new(&[127; 128]).unwrap();
    let wrong_width = PackedInput::new(&[-128; 256]).unwrap();
    for backend in BACKENDS {
        let mut out = [i32::MIN; 4];
        assert_eq!(
            matrix.apply(backend, wrong_width, &mut out[..3]),
            Err(Error::InputLength {
                expected: 128,
                actual: 256
            })
        );
        assert_eq!(out, [i32::MIN; 4]);
        for actual in [0, 2, 4] {
            assert_eq!(
                matrix.apply(backend, x, &mut out[..actual]),
                Err(Error::OutputLength {
                    expected: 3,
                    actual
                })
            );
            assert_eq!(out, [i32::MIN; 4]);
        }
        if !backend.available() {
            assert_eq!(
                matrix.apply(backend, x, &mut out[..3]),
                Err(Error::UnsupportedBackend(backend))
            );
            assert_eq!(out, [i32::MIN; 4]);
        }
    }
}

#[test]
fn packed_backends_match_unpacked_dot_products() {
    for columns in [128, 2560, 6912] {
        let source: Vec<i8> = (0..=columns)
            .map(|i| (i * 79 + i / 11 + i / 131) as i8)
            .collect();
        let values = &source[1..];
        let x = PackedInput::new(values).unwrap();
        assert_eq!(x.values(), values);
        assert_eq!(x.sum(), values.iter().copied().map(i32::from).sum::<i32>());
        for rows in [1, 4, 7, 9] {
            let mut bytes = Vec::new();
            let mut expected = Vec::new();
            for row in 0..rows {
                let weights: Vec<i8> = (0..columns)
                    .map(|i| ((i * 17 + row * 11 + i / (row + 3) + i / 127) % 3) as i8 - 1)
                    .collect();
                let dot: i64 = weights
                    .iter()
                    .zip(values)
                    .map(|(&w, &v)| i64::from(w) * i64::from(v))
                    .sum();
                expected.push(i32::try_from(dot).unwrap());
                for block in weights.as_chunks::<128>().0 {
                    for (j, &first) in block[..32].iter().enumerate() {
                        let mut byte = (first + 1) as u8;
                        for plane in block[32..].as_chunks::<32>().0 {
                            byte = (byte << 2) | (plane[j] + 1) as u8;
                        }
                        bytes.push(byte);
                    }
                }
            }
            let matrix = PackedMatrix::new(rows, columns, bytes.clone()).unwrap();
            assert_eq!((matrix.rows(), matrix.columns()), (rows, columns));
            assert_eq!(matrix.as_bytes(), bytes);
            assert_eq!(matrix.infer(values).unwrap(), expected);
            for backend in BACKENDS.into_iter().filter(|b| b.available()) {
                let mut out = vec![i32::MAX; rows + 2];
                matrix.apply(backend, x, &mut out[1..=rows]).unwrap();
                assert_eq!(&out[1..=rows], expected, "{backend:?} {rows}x{columns}");
                assert_eq!((out[0], out[rows + 1]), (i32::MAX, i32::MAX));
            }
        }
    }
}

#[test]
fn largest_packed_width_at_signed_extremes() {
    let n = MAX_PACKED_COLUMNS;
    assert_eq!(n, 8_388_480);
    // All positive weights maximize the uncorrected product magnitude.
    let matrix = PackedMatrix::new(1, n, vec![0xaa; n / 4]).unwrap();
    for v in [i8::MIN, i8::MAX] {
        let values = vec![v; n];
        let x = PackedInput::new(&values).unwrap();
        let expected = i32::from(v) * n as i32;
        assert_eq!(x.sum(), expected);
        for backend in BACKENDS.into_iter().filter(|b| b.available()) {
            let mut out = [0];
            matrix.apply(backend, x, &mut out).unwrap();
            assert_eq!(out, [expected], "{backend:?} {v}");
        }
    }
}

#[test]
fn dense_backends_preserve_first_overflow_and_minimum_subtraction() {
    // The third term would cancel the overflow in the second row.
    let matrix = Matrix::new(3, 3, vec![0, 0, 0, 1, 1, -1, -1, 0, 0]).unwrap();
    let subtract = Matrix::new(1, 2, vec![1, -1]).unwrap();
    for backend in BACKENDS.into_iter().filter(|b| b.available()) {
        for input in [[i64::MAX, 1, 1], [i64::MIN, -1, -1]] {
            assert_eq!(
                matrix.infer_with(backend, &input),
                Err(Error::ArithmeticOverflow { row: 1, column: 1 }),
                "{backend:?}"
            );
        }
        assert_eq!(
            subtract.infer_with(backend, &[-1, i64::MIN]),
            Ok(vec![i64::MAX])
        );
        assert_eq!(
            subtract.infer_with(backend, &[0, i64::MIN]),
            Err(Error::ArithmeticOverflow { row: 0, column: 1 })
        );
    }
}
