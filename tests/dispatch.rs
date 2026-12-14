//! Public dispatch policy and equivalence to the multiplication reference.
use trinarymatrix::{Backend, Error, Matrix, PackedInput, PackedMatrix};

#[test]
fn dense_default_selects_by_target_shape_and_range() {
    use Backend::{Arm64, Rust, X86_64};
    assert_eq!(Backend::default(), Backend::Auto);
    assert_eq!(Arm64.available(), cfg!(target_arch = "aarch64"));
    assert_eq!(X86_64.available(), cfg!(target_arch = "x86_64"));

    // Last input and expected AArch64 choice for each shape.
    for (rows, cols, last, arm) in [
        (3, 3, 1, Arm64),
        (1, 15, 127, Arm64),
        (1, 16, -128, Rust),
        (4, 32, 127, Arm64),
        (5, 32, 127, Rust),
        (4, 33, -128, Rust),
        (4, 33, -129, Arm64),
        (5, 32, 128, Arm64),
    ] {
        let m = Matrix::new(rows, cols, vec![1; rows * cols]).unwrap();
        let mut x = vec![1; cols];
        x[cols - 1] = last;
        let selected = if cfg!(target_arch = "aarch64") {
            arm
        } else if cfg!(target_arch = "x86_64") {
            X86_64
        } else {
            Rust
        };
        let expected = m.reference_infer(&x);
        assert_eq!(m.selected_backend(&x), Ok(selected));
        assert_eq!(m.infer(&x), expected);
        assert_eq!(m.infer_with(Backend::Auto, &x), expected);
        assert_eq!(m.infer_with(selected, &x), expected);
        #[expect(deprecated, reason = "legacy compatibility is covered explicitly")]
        let legacy = m.infer_scalar(&x);
        assert_eq!(legacy, expected);
    }
}

#[test]
fn dense_validation_precedes_dispatch_and_preserves_prefix_errors() {
    let m = Matrix::new(2, 3, vec![0, 0, 0, 1, 1, -1]).unwrap();
    let x = [i64::MAX, 1, 1];
    let short = &x[..2];
    let length = Error::InputLength {
        expected: 3,
        actual: 2,
    };
    assert_eq!(m.selected_backend(short), Err(length.clone()));
    let expected = m.reference_infer(&x);
    assert_eq!(
        expected,
        Err(Error::ArithmeticOverflow { row: 1, column: 1 })
    );
    assert_eq!(m.infer(&x), expected);
    for backend in [Backend::Arm64, Backend::X86_64] {
        assert_eq!(m.infer_with(backend, short), Err(length.clone()));
        if backend.available() {
            assert_eq!(m.infer_with(backend, &x), expected);
        } else {
            assert_eq!(
                m.infer_with(backend, &x),
                Err(Error::UnsupportedBackend(backend))
            );
        }
    }
}

#[test]
fn packed_default_reuses_one_input_across_distinct_matrices() {
    let mut x = [0_i8; 128];
    x[31] = -128;
    x[32] = 127;
    x[95] = 7;
    x[96] = -13;
    let prepared = PackedInput::new(&x).unwrap();
    assert_eq!(prepared.sum(), -7);
    // Each octet supplies one weight to each of the four 32-column planes.
    for (byte, planes, result) in [(0x18, [-1, 0, 1, -1], 148), (0x86, [1, -1, 0, 1], -268)] {
        let weights = planes.into_iter().flat_map(|w| [w; 32]).collect();
        let dense = Matrix::new(1, 128, weights).unwrap();
        assert_eq!(
            dense.reference_infer(&x.map(i64::from)),
            Ok(vec![i64::from(result)])
        );
        let packed = PackedMatrix::new(1, 128, vec![byte; 32]).unwrap();
        assert_eq!(packed.infer(&x), Ok(vec![result]));
        for backend in [
            Backend::Auto,
            Backend::Reference,
            Backend::Rust,
            Backend::Arm64,
            Backend::X86_64,
        ] {
            if backend.available() {
                let mut out = [i32::MIN];
                packed.apply(backend, prepared, &mut out).unwrap();
                assert_eq!(out, [result], "{backend:?}");
            }
        }
    }
}
