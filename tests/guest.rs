use trinarymatrix::{
    guest::{compile, CompileError, RAM_WORDS, WORD_MAX},
    Matrix,
};

#[test]
fn demo_reproduces_the_existing_program() {
    let m = Matrix::new(3, 3, vec![1, -1, 0, -1, 1, 1, 1, 0, -1]).unwrap();
    let p = compile(&m, &[4, -2, 3]).unwrap();
    let demo = include_str!("../examples/matrix3.tasm")
        .lines()
        .filter(|line| !line.starts_with(';'))
        .collect::<Vec<_>>();
    assert_eq!(p.assembly.lines().collect::<Vec<_>>(), demo);
    assert_eq!(p.memory, [4, -2, 3, -2, 11, -8, 0, 0, 0]);
    assert_eq!((p.output_start, p.output_len), (6, 3));
}

#[test]
fn packed_rows_restart_on_word_boundaries() {
    let mut weights = vec![1; 34];
    weights.extend([-1; 34]);
    let m = Matrix::new(2, 34, weights).unwrap();
    let p = compile(&m, &[0; 34]).unwrap();
    let max = i128::from(WORD_MAX);
    assert_eq!(&p.memory[34..], &[max, 1, -max, -1, 0, 0]);
    assert_eq!((p.output_start, p.output_len), (38, 2));
    assert!(p
        .assembly
        .contains("PDOTX r1, r0, r0, 0, 34, 36, 2, 34, 66\nSTORE r1, 39\n"));
}

#[test]
fn exact_capacity_and_first_rejected_shapes() {
    for (rows, columns) in [(1, 234), (121, 1)] {
        let m = Matrix::new(rows, columns, vec![0; rows * columns]).unwrap();
        let p = compile(&m, &vec![0; columns]).unwrap();
        assert_eq!(p.memory.len(), RAM_WORDS);
        assert_eq!(p.output_start + p.output_len, RAM_WORDS);
        assert_eq!(p.assembly.lines().count(), 2 * rows + 2);
    }
    for (rows, columns) in [(1, 235), (122, 1), (1, 243), (1, 730)] {
        let m = Matrix::new(rows, columns, vec![0; rows * columns]).unwrap();
        assert_eq!(
            compile(&m, &vec![0; columns]),
            Err(CompileError::Capacity { rows, columns })
        );
    }
}

#[test]
fn checks_length_then_word_range_and_leaves_result_fitting_to_store() {
    let m = Matrix::new(1, 2, vec![1, 1]).unwrap();
    assert_eq!(
        compile(&m, &[i64::MIN]),
        Err(CompileError::InputLength {
            expected: 2,
            actual: 1
        })
    );
    for value in [i64::MIN, -WORD_MAX - 1, WORD_MAX + 1, i64::MAX] {
        assert_eq!(
            compile(&m, &[0, value]),
            Err(CompileError::Activation { column: 1, value })
        );
    }
    let p = compile(&m, &[-WORD_MAX, WORD_MAX]).unwrap();
    let overflow = compile(&m, &[WORD_MAX, 1]).unwrap();
    assert_eq!(p.assembly, overflow.assembly);
    assert_eq!(overflow.memory[overflow.output_start], 0);
}
