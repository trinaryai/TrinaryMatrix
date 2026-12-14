//! Single-threaded, resident-matrix comparisons. Run the release example with
//! stdout redirected to samples.csv and stderr redirected to summary.txt.
//! Energy is macOS process CPU attribution. No wall power meter is involved.

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn main() {
    eprintln!("This benchmark requires Apple silicon and macOS.");
    std::process::exit(2);
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn main() {
    darwin::run();
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod darwin {
    #[cfg(trinary_pristine)]
    use pristine::Matrix as Original;
    use std::ffi::{c_int, c_void};
    use std::hint::black_box;
    use std::time::Instant;
    use trinarymatrix::Matrix;
    #[cfg(not(trinary_pristine))]
    use trinarymatrix::Matrix as Original;

    type Infer = fn(&Case, &[i64]) -> Vec<i64>;
    const METHODS: [(&str, Infer); 3] = [
        ("rust", |c, x| {
            #[cfg(trinary_pristine)]
            {
                c.original.infer(x).unwrap()
            }
            #[cfg(not(trinary_pristine))]
            {
                #[expect(deprecated, reason = "historical benchmark control only")]
                let original = c.original.infer_scalar(x);
                original.unwrap()
            }
        }),
        ("fast_rust", |c, x| c.matrix.infer_fast_rust(x).unwrap()),
        ("asm", |c, x| c.matrix.infer_asm(x).unwrap()),
    ];
    const ORDERS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [2, 1, 0],
        [1, 2, 0],
        [0, 2, 1],
        [2, 0, 1],
        [1, 0, 2],
    ];
    const ROUNDS: usize = 2 * ORDERS.len();

    fn energy() -> Option<u64> {
        // Darwin libproc.h and sys/resource.h. The V6 payload has a 16-byte
        // UUID and 56 u64 fields including reserved slots. ri_energy_nj follows
        // 40 u64 fields at byte 336. ri_penergy_nj is a subset, never added.
        unsafe extern "C" {
            fn proc_pid_rusage(pid: c_int, flavor: c_int, buf: *mut *mut c_void) -> c_int;
        }
        const RUSAGE_INFO_V6: c_int = 6;
        let mut info = [0u64; 58];
        let pid = c_int::try_from(std::process::id()).ok()?;
        // SAFETY: For flavor 6 this API copies 464 bytes directly into the
        // supplied buffer, which is aligned, writable and live for the call.
        let rc = unsafe { proc_pid_rusage(pid, RUSAGE_INFO_V6, info.as_mut_ptr().cast()) };
        (rc == 0 && info[10] > 0 && info[11] == 0 && info[43] <= info[42]).then_some(info[42])
    }

    struct Case {
        name: &'static str,
        matrix: Matrix,
        original: Original,
        input: Vec<i64>,
        expected: Vec<i64>,
    }

    impl Case {
        fn new(name: &'static str, weights: Vec<i8>, input: Vec<i64>) -> Self {
            let rows = weights.len() / input.len();
            let original = Original::new(rows, input.len(), weights.clone()).unwrap();
            let matrix = Matrix::new(rows, input.len(), weights).unwrap();
            let expected = matrix.reference_infer(&input).unwrap();
            Self {
                name,
                matrix,
                original,
                input,
                expected,
            }
        }

        fn synthetic(name: &'static str, rows: usize, columns: usize) -> Self {
            let mut state = 0x50c9_d7e4_7b21_8a19_u64;
            let mut next = || {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            let input = (0..columns)
                .map(|_| {
                    if name == "wide" {
                        i64::from(next() as i32)
                    } else {
                        i64::from(next() as i8)
                    }
                })
                .collect();
            let weights = if name == "zeros" {
                vec![0; rows * columns]
            } else {
                (0..rows * columns)
                    .map(|_| (next() % 3) as i8 - 1)
                    .collect()
            };
            Self::new(name, weights, input)
        }

        // Include validation, input preparation, allocation, output check and
        // drop in every measured call. Matrix construction is outside timing.
        fn batch(&self, infer: Infer, calls: usize) -> u128 {
            let start = Instant::now();
            for _ in 0..calls {
                let out = infer(black_box(self), black_box(&self.input));
                assert_eq!(black_box(&out), &self.expected);
            }
            start.elapsed().as_nanos()
        }

        // Counter updates can lag short calls. Calibrate each path once,
        // then use that fixed count in every round and normalize per call.
        fn repetitions(&self) -> [usize; 3] {
            METHODS.map(|(_, infer)| {
                let mut n = 1;
                loop {
                    let elapsed = self.batch(infer, n);
                    if elapsed >= 40_000_000 {
                        return (300_000_000 * n as u128).div_ceil(elapsed) as usize;
                    }
                    n *= 2;
                }
            })
        }

        fn measure(self) {
            let saved = (self.matrix.clone(), self.input.clone());
            let original = self.original.clone();
            let calls = self.repetitions();
            let name = self.name;
            let rows = self.expected.len();
            let columns = self.input.len();
            let mut times = [[0.0; ROUNDS]; 3];
            let mut energies = [[None; ROUNDS]; 3];
            for (round, order) in ORDERS.into_iter().cycle().take(ROUNDS).enumerate() {
                for (position, index) in order.into_iter().enumerate() {
                    let (method, infer) = METHODS[index];
                    let calls = calls[index];
                    let before = energy();
                    let elapsed = self.batch(infer, calls);
                    let after = energy();
                    let delta = after
                        .zip(before)
                        .and_then(|(b, a)| b.checked_sub(a))
                        .filter(|&n| n > 0);
                    assert!(elapsed > 0);
                    let time = elapsed as f64 / calls as f64;
                    let per_call = delta.map(|n| n as f64 / calls as f64);
                    times[index][round] = time;
                    energies[index][round] = per_call;
                    println!(
                        "{name},{rows},{columns},{},{},{method},{calls},{elapsed},{},{},{},{time:.6},{},pass",
                        round + 1,
                        position + 1,
                        field(before),
                        field(after),
                        field(delta),
                        field(per_call)
                    );
                }
            }
            assert_eq!(self.original, original);
            assert_eq!(self.matrix, saved.0);
            assert_eq!(self.input, saved.1);
            for (index, (method, _)) in METHODS.into_iter().enumerate() {
                let speed = ratios(times[0], times[index]);
                let energy_summary = match (complete(energies[0]), complete(energies[index])) {
                    (Some(base), Some(candidate)) => {
                        let fraction = candidate.iter().sum::<f64>() / base.iter().sum::<f64>();
                        let saving = 100.0 * (1.0 - fraction);
                        let nj = median(candidate);
                        let paired = ratios(base, candidate);
                        format!("median_nj={nj:.3} pooled_saving_pct={saving:.3} paired_energy_ratio={:.4} energy_wins={}/12",median(paired), paired.iter().filter(|&&r| r > 1.0).count())
                    }
                    _ => "energy_unavailable".to_owned(),
                };
                eprintln!(
                    "{name} {method} median_ns={:.3} paired_speedup={:.4} range=[{:.4},{:.4}] {energy_summary}",
                    median(times[index]),
                    median(speed),
                    speed.into_iter().fold(f64::INFINITY, f64::min),
                    speed.into_iter().fold(0.0, f64::max)
                );
            }
            if let (Some(vector), Some(assembly)) = (complete(energies[1]), complete(energies[2])) {
                let gain = ratios(times[1], times[2]);
                let energy =
                    100.0 * (1.0 - assembly.iter().sum::<f64>() / vector.iter().sum::<f64>());
                eprintln!("{name} asm_vs_fast_rust paired_speedup={:.4} pooled_saving_pct={energy:.3} time_wins={}/12 energy_wins={}/12", median(gain), gain.iter().filter(|&&s| s>1.0).count(), ratios(vector,assembly).iter().filter(|&&s|s>1.0).count());
            }
        }
    }

    fn field<T: ToString>(value: Option<T>) -> String {
        value.map_or_else(|| "NA".to_owned(), |x| x.to_string())
    }

    fn complete(values: [Option<f64>; ROUNDS]) -> Option<[f64; ROUNDS]> {
        values
            .iter()
            .all(Option::is_some)
            .then(|| values.map(Option::unwrap))
    }

    fn median(mut values: [f64; ROUNDS]) -> f64 {
        values.sort_by(f64::total_cmp);
        (values[ROUNDS / 2 - 1] + values[ROUNDS / 2]) / 2.0
    }

    fn ratios(base: [f64; ROUNDS], other: [f64; ROUNDS]) -> [f64; ROUNDS] {
        std::array::from_fn(|i| base[i] / other[i])
    }

    pub fn run() {
        if cfg!(debug_assertions) {
            panic!("Use --release to benchmark optimized builds");
        }
        assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
        eprintln!("One thread, resident matrices, {ROUNDS} rounds, macOS ri_energy_nj");
        println!("case,rows,columns,round,position,method,calls,elapsed_ns,energy_start_nj,energy_end_nj,energy_nj,ns_per_call,nj_per_call,check");
        let demo = Case::new("demo", vec![1, -1, 0, -1, 1, 1, 1, 0, -1], vec![4, -2, 3]);
        assert_eq!(demo.expected, [6, -3, 1]);
        demo.measure();
        Case::synthetic("mixed", 640, 2560).measure();
        Case::synthetic("zeros", 640, 2560).measure();
        Case::synthetic("tail", 129, 257).measure();
        Case::synthetic("wide", 129, 257).measure();
    }
}
