//! Identical workload compiled on both sides of a solver change.
use athena_core::{AbsoluteTolerance, ConvergencePolicy, RelativeTolerance};
use athena_leto::{LinearSolverChain, LinearSolverState};
use leto::Array1;
use leto_ops::application::sparse::CooMatrix;
use mnemosyne::counting::{CountingAllocator, measure};
use std::{hint::black_box, time::Instant};

#[global_allocator]
static GLOBAL: CountingAllocator<std::alloc::System> = CountingAllocator::new(std::alloc::System);

fn main() {
    let solver = LinearSolverChain::new(
        ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.0),
            RelativeTolerance::from_ratio(1e-11),
            50,
        )
        .expect("policy"),
    );
    for (case, n, repetitions) in [
        ("dense", 16, 3000),
        ("sparse", 256, 500),
        ("pivot", 64, 300),
        ("singular", 1024, 1),
    ] {
        let mut a = CooMatrix::new(n, n);
        for i in 0..n {
            if case == "pivot" && i < 2 {
                a.push(i, 1 - i, 1.);
                continue;
            }
            let d = if case != "singular" {
                4.
            } else if i == 0 || i + 1 == n {
                1.
            } else {
                2.
            };
            a.push(i, i, d);
            if i > 0 && (case != "pivot" || i > 2) {
                a.push(i, i - 1, -1.);
                a.push(i - 1, i, -1.);
            }
        }
        let a = a.to_csr();
        let b = Array1::from_shape_vec([n], vec![if case == "singular" { 0.0_f64 } else { 1. }; n])
            .expect("shape");
        let guess = Array1::zeros([n]);
        for warm in [false, true] {
            let mut state = LinearSolverState::default();
            let mut call = || {
                if warm {
                    solver.solve_with_guess_state(&a, &b, n, Some(&guess), &mut state)
                } else {
                    solver.solve(&a, &b, n)
                }
            };
            let _ = black_box(call());
            let (result, delta) = measure(&mut call);
            if case != "singular" {
                let x = result.as_ref().expect("valid system");
                for i in 0..n {
                    let mut ax = 4. * x[i];
                    if case == "pivot" && i < 2 {
                        ax = x[1 - i];
                    } else {
                        if i > 0 && (case != "pivot" || i > 2) {
                            ax -= x[i - 1];
                        }
                        if i + 1 < n {
                            ax -= x[i + 1];
                        }
                    }
                    assert!((ax - 1.).abs() < 1e-12);
                }
            }
            let start = Instant::now();
            for _ in 0..repetitions {
                let _ = black_box(call());
            }
            let ns = start.elapsed().as_nanos() / repetitions;
            println!(
                "{case},{warm},{ns},{},{},{}",
                delta.allocations + delta.reallocations,
                delta.bytes_allocated,
                result.is_ok()
            );
        }
    }
}
