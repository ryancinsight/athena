//! Sparse support recovery on random dictionaries and release qualification.
use athena_core::{
    AbsoluteTolerance, Complex64 as C, ComplexLassoWorkspace as Workspace, ConvergencePolicy,
    LassoMethod::{self, Fista, Ista},
    LassoOptions, LassoReport, RelativeTolerance, Termination,
};
use athena_leto::BorrowedComplexRectangularOperator as Dense;
use mnemosyne::counting::{CountingAllocator, measure};
use std::time::Instant;

#[global_allocator]
static GLOBAL: CountingAllocator<mnemosyne::Mnemosyne> =
    CountingAllocator::new(mnemosyne::Mnemosyne);
const ZERO: C = C::new(0.0, 0.0);
const ROWS: usize = 128;
const COLS: usize = 144;
const LEFT: usize = 11;
const RIGHT: usize = 112;
const A: C = C::new(0.8, -0.6);
const B: C = C::new(-0.3, 0.4);

fn dictionary(mut seed: u32) -> (Vec<C>, Vec<C>) {
    // Independent random phases, unit-norm columns, m < n.
    let matrix: Vec<_> = (0..ROWS * COLS)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let phase = std::f64::consts::TAU * f64::from(seed) / (1.0 + f64::from(u32::MAX));
            C::new(phase.cos(), phase.sin()).scale(1.0 / 128.0_f64.sqrt())
        })
        .collect();
    let rhs = matrix
        .chunks_exact(COLS)
        .map(|row| row[LEFT] * A + row[RIGHT] * B)
        .collect();
    (matrix, rhs)
}

fn coherence(matrix: &[C]) -> f64 {
    let mut mu = 0.0_f64;
    for j in 0..COLS {
        for k in 0..j {
            let product = matrix
                .chunks_exact(COLS)
                .fold(ZERO, |s, r| s + r[j].conj() * r[k]);
            mu = mu.max(product.norm());
        }
    }
    mu
}

fn solve(work: &mut Workspace, op: &Dense<'_>, rhs: &[C], method: LassoMethod) -> LassoReport {
    let mut x = [ZERO; COLS];
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(1e-10),
        RelativeTolerance::from_ratio(0.0),
        500,
    )
    .expect("policy");
    let opts = LassoOptions {
        method,
        lambda: 0.05,
        policy,
        initial_lipschitz: 1.0,
    };
    let report = work.solve(op, rhs, &mut x, opts, |_| {}).expect("solve");
    assert_eq!(
        report.termination,
        Termination::Converged,
        "{method:?} {report:?}"
    );
    assert!(report.state.kkt <= report.threshold);
    assert_eq!(report.state.nonzeros, 2);
    assert!(x[LEFT].norm() > 0.0 && x[RIGHT].norm() > 0.0);
    report
}

#[test]
fn recovery_below_measured_coherence_bound() {
    let mut work = Workspace::new(ROWS, COLS).expect("workspace");
    for seed in [17, 41, 239] {
        let (matrix, rhs) = dictionary(seed);
        let mu = coherence(&matrix);
        assert!(3.0 * mu < 1.0, "s=2, mu={mu}");
        let op = Dense::new(ROWS, COLS, &matrix).expect("shape");
        for method in [Ista, Fista] {
            let report = solve(&mut work, &op, &rhs, method);
            // A positive penalty biases amplitudes. Refit on the exact
            // recovered support, without the penalty, to recover the signal.
            let restricted: Vec<_> = matrix
                .chunks_exact(COLS)
                .flat_map(|row| [row[LEFT], row[RIGHT]])
                .collect();
            let mut fit = [ZERO; 2];
            let opts = LassoOptions {
                method,
                lambda: 0.0,
                initial_lipschitz: 1.0,
                policy: ConvergencePolicy::new(
                    AbsoluteTolerance::from_residual_units(1e-12),
                    RelativeTolerance::from_ratio(0.0),
                    200,
                )
                .expect("policy"),
            };
            let refit = Workspace::new(ROWS, 2)
                .expect("workspace")
                .solve(
                    &Dense::new(ROWS, 2, &restricted).expect("shape"),
                    &rhs,
                    &mut fit,
                    opts,
                    |_| {},
                )
                .expect("refit");
            assert_eq!(refit.termination, Termination::Converged);
            assert!((fit[0] - A).norm() < 2e-12 && (fit[1] - B).norm() < 2e-12);
            assert!(refit.state.residual < 2e-12);
            println!("seed={seed} coherence={mu:.6} {method:?} {report:?}");
        }
    }
}

#[test]
#[ignore = "same-runner release measurement"]
fn release_qualification() {
    mnemosyne::warm_current_thread();
    let (matrix, rhs) = dictionary(41);
    let op = Dense::new(ROWS, COLS, &matrix).expect("shape");
    let (mut work, setup) = measure(|| Workspace::new(ROWS, COLS).expect("workspace"));
    assert_eq!(work.reserved_bytes(), (4 * COLS + ROWS) * size_of::<C>());
    assert_eq!(setup.bytes_allocated, work.reserved_bytes());
    println!(
        "rows={ROWS} columns={COLS} borrowed_matrix_bytes={} workspace={setup:?}",
        matrix.len() * size_of::<C>()
    );
    for method in [Ista, Fista] {
        let warm = solve(&mut work, &op, &rhs, method);
        let mut reused = [0_u128; 11];
        let mut fresh = reused;
        for round in 0..reused.len() {
            for reuse in [round % 2 == 0, round % 2 != 0] {
                let (ns, traffic) = measure(|| {
                    let start = Instant::now();
                    let result = if reuse {
                        solve(&mut work, &op, &rhs, method)
                    } else {
                        let mut new = Workspace::new(ROWS, COLS).expect("fresh");
                        solve(&mut new, &op, &rhs, method)
                    };
                    let elapsed = start.elapsed().as_nanos();
                    assert_eq!(result.state.iterations, warm.state.iterations);
                    assert_eq!(
                        result.state.objective.to_bits(),
                        warm.state.objective.to_bits()
                    );
                    elapsed
                });
                assert_eq!(traffic.bytes_retained(), 0);
                assert_eq!(traffic.reallocations, 0);
                if reuse {
                    assert_eq!(traffic.allocations, 0);
                    assert_eq!(traffic.deallocations, 0);
                    reused[round] = ns;
                } else {
                    assert_eq!(traffic.bytes_allocated, work.reserved_bytes());
                    fresh[round] = ns;
                }
            }
        }
        reused.sort_unstable();
        fresh.sort_unstable();
        println!(
            "{method:?} solve median_ns reused={} fresh={} reused_allocations=0 retained_bytes=0 {warm:?}",
            reused[5], fresh[5]
        );
    }
}
