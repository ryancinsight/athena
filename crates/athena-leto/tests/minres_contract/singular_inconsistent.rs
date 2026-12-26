//! MINRES on a singular inconsistent system must not certify a drifted
//! residual estimate (athena #273).
//!
//! The system is the 16 × 16 grid graph Laplacian (`n = 256`): exactly
//! singular, with the constant vector in its null space. The right-hand side
//! is `A·x̂ + g` with `g` a fixed deterministic draw, so `b` has a component
//! along the null space and no solution exists; the least-squares residual
//! is the null-space component of `b`. This is the gemmstone battery's case
//! class (GEMMSTONE_ATLAS_TEST_2026-12-24, D-A1), where athena-core 0.4.0
//! reported `Converged` with a reported residual of 7.3e-9 against a true
//! relative residual of 3.6e15.
//!
//! The contract has two halves: the run never reports `Converged`, and the
//! residual the report carries agrees with the independently recomputed
//! `‖b − A x‖` of the returned iterate — including on a budget exit, where
//! no candidate-convergence recompute has fired. The consistent companion
//! (`b = A·x̂`, in range) must still converge with a verified residual.

use athena_core::{
    AbsoluteTolerance, ConvergencePolicy, KrylovBackend, LinearOperator, Minres, MinresWorkspace,
    RelativeTolerance, Termination,
};
use athena_leto::{CsrOperator, LetoBackend};
use leto::Array1;
use leto_ops::CsrMatrix;

/// Side length of the grid; the operator dimension is `GRID * GRID = 256`.
const GRID: usize = 16;

/// `SplitMix64` draw mapped to `(-1, 1)`: a fixed, platform-independent
/// stream so the manufactured right-hand sides do not depend on a rand
/// crate or on platform float formatting.
#[expect(
    clippy::cast_precision_loss,
    reason = "the shifted draw is below 2^53 and 2^53 itself is exact in f64"
)]
fn draw(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z = z ^ (z >> 31);
    // Top 53 bits to [0, 1), then to (-1, 1).
    let unit = (z >> 11) as f64 / (1u64 << 53) as f64;
    2.0 * unit - 1.0
}

fn draws(seed: u64, count: usize) -> Vec<f64> {
    let mut state = seed;
    (0..count).map(|_| draw(&mut state)).collect()
}

/// The grid graph Laplacian as CSR: diagonal degree, `-1` per neighbour.
#[expect(
    clippy::cast_precision_loss,
    reason = "a grid degree is at most 4, exactly representable in f64"
)]
fn grid_laplacian() -> CsrMatrix<f64> {
    let n = GRID * GRID;
    let mut values = Vec::new();
    let mut columns = Vec::new();
    let mut row_ptr = Vec::with_capacity(n + 1);
    row_ptr.push(0);
    for i in 0..GRID {
        for j in 0..GRID {
            let u = i * GRID + j;
            let mut neighbours = Vec::new();
            if i > 0 {
                neighbours.push(u - GRID);
            }
            if j > 0 {
                neighbours.push(u - 1);
            }
            if j + 1 < GRID {
                neighbours.push(u + 1);
            }
            if i + 1 < GRID {
                neighbours.push(u + GRID);
            }
            neighbours.sort_unstable();
            // Emit in column order: neighbours below u, the diagonal, then
            // neighbours above u — the sort already gives that order once
            // the diagonal is inserted at its sorted position.
            let mut entries: Vec<(usize, f64)> = neighbours.iter().map(|&v| (v, -1.0)).collect();
            entries.push((u, neighbours.len() as f64));
            entries.sort_by_key(|&(column, _)| column);
            for (column, value) in entries {
                columns.push(column);
                values.push(value);
            }
            row_ptr.push(values.len());
        }
    }
    CsrMatrix::from_parts(values, columns, row_ptr, n, n).expect("invariant: manufactured CSR")
}

/// `A·x` by the grid stencil, independent of the operator under test.
fn stencil_apply(x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; GRID * GRID];
    for i in 0..GRID {
        for j in 0..GRID {
            let u = i * GRID + j;
            let mut acc = 0.0;
            let mut degree = 0.0;
            for (ii, jj) in [
                (i.wrapping_sub(1), j),
                (i + 1, j),
                (i, j.wrapping_sub(1)),
                (i, j + 1),
            ] {
                if ii < GRID && jj < GRID {
                    acc -= x[ii * GRID + jj];
                    degree += 1.0;
                }
            }
            out[u] = acc + degree * x[u];
        }
    }
    out
}

/// Recompute `‖b − A x‖` through the backend, independent of the solver.
fn recomputed_residual_norm(
    backend: LetoBackend<f64>,
    operator: &CsrOperator<f64>,
    right_hand_side: &Array1<f64>,
    solution: &Array1<f64>,
) -> f64 {
    let n = right_hand_side.len();
    let mut image = backend.allocate(n).expect("invariant: host allocation");
    operator
        .apply(
            &backend,
            backend.view(solution),
            backend.view_mut(&mut image),
        )
        .expect("invariant: dimensions match");
    let mut residual = backend.allocate(n).expect("invariant: host allocation");
    backend
        .residual(
            backend.view(right_hand_side),
            backend.view(&image),
            backend.view_mut(&mut residual),
        )
        .expect("invariant: dimensions match");
    backend
        .norm_l2(backend.view(&residual))
        .expect("invariant: host norm")
}

fn policy() -> ConvergencePolicy<f64> {
    ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(1e-10),
        10000,
    )
    .expect("invariant: tolerances are finite and non-negative")
}

#[test]
fn minres_never_certifies_the_singular_inconsistent_system() {
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(grid_laplacian()).expect("invariant: matrix is square");
    let n = GRID * GRID;
    // b = A·x̂ + g: the A·x̂ part is in range, the draw g is not, so the
    // system has no solution and the true residual cannot reach the
    // threshold (its floor is the null-space component of g, ~0.5 here,
    // against a threshold of ~1e-8).
    let manufactured = draws(0x2735_EED0_0001, n);
    let in_range = stencil_apply(&manufactured);
    let perturbation = draws(0x2735_EED0_0002, n);
    let rhs_values: Vec<f64> = in_range
        .iter()
        .zip(&perturbation)
        .map(|(a, g)| a + g)
        .collect();
    let right_hand_side = Array1::from_shape_vec([n], rhs_values).expect("invariant: shape");
    let mut solution = Array1::zeros([n]);
    let mut workspace = MinresWorkspace::new(&backend, n).expect("invariant: host allocation");

    let report = Minres::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy(),
    )
    .expect("invariant: manufactured solve has valid dimensions");

    let recomputed = recomputed_residual_norm(backend, &operator, &right_hand_side, &solution);
    assert!(
        recomputed > 1.0,
        "the manufactured case must stay unsolved: recomputed {recomputed:?}, report {report:?}"
    );
    assert_ne!(
        report.termination,
        Termination::Converged,
        "MINRES certified a drifted estimate: {report:?}, recomputed {recomputed:?}"
    );
    assert!(
        matches!(
            report.termination,
            Termination::MaxIterations | Termination::Breakdown
        ),
        "expected a budget or breakdown exit: {report:?}"
    );
    // The reported residual must be the true one, to within a small factor,
    // even though no candidate convergence fired on this run.
    let ratio = report.final_residual_norm / recomputed;
    assert!(
        (0.5..=2.0).contains(&ratio),
        "reported residual {:?} disagrees with recomputed {recomputed:?} (ratio {ratio:?})",
        report.final_residual_norm
    );
}

#[test]
fn minres_still_converges_on_the_consistent_singular_companion() {
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(grid_laplacian()).expect("invariant: matrix is square");
    let n = GRID * GRID;
    let manufactured = draws(0x2735_EED0_0001, n);
    let in_range = stencil_apply(&manufactured);
    let right_hand_side = Array1::from_shape_vec([n], in_range).expect("invariant: shape");
    let mut solution = Array1::zeros([n]);
    let mut workspace = MinresWorkspace::new(&backend, n).expect("invariant: host allocation");

    let report = Minres::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy(),
    )
    .expect("invariant: manufactured solve has valid dimensions");

    let recomputed = recomputed_residual_norm(backend, &operator, &right_hand_side, &solution);
    assert_eq!(
        report.termination,
        Termination::Converged,
        "the consistent companion must still converge: {report:?}"
    );
    assert!(
        report.final_residual_norm <= report.threshold,
        "converged above the threshold: {report:?}"
    );
    let ratio = report.final_residual_norm / recomputed;
    assert!(
        (0.5..=2.0).contains(&ratio),
        "reported residual {:?} disagrees with recomputed {recomputed:?} (ratio {ratio:?})",
        report.final_residual_norm
    );
}
