//! Unit-rescaling invariance of a relative diagonal guard.
//!
//! The same SPD diagonal, Jacobi-preconditioned, is solved at widely
//! different scales. `A → sA`, `b → sb` leaves the solution unchanged, and a
//! guard of `1e-14 · max |a_ii|` keeps every diagonal, so the iteration count
//! does not change. An absolute `1e-14` drops every diagonal once `s` is
//! about `1e-16`.

use athena_core::{
    AbsoluteTolerance, Cg, CgWorkspace, ConvergencePolicy, KrylovBackend, MatrixScale,
    Preconditioner, RelativeTolerance,
};
use athena_leto::{CsrOperator, LetoBackend, LetoBackendError};
use leto::Array1;
use leto_ops::CsrMatrix;

fn weight(index: usize) -> f64 {
    let unit = f64::from(u32::try_from(index).expect("index fits")) / 31.0;
    (unit * 6.0 - 3.0).exp()
}

fn diagonal_system(scale: f64) -> (CsrMatrix<f64>, Array1<f64>, Array1<f64>) {
    let entries: Vec<f64> = (0..32).map(|index| weight(index) * scale).collect();
    let solution: Vec<f64> = (0..32)
        .map(|index| 0.25 + 0.01 * f64::from(u32::try_from(index).expect("index")))
        .collect();
    let rhs: Vec<f64> = entries
        .iter()
        .zip(&solution)
        .map(|(diagonal, unknown)| diagonal * unknown)
        .collect();
    let matrix = CsrMatrix::from_parts(entries, (0..32).collect(), (0..=32).collect(), 32, 32)
        .expect("invariant: diagonal CSR is valid");
    let rhs = Array1::from_shape_vec([32], rhs).expect("invariant: rhs shape");
    let solution = Array1::from_shape_vec([32], solution).expect("invariant: solution shape");
    (matrix, rhs, solution)
}

struct RelativeJacobi {
    inverse: Array1<f64>,
}

impl RelativeJacobi {
    fn new(matrix: &CsrMatrix<f64>) -> Self {
        let diagonal = matrix.values().to_vec();
        let threshold = MatrixScale::from_entries(diagonal.iter().copied())
            .threshold(RelativeTolerance::from_ratio(1.0e-14));
        let inverse = diagonal
            .into_iter()
            .map(|entry| {
                if entry.abs() > threshold {
                    1.0 / entry
                } else {
                    1.0
                }
            })
            .collect::<Vec<_>>();
        Self {
            inverse: Array1::from_shape_vec([inverse.len()], inverse).expect("invariant: shape"),
        }
    }
}

impl Preconditioner<LetoBackend<f64>> for RelativeJacobi {
    fn apply(
        &self,
        _backend: &LetoBackend<f64>,
        residual: <LetoBackend<f64> as KrylovBackend>::View<'_>,
        mut output: <LetoBackend<f64> as KrylovBackend>::ViewMut<'_>,
    ) -> Result<(), LetoBackendError> {
        let residual = residual
            .as_slice()
            .ok_or(LetoBackendError::NonContiguousVector)?;
        let output = output
            .as_mut_slice()
            .ok_or(LetoBackendError::NonContiguousVector)?;
        for ((target, &source), &scaling) in
            output.iter_mut().zip(residual).zip(self.inverse.iter())
        {
            *target = scaling * source;
        }
        Ok(())
    }
}

fn iterations_at(scale: f64) -> (usize, Array1<f64>, Array1<f64>) {
    let (matrix, rhs, exact) = diagonal_system(scale);
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(matrix.clone()).expect("invariant: square diagonal");
    let preconditioner = RelativeJacobi::new(&matrix);
    let mut solution = Array1::zeros([32]);
    let mut workspace = CgWorkspace::new(&backend, 32).expect("invariant: workspace");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(1.0e-8),
        64,
    )
    .expect("invariant: policy");
    let report = Cg::solve_into(
        &backend,
        &operator,
        &preconditioner,
        &rhs,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: shapes agree");
    assert!(report.converged(), "scale {scale} did not converge");
    (report.iterations, solution, exact)
}

#[test]
fn jacobi_cg_iteration_count_is_invariant_under_rescaling() {
    let (reference_iterations, _, _) = iterations_at(1.0);
    assert!(reference_iterations < 64);
    for scale in [
        1.0e-20, 1.0e-16, 1.0e-12, 1.0e-6, 1.0, 1.0e6, 1.0e12, 1.0e20,
    ] {
        let (iterations, solution, exact) = iterations_at(scale);
        assert_eq!(
            iterations, reference_iterations,
            "scale {scale} changed the iteration count"
        );
        for index in 0..32 {
            let slack = 64.0 * f64::EPSILON * exact[index].abs().max(1.0);
            assert!(
                (solution[index] - exact[index]).abs() <= slack,
                "scale {scale} unknown {index}: {} vs {}",
                solution[index],
                exact[index]
            );
        }
    }
}
