//! Direct solves. Leto owns dispatch and retries only a required pivot.

use super::state::LinearSolverChain;
use crate::LetoBackendError;
use eunomia::{FloatElement, NumericElement, RealField};
use leto::{Array1, LetoError};
use leto_ops::{CsrMatrix, RealScalar, SparseLuSolver};
use std::fmt::Debug;

impl<T: RealField + Copy + FloatElement + RealScalar + Debug> LinearSolverChain<T> {
    /// Require direct factorization, including for a zero right-hand side.
    ///
    /// The configured direct threshold is exclusive, as in [`Self::solve`].
    /// Use this entry point when skipping factorization is unacceptable.
    /// Leto can switch to pivoted dense LU for a required row exchange.
    ///
    /// # Errors
    ///
    /// Returns [`LetoBackendError::Leto`] with [`LetoError::SingularMatrix`]
    /// on a rejected pivot. Size, input and numerical failures propagate
    /// separately. Never falls through to an iterative solution.
    pub fn solve_direct(
        &self,
        matrix: &CsrMatrix<T>,
        rhs: &Array1<T>,
    ) -> Result<Array1<T>, LetoBackendError> {
        if matrix.nrows() >= self.direct_threshold {
            return Err(LetoError::StorageError {
                reason: "system reaches the exclusive direct threshold".into(),
            }
            .into());
        }
        let solver = SparseLuSolver {
            max_size: self.direct_threshold,
            // Preserve the default f64 cutoff and account for f32 rounding.
            pivot_tolerance: 1e-12_f64.max(NumericElement::to_f64(<T as RealField>::EPSILON)),
            ..Default::default()
        };
        let solution = solver.solve_view(matrix, &rhs.view())?;
        for (index, value) in solution.iter().enumerate() {
            if !NumericElement::to_f64(*value).is_finite() {
                return Err(LetoError::NumericalBreakdown(format!(
                    "non-finite direct solution at index {index}"
                ))
                .into());
            }
        }
        Ok(solution)
    }
}
