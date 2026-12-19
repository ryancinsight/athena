//! Prepared direct coarse solves owned by Leto.

use crate::LetoBackendError;
use eunomia::NumericElement;
use leto_ops::{CscMatrix, CsrMatrix, OwnedNumericLu, RealScalar, SparseLuSolver, factor_symbolic};
use std::sync::Arc;

pub(super) fn validate_matrix<T: RealScalar>(
    matrix: &CsrMatrix<T>,
) -> Result<(), LetoBackendError> {
    if matrix.nrows() == 0 || matrix.nrows() != matrix.ncols() {
        return Err(invalid("AMG requires a nonempty square matrix".to_string()));
    }
    if matrix
        .values()
        .iter()
        .any(|&value| !NumericElement::is_finite(value))
    {
        return Err(invalid("AMG matrix contains nonfinite values".to_string()));
    }
    Ok(())
}

fn invalid(message: String) -> LetoBackendError {
    LetoBackendError::Leto(leto::LetoError::InvalidInput(message))
}

pub(super) fn prepare_coarse_factor<T: RealScalar>(
    matrix: &CsrMatrix<T>,
) -> Result<Arc<OwnedNumericLu<T>>, LetoBackendError> {
    validate_matrix(matrix)?;
    let solver = SparseLuSolver::default();
    if !solver.can_handle_size(matrix.nrows()) {
        return Err(invalid(format!(
            "AMG coarsest size {} exceeds the Leto sparse LU solver limit",
            matrix.nrows()
        )));
    }
    let symbolic = factor_symbolic(&CscMatrix::from_csr(&matrix.as_view()));
    let factor = solver
        .factor_sparse_with_symbolic(matrix, &symbolic)
        .map_err(|error| invalid(format!("AMG coarsest factorization failed: {error}")))?;
    Ok(Arc::new(factor))
}
