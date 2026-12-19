//! Leto host implementations of Athena's native complex solver contracts.

use athena_core::{Complex64, ComplexLinearOperator, ComplexPreconditioner, ComplexWorkspaceError};
use leto_ops::Scalar;

pub use athena_core::{ComplexGmresWorkspace, ComplexIdentity};

/// Square row-major complex dense operator that borrows its coefficients.
///
/// Each row uses Leto's scalar dot kernel. The dot is deliberately bilinear
/// (no conjugation), as required by a forward matrix-vector product.
#[derive(Clone, Copy, Debug)]
pub struct BorrowedComplexDenseOperator<'a> {
    coefficients: &'a [Complex64],
    dimension: usize,
}

impl<'a> BorrowedComplexDenseOperator<'a> {
    /// Borrow the complex coefficients without allocating a matrix copy.
    ///
    /// # Errors
    /// Rejects zero dimensions, a shape overflow or the wrong element count.
    pub fn new(
        dimension: usize,
        coefficients: &'a [Complex64],
    ) -> Result<Self, ComplexWorkspaceError> {
        if dimension == 0 || dimension.checked_mul(dimension) != Some(coefficients.len()) {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        Ok(Self {
            coefficients,
            dimension,
        })
    }

    /// Returns the caller's borrowed coefficient slice.
    #[must_use]
    pub const fn coefficients(&self) -> &'a [Complex64] {
        self.coefficients
    }

    /// Returns whether the matrix borrows its caller-owned coefficients.
    #[must_use]
    pub const fn is_borrowed(&self) -> bool {
        true
    }
}

impl ComplexLinearOperator for BorrowedComplexDenseOperator<'_> {
    fn dimension(&self) -> usize {
        self.dimension
    }

    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        if input.len() != self.dimension || output.len() != self.dimension {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        for (row, entry) in self.coefficients.chunks_exact(self.dimension).zip(output) {
            *entry = <Complex64 as Scalar>::dot_slice(row, input);
        }
        Ok(())
    }
}

/// Complex right Jacobi preconditioner, with a reusable copy of the diagonal.
///
/// Division uses Eunomia's complex quotient rather than treating real and
/// imaginary components independently. Retaining each pivot (not its inverse)
/// also avoids rejecting a small but usable pivot merely because 1/p overflows.
#[derive(Clone, Debug)]
pub struct ComplexJacobi {
    diagonal: Vec<Complex64>,
}

impl ComplexJacobi {
    /// Prepare Jacobi from a borrowed dense complex operator.
    ///
    /// # Errors
    /// Rejects zero/nonfinite diagonal entries or allocation failure.
    pub fn from_dense(
        operator: &BorrowedComplexDenseOperator<'_>,
    ) -> Result<Self, ComplexWorkspaceError> {
        let dimension = operator.dimension();
        Self::prepare(
            dimension,
            (0..dimension).map(|index| operator.coefficients[index * dimension + index]),
        )
    }

    /// Prepare Jacobi from a caller-supplied complex diagonal.
    ///
    /// # Errors
    /// Rejects an empty diagonal, zero/nonfinite pivots or allocation failure.
    pub fn from_diagonal(diagonal: &[Complex64]) -> Result<Self, ComplexWorkspaceError> {
        Self::prepare(diagonal.len(), diagonal.iter().copied())
    }

    fn prepare(
        dimension: usize,
        pivots: impl Iterator<Item = Complex64>,
    ) -> Result<Self, ComplexWorkspaceError> {
        if dimension == 0 {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        let mut diagonal = Vec::new();
        diagonal
            .try_reserve_exact(dimension)
            .map_err(|_| ComplexWorkspaceError::Allocation)?;
        for value in pivots {
            validate_pivot(value)?;
            diagonal.push(value);
        }
        Ok(Self { diagonal })
    }
}

impl ComplexPreconditioner for ComplexJacobi {
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        apply_diagonal(&self.diagonal, input, output)
    }
}

/// Allocation-free right Jacobi preconditioner over a validated, caller-owned
/// complex diagonal. Construct a fresh borrow when coefficients change.
#[derive(Clone, Copy, Debug)]
pub struct BorrowedComplexJacobi<'a> {
    diagonal: &'a [Complex64],
}

impl<'a> BorrowedComplexJacobi<'a> {
    /// Validate and borrow the complex diagonal, without copying it.
    ///
    /// # Errors
    /// Rejects an empty diagonal or any zero/nonfinite pivot.
    pub fn new(diagonal: &'a [Complex64]) -> Result<Self, ComplexWorkspaceError> {
        if diagonal.is_empty() {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        for &value in diagonal {
            validate_pivot(value)?;
        }
        Ok(Self { diagonal })
    }
}

impl ComplexPreconditioner for BorrowedComplexJacobi<'_> {
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        apply_diagonal(self.diagonal, input, output)
    }
}

fn validate_pivot(value: Complex64) -> Result<(), ComplexWorkspaceError> {
    if !value.re.is_finite() || !value.im.is_finite() || (value.re == 0.0 && value.im == 0.0) {
        return Err(ComplexWorkspaceError::InvalidDiagonal);
    }
    Ok(())
}
fn apply_diagonal(
    diagonal: &[Complex64],
    input: &[Complex64],
    output: &mut [Complex64],
) -> Result<(), ComplexWorkspaceError> {
    if input.len() != diagonal.len() || output.len() != input.len() {
        return Err(ComplexWorkspaceError::InvalidShape);
    }
    for ((target, value), pivot) in output.iter_mut().zip(input).zip(diagonal) {
        *target = *value / *pivot;
    }
    Ok(())
}

