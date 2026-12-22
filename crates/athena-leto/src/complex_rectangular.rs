use athena_core::{Complex64, ComplexRectangularOperator, ComplexWorkspaceError};
use leto_ops::Scalar;

/// Borrowed row-major dense complex map. Both products use the same storage.
#[derive(Clone, Copy, Debug)]
pub struct BorrowedComplexRectangularOperator<'a> {
    rows: usize,
    columns: usize,
    coefficients: &'a [Complex64],
}

impl<'a> BorrowedComplexRectangularOperator<'a> {
    /// Borrow a dense matrix with no copy or transposed storage.
    ///
    /// # Errors
    /// Rejects empty, overflowing, or incompatible shapes.
    pub fn new(
        rows: usize,
        columns: usize,
        coefficients: &'a [Complex64],
    ) -> Result<Self, ComplexWorkspaceError> {
        if rows == 0 || columns == 0 || rows.checked_mul(columns) != Some(coefficients.len()) {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        Ok(Self {
            rows,
            columns,
            coefficients,
        })
    }
}

impl ComplexRectangularOperator for BorrowedComplexRectangularOperator<'_> {
    fn rows(&self) -> usize {
        self.rows
    }
    fn columns(&self) -> usize {
        self.columns
    }
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        if input.len() != self.columns || output.len() != self.rows {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        for (row, entry) in self.coefficients.chunks_exact(self.columns).zip(output) {
            *entry = <Complex64 as Scalar>::dot_slice(row, input);
        }
        Ok(())
    }
    fn apply_adjoint(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        if input.len() != self.rows || output.len() != self.columns {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        output.fill(Complex64::new(0.0, 0.0));
        for (row, &value) in self.coefficients.chunks_exact(self.columns).zip(input) {
            for (entry, &a) in output.iter_mut().zip(row) {
                *entry += a.conj() * value;
            }
        }
        Ok(())
    }
}
