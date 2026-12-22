//! Native double-precision complex Krylov solver contracts.
//!
//! The recurrence is CPU slice-based; it does not reinterpret complex
//! coefficients as a real block matrix. Accelerator support remains a
//! separate backend concern. Arithmetic is supplied by Eunomia.
mod execution;
pub mod lasso;
mod rank_deficient;
mod workspace;

pub use eunomia::Complex64;
pub use workspace::ComplexGmresWorkspace;

/// Invalid shape, storage or operator execution in a complex solve.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComplexWorkspaceError {
    /// A zero dimension, zero restart, incompatible shape or overflow.
    InvalidShape,
    /// Workspace storage could not be reserved.
    Allocation,
    /// A diagonal preconditioner cannot be applied for a zero/nonfinite pivot.
    InvalidDiagonal,
    /// Application of a user-supplied operator or preconditioner failed.
    OperatorFailure,
}

impl core::fmt::Display for ComplexWorkspaceError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let message = match self {
            Self::InvalidShape => "invalid complex solver shape or restart",
            Self::Allocation => "complex solver workspace allocation failed",
            Self::InvalidDiagonal => "zero or nonfinite complex diagonal",
            Self::OperatorFailure => "complex operator application failed",
        };
        formatter.write_str(message)
    }
}

impl core::error::Error for ComplexWorkspaceError {}

/// Square complex linear operator, with caller-owned contiguous vectors.
pub trait ComplexLinearOperator {
    /// Number of complex unknowns.
    fn dimension(&self) -> usize;

    /// Overwrite `output` with A times `input`.
    ///
    /// # Errors
    /// Returns a shape or operator failure.
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError>;
}

/// Right preconditioner for flexible complex GMRES.
///
/// The mapping may vary per iteration. The preconditioned basis is retained
/// so each correction uses the actual directions supplied by this mapping.
pub trait ComplexPreconditioner {
    /// Overwrite `output` with the preconditioned `input`.
    ///
    /// # Errors
    /// Returns a shape or preconditioner failure.
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError>;
}

/// Identity complex preconditioner.
#[derive(Clone, Copy, Debug, Default)]
pub struct ComplexIdentity;

impl ComplexPreconditioner for ComplexIdentity {
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        if input.len() != output.len() {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        output.copy_from_slice(input);
        Ok(())
    }
}

const ZERO: Complex64 = Complex64::new(0.0, 0.0);

fn finite(value: Complex64) -> bool {
    value.re.is_finite() && value.im.is_finite()
}
