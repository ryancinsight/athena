//! Complex LASSO on host slices. The objective is
//! `½ ‖Ax − b‖₂² + λ Σ |xⱼ|`, with the modulus of each complex coefficient.
//! A zero penalty gives ordinary least squares.

mod solve;

use super::{Complex64, ComplexWorkspaceError, ZERO};
use crate::{ConvergencePolicy, Termination};
use alloc::vec::Vec;

/// Linear map between complex vector spaces with the Hermitian adjoint.
/// Implementations must overwrite the entire output, including zero entries.
/// For all x, y, the complex inner products satisfy ⟨Ax,y⟩ = ⟨x,Aᴴy⟩.
pub trait ComplexRectangularOperator {
    /// Number of observations.
    fn rows(&self) -> usize;
    /// Number of coefficients.
    fn columns(&self) -> usize;
    /// Compute A x, from columns to rows.
    ///
    /// # Errors
    /// Returns a shape or operator error.
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError>;
    /// Compute Aᴴ y, from rows to columns, conjugating the coefficients.
    ///
    /// # Errors
    /// Returns a shape or operator error.
    fn apply_adjoint(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError>;
}

/// Choice of proximal gradient recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LassoMethod {
    /// Plain proximal gradient.
    Ista,
    /// Accelerated proximal gradient. An objective increase restarts momentum.
    Fista,
}

/// Configuration for a solve. Each solve starts a new momentum sequence.
#[derive(Clone, Copy, Debug)]
pub struct LassoOptions {
    /// Iteration law.
    pub method: LassoMethod,
    /// Finite nonnegative weight of the complex one-norm.
    pub lambda: f64,
    /// Positive finite curvature guess. Backtracking doubles it as needed.
    pub initial_lipschitz: f64,
    /// Check the KKT violation against max(atol, rtol ‖Aᴴb‖∞).
    /// The initial and final iterates are always checked.
    pub policy: ConvergencePolicy<f64>,
}

/// Measurements at one accepted iterate, including iteration zero.
#[derive(Clone, Copy, Debug)]
pub struct LassoState {
    /// Number of committed proximal steps.
    pub iterations: usize,
    /// Current objective, including the penalty.
    pub objective: f64,
    /// Euclidean norm of the unregularized data residual.
    pub residual: f64,
    /// Number of coefficients with nonzero modulus.
    pub nonzeros: usize,
    /// Maximum distance of a coordinate from satisfying stationarity.
    pub kkt: f64,
    /// Current inverse step size.
    pub lipschitz: f64,
}

/// Terminal measurements for the returned coefficients.
#[derive(Clone, Copy, Debug)]
#[must_use]
#[non_exhaustive]
pub struct LassoReport {
    /// Initial residual, convergence, stagnation, or exhausted iteration budget.
    pub termination: Termination,
    /// Last committed state.
    pub state: LassoState,
    /// Absolute stationarity threshold.
    pub threshold: f64,
    /// Total number of rejected curvature trials.
    pub backtracks: usize,
}

/// Failure before a valid iterate could be committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LassoError {
    /// Invalid penalty, inverse step or shrinkage threshold.
    InvalidParameter,
    /// Invalid shape, workspace allocation or operator failure.
    Workspace(ComplexWorkspaceError),
    /// Nonfinite data or unrepresentable numerical result.
    Numerical,
    /// No valid majorizing step was found within the search budget.
    LineSearch,
}

impl From<ComplexWorkspaceError> for LassoError {
    fn from(error: ComplexWorkspaceError) -> Self {
        Self::Workspace(error)
    }
}

impl core::fmt::Display for LassoError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidParameter => f.write_str("invalid LASSO parameter"),
            Self::Workspace(e) => write!(f, "{e}"),
            Self::Numerical => f.write_str("unrepresentable LASSO result or nonfinite data"),
            Self::LineSearch => f.write_str("LASSO backtracking exhausted"),
        }
    }
}
impl core::error::Error for LassoError {}

fn checked(value: f64) -> Result<f64, LassoError> {
    value
        .is_finite()
        .then_some(value)
        .ok_or(LassoError::Numerical)
}

/// Phase-preserving soft threshold at a nonnegative radius.
///
/// # Errors
/// Rejects invalid radii and nonfinite or unrepresentable magnitudes.
pub fn complex_shrink(value: Complex64, radius: f64) -> Result<Complex64, LassoError> {
    if !radius.is_finite() || radius < 0.0 {
        return Err(LassoError::InvalidParameter);
    }
    let magnitude = checked(value.norm())?;
    Ok(if magnitude <= radius {
        ZERO
    } else {
        value.scale((magnitude - radius) / magnitude)
    })
}

/// Reusable storage of four complex column vectors and one row vector.
/// No matrix, Gram product or iteration history is retained.
pub struct ComplexLassoWorkspace {
    base: Vec<Complex64>,
    gradient: Vec<Complex64>,
    trial: Vec<Complex64>,
    delta: Vec<Complex64>,
    image: Vec<Complex64>,
}
