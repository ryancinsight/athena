//! The finiteness check every solver applies before reporting convergence.

use crate::{KrylovBackend, SolveError, SolveReport, Termination};
use eunomia::NumericElement;

/// Demote a converged `report` to [`Termination::NonFinite`] when `solution`
/// holds a `NaN` or an infinity.
///
/// A converged exit rests on a residual formed through the operator, and an
/// entry of the solution that the operator never reads, such as one in a
/// structurally empty column, cannot reach that residual. Under IEEE
/// arithmetic each entry of `x − x` is zero for a finite entry and `NaN` for
/// either infinity or `NaN`. The norm of that difference cannot overflow on a
/// finite solution even when squaring an entry of `x` would, and it is `NaN`,
/// so not equal to zero, when any entry is not finite.
///
/// `scratch` is any vector of the solution's length and `norm` the norm
/// prepared over it; both are overwritten. The residual fields of `report`
/// keep the values that triggered the check, and exits that do not report
/// convergence pass through unchecked.
///
/// # Errors
///
/// Returns a backend failure.
pub(super) fn require_finite_solution<B: KrylovBackend>(
    backend: &B,
    solution: &B::Vector,
    scratch: &mut B::Vector,
    norm: &B::PreparedNorm,
    mut report: SolveReport<B::Scalar>,
) -> Result<SolveReport<B::Scalar>, SolveError<B::Error>> {
    if !report.converged() {
        return Ok(report);
    }
    let solution = backend.view(solution);
    backend
        .residual(solution, solution, backend.view_mut(scratch))
        .map_err(SolveError::Backend)?;
    let difference = backend
        .norm_l2_prepared(norm, backend.view(scratch))
        .map_err(SolveError::Backend)?;
    if difference != <B::Scalar as NumericElement>::ZERO {
        report.termination = Termination::NonFinite;
    }
    Ok(report)
}
