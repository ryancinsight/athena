use alloc::vec::Vec;

use crate::{ConvergencePolicy, SolveError, SolveReport, Termination, residual_noise_floor};

use super::execution::{Counters, Rotation, norm, normalized};
use super::{
    Complex64, ComplexLinearOperator, ComplexPreconditioner, ComplexWorkspaceError, ZERO, finite,
};

/// Reusable native complex flexible restarted GMRES workspace.
///
/// Reserves O(n m + m²) complex storage for n unknowns and restart width m.
/// Construction is the sole workspace allocation point; each solve preserves
/// the caller's initial iterate and uses the same buffers. The requested
/// restart is capped at the complex dimension, never rounded upward.
pub struct ComplexGmresWorkspace {
    dimension: usize,
    restart: usize,
    pub(super) basis: Vec<Complex64>,
    pub(super) directions: Vec<Complex64>,
    pub(super) hessenberg: Vec<Complex64>,
    pub(super) rotations: Vec<Rotation>,
    pub(super) transformed: Vec<Complex64>,
    pub(super) coefficients: Vec<Complex64>,
    pub(super) permutation: Vec<usize>,
    pub(super) residual: Vec<Complex64>,
    pub(super) work: Vec<Complex64>,
    candidate: Vec<Complex64>,
}

pub(super) fn filled<T: Clone>(length: usize, value: T) -> Result<Vec<T>, ComplexWorkspaceError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(length)
        .map_err(|_| ComplexWorkspaceError::Allocation)?;
    result.resize(length, value);
    Ok(result)
}

impl ComplexGmresWorkspace {
    /// Allocate the workspace for a fixed complex dimension and restart.
    ///
    /// # Errors
    /// Rejects zero dimensions, zero restart, shape overflow or allocation failure.
    pub fn new(restart: usize, dimension: usize) -> Result<Self, ComplexWorkspaceError> {
        if restart == 0 || dimension == 0 {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        let restart = restart.min(dimension);
        let rows = restart
            .checked_add(1)
            .ok_or(ComplexWorkspaceError::InvalidShape)?;
        let count = |length: usize, width: usize| {
            length
                .checked_mul(width)
                .ok_or(ComplexWorkspaceError::InvalidShape)
        };
        Ok(Self {
            dimension,
            restart,
            basis: filled(count(dimension, rows)?, ZERO)?,
            directions: filled(count(dimension, restart)?, ZERO)?,
            hessenberg: filled(count(rows, restart)?, ZERO)?,
            rotations: filled(restart, Rotation::IDENTITY)?,
            transformed: filled(rows, ZERO)?,
            coefficients: filled(restart, ZERO)?,
            permutation: filled(restart, 0)?,
            residual: filled(dimension, ZERO)?,
            work: filled(dimension, ZERO)?,
            candidate: filled(dimension, ZERO)?,
        })
    }

    /// Complex system dimension.
    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    /// Actual restart width, no larger than the complex dimension.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.restart
    }

    /// Payload bytes reserved by the workspace vectors, excluding allocator
    /// metadata and any storage belonging to the operator or preconditioner.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        let complex = self.basis.capacity()
            + self.directions.capacity()
            + self.hessenberg.capacity()
            + self.transformed.capacity()
            + self.coefficients.capacity()
            + self.residual.capacity()
            + self.work.capacity()
            + self.candidate.capacity();
        complex * core::mem::size_of::<Complex64>()
            + self.rotations.capacity() * core::mem::size_of::<Rotation>()
            + self.permutation.capacity() * core::mem::size_of::<usize>()
    }

    /// Solve A x = b, modifying the supplied initial iterate.
    ///
    /// The Arnoldi residual estimate determines when to attempt an update;
    /// only a freshly evaluated unpreconditioned norm of `b - A x` can report
    /// convergence. True residuals are evaluated after every restart or
    /// early cycle exit. A deficient reduced factor is recovered using
    /// column-pivoted unitary QR, giving a basic rank-truncated correction
    /// rather than a minimum-norm solution. A failed numerical update
    /// preserves the last committed iterate. Iterations never exceed the
    /// supplied policy's exact budget, including partial final restarts.
    /// The policy check interval pertains to iteration observers, which this
    /// slice-based interface does not currently expose.
    ///
    /// # Errors
    /// Returns a dimension or operator execution error.
    pub fn solve<O: ComplexLinearOperator, P: ComplexPreconditioner>(
        &mut self,
        operator: &O,
        preconditioner: &P,
        right_hand_side: &[Complex64],
        solution: &mut [Complex64],
        policy: ConvergencePolicy<f64>,
    ) -> Result<SolveReport<f64>, SolveError<ComplexWorkspaceError>> {
        for (context, actual) in [
            ("complex operator", operator.dimension()),
            ("right-hand side", right_hand_side.len()),
            ("solution", solution.len()),
        ] {
            if actual != self.dimension {
                return Err(SolveError::DimensionMismatch {
                    context,
                    expected: self.dimension,
                    actual,
                });
            }
        }

        let rhs_norm = norm(right_hand_side);
        let threshold = policy.threshold(rhs_norm);
        let initial = self.true_residual(operator, right_hand_side, solution)?;
        let mut state = Counters::new(initial, threshold);
        if !rhs_norm.is_finite()
            || !threshold.is_finite()
            || !initial.is_finite()
            || !solution.iter().copied().all(finite)
        {
            return Ok(state.report(Termination::NonFinite));
        }
        if initial <= threshold {
            return Ok(state.report(Termination::InitialResidual));
        }

        let noise = residual_noise_floor(self.dimension, rhs_norm);
        while state.iterations < policy.max_iterations() {
            let previous = state.last;
            self.prepare_cycle(previous);
            let limit = self.restart.min(policy.max_iterations() - state.iterations);
            let (count, happy) = match self.cycle(operator, preconditioner, limit, &mut state)? {
                Ok(result) => result,
                Err(termination) => return Ok(state.report(termination)),
            };
            if let Err(termination) = self.triangular_solve(count) {
                return Ok(state.report(termination));
            }
            let current =
                self.commit_candidate(operator, right_hand_side, solution, count, &mut state)?;
            if !current.is_finite() {
                return Ok(state.report(Termination::NonFinite));
            }
            state.last = current;
            if current <= threshold {
                return Ok(state.report(Termination::Converged));
            }
            if happy {
                return Ok(state.report(Termination::Breakdown));
            }
            if state.iterations == policy.max_iterations() {
                return Ok(state.report(Termination::MaxIterations));
            }
            if current - initial > noise {
                return Ok(state.report(Termination::Diverged));
            }
            if previous - current <= noise {
                return Ok(state.report(Termination::Stagnated));
            }
        }
        Ok(state.report(Termination::MaxIterations))
    }

    fn prepare_cycle(&mut self, residual_norm: f64) {
        self.hessenberg.fill(ZERO);
        self.transformed.fill(ZERO);
        self.transformed[0] = Complex64::new(residual_norm, 0.0);
        for (basis, residual) in self.basis[..self.dimension].iter_mut().zip(&self.residual) {
            *basis = normalized(*residual, residual_norm);
        }
    }

    fn true_residual<O: ComplexLinearOperator>(
        &mut self,
        operator: &O,
        rhs: &[Complex64],
        solution: &[Complex64],
    ) -> Result<f64, SolveError<ComplexWorkspaceError>> {
        operator
            .apply(solution, &mut self.work)
            .map_err(SolveError::Backend)?;
        for ((target, rhs_entry), product) in self.residual.iter_mut().zip(rhs).zip(&self.work) {
            *target = *rhs_entry - *product;
        }
        Ok(norm(&self.residual))
    }

    fn commit_candidate<O: ComplexLinearOperator>(
        &mut self,
        operator: &O,
        rhs: &[Complex64],
        solution: &mut [Complex64],
        count: usize,
        state: &mut Counters,
    ) -> Result<f64, SolveError<ComplexWorkspaceError>> {
        self.candidate.copy_from_slice(solution);
        for (direction, coefficient) in self
            .directions
            .chunks_exact(self.dimension)
            .zip(&self.coefficients[..count])
        {
            for (entry, delta) in self.candidate.iter_mut().zip(direction) {
                *entry += *coefficient * *delta;
            }
        }
        if !self.candidate.iter().copied().all(finite) {
            return Ok(f64::NAN);
        }
        operator
            .apply(&self.candidate, &mut self.work)
            .map_err(SolveError::Backend)?;
        state.operator_applications += 1;
        for ((target, rhs_entry), product) in self.residual.iter_mut().zip(rhs).zip(&self.work) {
            *target = *rhs_entry - *product;
        }
        let current = norm(&self.residual);
        if current.is_finite() {
            solution.copy_from_slice(&self.candidate);
        }
        Ok(current)
    }
}
