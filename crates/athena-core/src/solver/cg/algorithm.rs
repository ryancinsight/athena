use core::marker::PhantomData;
use eunomia::NumericElement;

use crate::{
    CgWorkspace, ConvergencePolicy, IterationObserver, IterationState, KrylovBackend,
    LinearOperator, NoObserver, Preconditioner, SolveError, SolveReport, Termination,
};

use super::super::dimension::validate_dimensions;
use super::super::finite::require_finite_solution;
use super::state::{CgState, ResidualState, Stage, curvature_termination};

type ExecutionResult<B, T> = Result<T, SolveError<<B as KrylovBackend>::Error>>;

/// Zero-sized preconditioned conjugate-gradient algorithm marker.
///
/// Scheduled checks monitor the recurrence residual. Prospective convergence,
/// curvature failure and budget exhaustion additionally measure `b - A x`.
/// Only that original-system residual can establish successful termination.
///
/// Once the recurrence residual `r_k` meets the threshold, a measured
/// `‖b - A x_k‖ - ‖r_k‖ > threshold` bounds the gap `(b - A x_k) - r_k`
/// above the threshold. The gap sums the local rounding errors of the updates
/// and the recurrence has no term that reduces it (Cools et al.,
/// arXiv:1601.07068, (2.11) and (2.15); Greenbaum 1997, abstract only), so
/// the solve ends as [`Termination::Stagnated`], or as
/// [`Termination::MaxIterations`] when the budget ends at that check. A
/// smaller difference keeps iterating.
///
/// A zero `<r, z>` ends the solve after the iteration that produced it. A
/// zero `<p, A p>` ends it inside the next step, whose product `A p` is
/// already applied: [`SolveReport::operator_applications`] counts that
/// abandoned product, [`SolveReport::iterations`] does not. The recurrence
/// does not fix which of the two products reaches zero first.
///
/// # Termination
///
/// The converged exits, [`crate::Termination::InitialResidual`] and
/// [`crate::Termination::Converged`],
/// check the solution entries before they report. A `NaN` or an infinity
/// changes the termination to [`crate::Termination::NonFinite`], and the
/// residual fields keep the values the exit measured. Budget and breakdown
/// exits stay unchecked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cg<B>(PhantomData<fn() -> B>);

impl<B: KrylovBackend> Cg<B> {
    /// Solve `A x = b` into caller-owned `solution`.
    ///
    /// # Errors
    ///
    /// Returns a dimension or backend failure. Numerical termination such as
    /// non-positive curvature is returned value-semantically in
    /// [`SolveReport`].
    pub fn solve_into<O, P>(
        backend: &B,
        operator: &O,
        preconditioner: &P,
        right_hand_side: &B::Vector,
        solution: &mut B::Vector,
        workspace: &mut CgWorkspace<B>,
        policy: ConvergencePolicy<B::Scalar>,
    ) -> Result<SolveReport<B::Scalar>, SolveError<B::Error>>
    where
        O: LinearOperator<B>,
        P: Preconditioner<B>,
    {
        Self::solve_with_observer(
            backend,
            operator,
            preconditioner,
            right_hand_side,
            solution,
            workspace,
            policy,
            &mut NoObserver,
        )
    }

    /// Solve while reporting scheduled and terminal residual checks to `observer`.
    ///
    /// # Errors
    ///
    /// Returns a dimension or backend failure.
    #[expect(
        clippy::too_many_arguments,
        reason = "the solver boundary keeps backend, policies, caller-owned buffers, and observer explicit"
    )]
    pub fn solve_with_observer<O, P, Obs>(
        backend: &B,
        operator: &O,
        preconditioner: &P,
        right_hand_side: &B::Vector,
        solution: &mut B::Vector,
        workspace: &mut CgWorkspace<B>,
        policy: ConvergencePolicy<B::Scalar>,
        observer: &mut Obs,
    ) -> Result<SolveReport<B::Scalar>, SolveError<B::Error>>
    where
        O: LinearOperator<B>,
        P: Preconditioner<B>,
        Obs: IterationObserver<B::Scalar>,
    {
        let mut execution = Execution {
            backend,
            operator,
            preconditioner,
            right_hand_side,
            solution,
            workspace,
            policy,
            observer,
        };
        execution.validate_dimensions(right_hand_side)?;

        let report = match execution.initialize_residual(right_hand_side)? {
            Stage::Continue(residual) => match execution.initialize_direction(residual)? {
                Stage::Continue(state) => execution.iterate(state)?,
                Stage::Complete(report) => report,
            },
            Stage::Complete(report) => report,
        };
        require_finite_solution(
            execution.backend,
            execution.solution,
            &mut execution.workspace.residual,
            &execution.workspace.residual_norm,
            report,
        )
    }
}

struct Execution<'a, B, O, P, Obs>
where
    B: KrylovBackend,
{
    backend: &'a B,
    operator: &'a O,
    preconditioner: &'a P,
    right_hand_side: &'a B::Vector,
    solution: &'a mut B::Vector,
    workspace: &'a mut CgWorkspace<B>,
    policy: ConvergencePolicy<B::Scalar>,
    observer: &'a mut Obs,
}

impl<B, O, P, Obs> Execution<'_, B, O, P, Obs>
where
    B: KrylovBackend,
    O: LinearOperator<B>,
    P: Preconditioner<B>,
    Obs: IterationObserver<B::Scalar>,
{
    fn validate_dimensions(&self, right_hand_side: &B::Vector) -> Result<(), SolveError<B::Error>> {
        let dimension = self.operator.dimension();
        validate_dimensions(&[
            (
                "right-hand side",
                dimension,
                self.backend.vector_len(right_hand_side),
            ),
            (
                "solution",
                dimension,
                self.backend.vector_len(self.solution),
            ),
            ("CG workspace", dimension, self.workspace.len()),
        ])
    }

    fn initialize_residual(
        &mut self,
        right_hand_side: &B::Vector,
    ) -> ExecutionResult<B, Stage<ResidualState<B::Scalar>, B::Scalar>> {
        self.backend
            .copy(
                self.backend.view(right_hand_side),
                self.backend.view_mut(&mut self.workspace.residual),
            )
            .map_err(SolveError::Backend)?;
        let rhs_norm = self
            .backend
            .norm_l2_prepared(
                &self.workspace.residual_norm,
                self.backend.view(&self.workspace.residual),
            )
            .map_err(SolveError::Backend)?;
        let threshold = self.policy.threshold(rhs_norm);

        self.operator
            .apply(
                self.backend,
                self.backend.view(self.solution),
                self.backend.view_mut(&mut self.workspace.image),
            )
            .map_err(SolveError::Backend)?;
        self.backend
            .residual(
                self.backend.view(right_hand_side),
                self.backend.view(&self.workspace.image),
                self.backend.view_mut(&mut self.workspace.residual),
            )
            .map_err(SolveError::Backend)?;

        let initial_residual = self
            .backend
            .norm_l2_prepared(
                &self.workspace.residual_norm,
                self.backend.view(&self.workspace.residual),
            )
            .map_err(SolveError::Backend)?;
        let termination =
            if !rhs_norm.is_finite() || !threshold.is_finite() || !initial_residual.is_finite() {
                Some(Termination::NonFinite)
            } else if initial_residual <= threshold {
                Some(Termination::InitialResidual)
            } else {
                None
            };
        if let Some(termination) = termination {
            return Ok(Stage::Complete(SolveReport::new(
                termination,
                0,
                1,
                0,
                initial_residual,
                initial_residual,
                threshold,
            )));
        }

        Ok(Stage::Continue(ResidualState {
            initial_residual,
            threshold,
        }))
    }

    fn initialize_direction(
        &mut self,
        residual: ResidualState<B::Scalar>,
    ) -> ExecutionResult<B, Stage<CgState<B::Scalar>, B::Scalar>> {
        self.preconditioner
            .apply(
                self.backend,
                self.backend.view(&self.workspace.residual),
                self.backend
                    .view_mut(&mut self.workspace.preconditioned_residual),
            )
            .map_err(SolveError::Backend)?;
        self.backend
            .copy(
                self.backend.view(&self.workspace.preconditioned_residual),
                self.backend.view_mut(&mut self.workspace.direction),
            )
            .map_err(SolveError::Backend)?;
        let rho = self
            .backend
            .dot_prepared(
                &self.workspace.residual_preconditioned_dot,
                self.backend.view(&self.workspace.residual),
                self.backend.view(&self.workspace.preconditioned_residual),
            )
            .map_err(SolveError::Backend)?;

        if let Some(termination) = curvature_termination(rho) {
            return Ok(Stage::Complete(SolveReport::new(
                termination,
                0,
                1,
                1,
                residual.initial_residual,
                residual.initial_residual,
                residual.threshold,
            )));
        }

        Ok(Stage::Continue(CgState {
            initial_residual: residual.initial_residual,
            last_residual: residual.initial_residual,
            recurrence_residual: residual.initial_residual,
            last_true_residual_iteration: 0,
            threshold: residual.threshold,
            rho,
            operator_applications: 1,
            preconditioner_applications: 1,
        }))
    }

    fn iterate(
        &mut self,
        mut state: CgState<B::Scalar>,
    ) -> Result<SolveReport<B::Scalar>, SolveError<B::Error>> {
        for iteration in 1..=self.policy.max_iterations() {
            if let Some(report) = self.step(iteration, &mut state)? {
                return Ok(report);
            }
        }
        Ok(state.report(Termination::MaxIterations, self.policy.max_iterations()))
    }

    fn step(
        &mut self,
        iteration: usize,
        state: &mut CgState<B::Scalar>,
    ) -> Result<Option<SolveReport<B::Scalar>>, SolveError<B::Error>> {
        self.operator
            .apply(
                self.backend,
                self.backend.view(&self.workspace.direction),
                self.backend.view_mut(&mut self.workspace.image),
            )
            .map_err(SolveError::Backend)?;
        state.operator_applications += 1;

        let denominator = self
            .backend
            .dot_prepared(
                &self.workspace.direction_image_dot,
                self.backend.view(&self.workspace.direction),
                self.backend.view(&self.workspace.image),
            )
            .map_err(SolveError::Backend)?;
        if let Some(termination) = curvature_termination(denominator) {
            return self
                .finish_curvature_failure(termination, iteration - 1, state)
                .map(Some);
        }

        let alpha = state.rho / denominator;
        self.backend
            .fused_cg_update(
                self.backend.view_mut(self.solution),
                self.backend.view(&self.workspace.direction),
                self.backend.view_mut(&mut self.workspace.residual),
                self.backend.view(&self.workspace.image),
                alpha,
            )
            .map_err(SolveError::Backend)?;

        if self.policy.should_check(iteration)
            && let Some(report) = self.check_residual(iteration, state)?
        {
            return Ok(Some(report));
        }
        self.prepare_direction(iteration, state)
    }

    fn check_residual(
        &mut self,
        iteration: usize,
        state: &mut CgState<B::Scalar>,
    ) -> Result<Option<SolveReport<B::Scalar>>, SolveError<B::Error>> {
        state.recurrence_residual = self.recurrence_norm()?;
        state.last_residual = state.recurrence_residual;
        if !state.last_residual.is_finite()
            || state.last_residual <= state.threshold
            || iteration == self.policy.max_iterations()
        {
            self.measure_original_residual(iteration, state)?;
        }
        self.observer.observe(IterationState::new(
            iteration,
            state.last_residual,
            state.threshold,
        ));
        let termination = if !state.last_residual.is_finite() {
            Some(Termination::NonFinite)
        } else if state.last_residual <= state.threshold {
            Some(Termination::Converged)
        } else if iteration == self.policy.max_iterations() {
            Some(Termination::MaxIterations)
        } else if state.stalled() {
            Some(Termination::Stagnated)
        } else {
            None
        };
        Ok(termination.map(|reason| state.report(reason, iteration)))
    }

    fn prepare_direction(
        &mut self,
        iteration: usize,
        state: &mut CgState<B::Scalar>,
    ) -> Result<Option<SolveReport<B::Scalar>>, SolveError<B::Error>> {
        self.preconditioner
            .apply(
                self.backend,
                self.backend.view(&self.workspace.residual),
                self.backend
                    .view_mut(&mut self.workspace.preconditioned_residual),
            )
            .map_err(SolveError::Backend)?;
        state.preconditioner_applications += 1;
        let next_rho = self
            .backend
            .dot_prepared(
                &self.workspace.residual_preconditioned_dot,
                self.backend.view(&self.workspace.residual),
                self.backend.view(&self.workspace.preconditioned_residual),
            )
            .map_err(SolveError::Backend)?;
        if let Some(termination) = curvature_termination(next_rho) {
            return self
                .finish_curvature_failure(termination, iteration, state)
                .map(Some);
        }

        let beta = next_rho / state.rho;
        self.backend
            .combine_direction(
                self.backend.view_mut(&mut self.workspace.direction),
                self.backend.view(&self.workspace.preconditioned_residual),
                beta,
            )
            .map_err(SolveError::Backend)?;
        state.rho = next_rho;
        Ok(None)
    }

    fn finish_curvature_failure(
        &mut self,
        termination: Termination,
        iterations: usize,
        state: &mut CgState<B::Scalar>,
    ) -> ExecutionResult<B, SolveReport<B::Scalar>> {
        // A zero product can mean exact convergence, underflow or a singular
        // preconditioner. Only the original-system residual distinguishes them.
        if state.last_true_residual_iteration != iterations {
            state.recurrence_residual = self.recurrence_norm()?;
            self.measure_original_residual(iterations, state)?;
            self.observer.observe(IterationState::new(
                iterations,
                state.last_residual,
                state.threshold,
            ));
        }
        let termination = if !state.last_residual.is_finite() {
            Termination::NonFinite
        } else if state.last_residual <= state.threshold {
            Termination::Converged
        } else if termination == Termination::Breakdown && state.stalled() {
            Termination::Stagnated
        } else {
            termination
        };
        Ok(state.report(termination, iterations))
    }

    fn recurrence_norm(&self) -> ExecutionResult<B, B::Scalar> {
        self.backend
            .norm_l2_prepared(
                &self.workspace.residual_norm,
                self.backend.view(&self.workspace.residual),
            )
            .map_err(SolveError::Backend)
    }

    fn measure_original_residual(
        &mut self,
        iteration: usize,
        state: &mut CgState<B::Scalar>,
    ) -> ExecutionResult<B, ()> {
        // Ap and z are dead after updating x/r or deciding to terminate.
        // Reuse them for Ax and b-Ax without disturbing the CG recurrence.
        self.operator
            .apply(
                self.backend,
                self.backend.view(self.solution),
                self.backend.view_mut(&mut self.workspace.image),
            )
            .map_err(SolveError::Backend)?;
        state.operator_applications += 1;
        self.backend
            .residual(
                self.backend.view(self.right_hand_side),
                self.backend.view(&self.workspace.image),
                self.backend
                    .view_mut(&mut self.workspace.preconditioned_residual),
            )
            .map_err(SolveError::Backend)?;
        state.last_residual = self
            .backend
            .norm_l2_prepared(
                &self.workspace.checked_residual_norm,
                self.backend.view(&self.workspace.preconditioned_residual),
            )
            .map_err(SolveError::Backend)?;
        state.last_true_residual_iteration = iteration;
        Ok(())
    }
}
