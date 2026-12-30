//! The chain's cold path: the zero-iterate solve sequence and the
//! constructor/configurator surface.

use super::state::LinearSolverChain;
use athena_core::{ConvergencePolicy, Identity};
use eunomia::{FloatElement, NumericElement, RealField};
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};
use std::fmt::Debug;

use crate::{
    AMGConfig, AlgebraicMultigrid, BlockDiagonalPreconditioner, ComponentBlockPreconditioner,
    IncompleteLu, LetoBackendError, SaddlePhysics, SimplePreconditioner, VelocityComponentCount,
};

impl<T: RealField + Copy + FloatElement + RealScalar + Debug> LinearSolverChain<T> {
    /// Create a new solver chain with the given convergence policy.
    ///
    /// Defaults: `direct_threshold` = 2,048; `krylov_restart` = 100.
    #[must_use]
    pub fn new(policy: ConvergencePolicy<T>) -> Self {
        Self {
            policy,
            saddle_physics: SaddlePhysics::compatibility(),
            velocity_components: VelocityComponentCount::three_dimensional(),
            direct_threshold: 2_048,
            krylov_restart: 100,
        }
    }

    /// Override the Schur viscosity and pressure-mass scale.
    ///
    /// The default is [`SaddlePhysics::compatibility`], which leaves the
    /// historical Schur diagonal unchanged.
    #[must_use]
    pub const fn with_saddle_physics(mut self, physics: SaddlePhysics<T>) -> Self {
        self.saddle_physics = physics;
        self
    }

    /// Override the component-block velocity-component count.
    ///
    /// The default is three. A two-dimensional problem passes
    /// [`VelocityComponentCount::new`]`(2)` so the component tier is not
    /// skipped for an even velocity count.
    #[must_use]
    pub const fn with_velocity_components(mut self, components: VelocityComponentCount) -> Self {
        self.velocity_components = components;
        self
    }

    /// Override the DOF count threshold below which direct LU is used.
    #[must_use]
    pub const fn with_direct_threshold(mut self, threshold: usize) -> Self {
        self.direct_threshold = threshold;
        self
    }

    /// Override the GMRES restart parameter.
    #[must_use]
    pub const fn with_krylov_restart(mut self, restart: usize) -> Self {
        self.krylov_restart = restart;
        self
    }

    /// Solve `A·x = b` from a zero iterate using the tiered fallback.
    ///
    /// # Errors
    ///
    /// Below the direct threshold, forwards [`Self::solve_direct`] failures
    /// unchanged. At or above it only iterative tiers run and convergence
    /// does not establish uniqueness. Use [`Self::solve_direct`] to require LU.
    pub fn solve(
        &self,
        matrix: &CsrMatrix<T>,
        rhs: &Array1<T>,
        n_velocity_dof: usize,
    ) -> Result<Array1<T>, LetoBackendError> {
        let n_total_dof = rhs.shape()[0];
        let n_pressure_dof = n_total_dof.saturating_sub(n_velocity_dof);
        if matrix.nrows() < self.direct_threshold {
            return self.solve_direct(matrix, rhs);
        }
        let mut x = Array1::zeros([n_total_dof]);

        let restart = std::cmp::min(self.krylov_restart, n_total_dof.max(1));
        let zero = |x: &mut Array1<T>| x.fill(<T as NumericElement>::ZERO);

        let component = ComponentBlockPreconditioner::with_velocity_components(
            matrix,
            n_velocity_dof,
            n_pressure_dof,
            self.velocity_components,
        );
        if self.tier(
            "LinearSolverChain: GMRES+ComponentBlock",
            matrix,
            rhs,
            &mut x,
            restart,
            component,
            zero,
        ) {
            return Ok(x);
        }
        let simple = SimplePreconditioner::with_physics(
            matrix,
            n_velocity_dof,
            n_pressure_dof,
            self.saddle_physics,
        );
        if self.tier(
            "LinearSolverChain: GMRES+SIMPLE",
            matrix,
            rhs,
            &mut x,
            restart,
            simple,
            zero,
        ) {
            return Ok(x);
        }
        let amg = AlgebraicMultigrid::new(matrix, AMGConfig::default());
        if self.tier(
            "LinearSolverChain: GMRES+AMG",
            matrix,
            rhs,
            &mut x,
            restart,
            amg,
            zero,
        ) {
            return Ok(x);
        }
        let block = BlockDiagonalPreconditioner::with_physics(
            matrix,
            n_velocity_dof,
            n_pressure_dof,
            self.saddle_physics,
        );
        let block_built = block.is_ok();
        if self.tier(
            "LinearSolverChain: GMRES+BlockDiag",
            matrix,
            rhs,
            &mut x,
            restart,
            block,
            zero,
        ) {
            return Ok(x);
        }
        // Skip the unpreconditioned tier when a block preconditioner was
        // built but stagnated — for saddle-point systems the plain solve is
        // strictly worse.
        if !block_built
            && self.tier(
                "LinearSolverChain: GMRES unpreconditioned",
                matrix,
                rhs,
                &mut x,
                restart,
                Ok(Identity),
                zero,
            )
        {
            return Ok(x);
        }
        let ilu = IncompleteLu::from_csr(matrix);
        if self.tier(
            "LinearSolverChain: GMRES+ILU",
            matrix,
            rhs,
            &mut x,
            restart,
            ilu,
            zero,
        ) {
            return Ok(x);
        }
        self.last_resort(matrix, rhs, &mut x, "LinearSolverChain")?;
        Ok(x)
    }
}
