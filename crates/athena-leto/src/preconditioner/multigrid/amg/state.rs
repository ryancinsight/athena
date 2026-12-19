//! The AMG preconditioner state: sparse helpers, the hierarchy owner, and
//! its constructors.

use super::super::{AMGConfig, AMGHierarchy, AMGStatistics, MultigridLevel};
use crate::LetoBackendError;
use eunomia::RealField;
use leto_ops::{CsrMatrix, OwnedNumericLu, RealScalar, spgemm};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use super::coarse::{prepare_coarse_factor, validate_matrix};
use super::cycle::AMGLevelWorkspace;

pub(super) fn sparse_product<T: RealField + Copy + RealScalar>(
    lhs: &CsrMatrix<T>,
    rhs: &CsrMatrix<T>,
) -> Result<CsrMatrix<T>, LetoBackendError> {
    spgemm(lhs, rhs).map_err(|error| {
        LetoBackendError::Leto(leto::LetoError::InvalidInput(format!(
            "AMG sparse product failed: {error}"
        )))
    })
}

/// Accumulated wall-clock time of completed multigrid cycles.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CycleTiming {
    total: Duration,
    cycles: u64,
}

impl CycleTiming {
    pub(super) fn record(&mut self, elapsed: Duration) {
        self.total = self.total.saturating_add(elapsed);
        self.cycles = self.cycles.saturating_add(1);
    }

    pub(super) fn mean(self) -> Option<Duration> {
        let cycles = u32::try_from(self.cycles).ok()?;
        if cycles == 0 {
            None
        } else {
            Some(self.total / cycles)
        }
    }
}

/// Algebraic Multigrid preconditioner.
///
/// Builds a hierarchy of coarsened systems with transfer operators and
/// smoothers, then applies the configured fixed cycle as the preconditioning action. The
/// constructor assembles the hierarchy once; [`Self::apply_to`] and the
/// Athena seam share one cycle body. The coarsest operator is factored at
/// setup, not during each application; setup fails if Leto cannot factor it.
///
/// # Krylov compatibility
///
/// CG and MINRES require an SPD preconditioner: use a symmetric positive
/// definite Galerkin hierarchy with stable, balanced adjoint smoothing
/// (the default V-cycle with Gauss-Seidel is such a configuration). The
/// caller must ensure cached transfers and any custom settings satisfy
/// that contract. Repeated identical W corrections preserve symmetry under
/// the same conditions, but F-cycles need not be symmetric. For nonsymmetric
/// operators or configurations, use a suitable solver such as GMRES.
/// All cycles have fixed traversal and sweep counts, independent of the RHS.
#[derive(Clone)]
pub struct AlgebraicMultigrid<T: RealField + Copy + RealScalar> {
    /// Multigrid hierarchy levels
    pub(super) levels: Vec<MultigridLevel<T>>,
    /// AMG configuration
    pub(super) config: AMGConfig<T>,
    /// Performance statistics
    pub(super) statistics: AMGStatistics,
    /// Setup completion flag
    pub(super) is_setup: bool,
    /// Optional cached hierarchy operators
    pub(super) hierarchy: Option<AMGHierarchy<T>>,
    /// Immutable prepared Leto factor, shared across unchanged clones.
    pub(super) coarse_factor: Option<Arc<OwnedNumericLu<T>>>,
    /// Reusable cycle vectors, serialized per preconditioner application.
    pub(super) workspace: Arc<Mutex<Option<Vec<AMGLevelWorkspace<T>>>>>,
    /// Wall-clock time of completed cycles. Shared across clones of one hierarchy.
    pub(super) cycle_timing: Arc<Mutex<CycleTiming>>,
}

impl<T: RealField + Copy + eunomia::FloatElement + RealScalar> AlgebraicMultigrid<T> {
    /// Create a new AMG preconditioner.
    ///
    /// # Errors
    ///
    /// Returns invalid matrix input, a coarsening, interpolation, or
    /// sparse-product failure, or failure to factor the final coarse matrix.
    pub fn new(matrix: &CsrMatrix<T>, config: AMGConfig<T>) -> Result<Self, LetoBackendError> {
        let mut amg = Self {
            levels: Vec::new(),
            config,
            statistics: AMGStatistics::default(),
            is_setup: false,
            hierarchy: None,
            coarse_factor: None,
            workspace: Arc::new(Mutex::new(None)),
            cycle_timing: Arc::new(Mutex::new(CycleTiming::default())),
        };

        amg.setup(matrix)?;
        Ok(amg)
    }

    /// Create a new AMG preconditioner with a specified configuration.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_config(
        matrix: &CsrMatrix<T>,
        config: AMGConfig<T>,
    ) -> Result<Self, LetoBackendError> {
        Self::new(matrix, config)
    }

    /// Create a new AMG preconditioner with a pre-existing hierarchy.
    ///
    /// # Errors
    ///
    /// See [`Self::new`].
    pub fn with_hierarchy(
        matrix: &CsrMatrix<T>,
        config: AMGConfig<T>,
        hierarchy: AMGHierarchy<T>,
    ) -> Result<Self, LetoBackendError> {
        let mut amg = Self {
            levels: Vec::new(),
            config,
            statistics: AMGStatistics::default(),
            is_setup: false,
            hierarchy: Some(hierarchy),
            coarse_factor: None,
            workspace: Arc::new(Mutex::new(None)),
            cycle_timing: Arc::new(Mutex::new(CycleTiming::default())),
        };

        amg.setup(matrix)?;
        Ok(amg)
    }

    /// Get the current hierarchy for caching.
    #[must_use]
    pub fn get_hierarchy(&self) -> AMGHierarchy<T> {
        AMGHierarchy::from_levels(&self.levels)
    }

    /// The configured strategy vocabulary.
    #[must_use]
    pub const fn config(&self) -> &AMGConfig<T> {
        &self.config
    }

    /// Hierarchy statistics, including the mean cycle time measured so far.
    #[must_use]
    pub fn statistics(&self) -> AMGStatistics {
        let mut snapshot = self.statistics.clone();
        if let Ok(timing) = self.cycle_timing.lock() {
            snapshot.solve_time_per_cycle = timing.mean();
        }
        snapshot
    }

    pub(super) fn record_cycle(&self, elapsed: Duration) {
        if let Ok(mut timing) = self.cycle_timing.lock() {
            timing.record(elapsed);
        }
    }

    /// Recompute the hierarchy operators for a new matrix with the same
    /// sparsity pattern.
    ///
    /// # Errors
    ///
    /// Returns [`leto::LetoError::InvalidInput`] when the hierarchy was never
    /// assembled or a level lacks its transfer operators, and the
    /// sparse-product or coarse-factorization failure otherwise. A failed
    /// recompute leaves the old hierarchy and factor unchanged.
    pub fn recompute(&mut self, fine_matrix: &CsrMatrix<T>) -> Result<(), LetoBackendError> {
        if self.levels.is_empty() {
            return Err(LetoBackendError::Leto(leto::LetoError::InvalidInput(
                "AMG hierarchy not initialized".to_string(),
            )));
        }

        validate_matrix(fine_matrix)?;
        let current_matrix = &self.levels[0].matrix;
        if fine_matrix.nrows() != current_matrix.nrows()
            || fine_matrix.row_ptr() != current_matrix.row_ptr()
            || fine_matrix.col_indices() != current_matrix.col_indices()
        {
            return Err(LetoBackendError::Leto(leto::LetoError::InvalidInput(
                "AMG recompute requires unchanged fine dimensions and sparsity pattern".to_string(),
            )));
        }
        let started = std::time::Instant::now();
        // Stage all numerical state before publication, including the factor.
        // An unsuccessful recompute must leave the previous cycle usable.
        let mut levels = self.levels.clone();
        levels[0].matrix = fine_matrix.clone();
        levels[0].smoother = self.create_smoother(fine_matrix);

        for i in 0..levels.len() - 1 {
            let current = &levels[i];
            let (Some(restriction), Some(interpolation)) =
                (&current.restriction, &current.interpolation)
            else {
                return Err(LetoBackendError::Leto(leto::LetoError::InvalidInput(
                    "Missing transfer operators".to_string(),
                )));
            };
            let temp = sparse_product(restriction, &current.matrix)?;
            let coarse_matrix = sparse_product(&temp, interpolation)?;
            validate_matrix(&coarse_matrix)?;
            let smoother = self.create_smoother(&coarse_matrix);
            levels[i + 1].matrix = coarse_matrix;
            levels[i + 1].smoother = smoother;
        }

        let Some(coarsest) = levels.last() else {
            return Err(LetoBackendError::Leto(leto::LetoError::InvalidInput(
                "AMG hierarchy not initialized".to_string(),
            )));
        };
        let factor = prepare_coarse_factor(&coarsest.matrix)?;
        self.levels = levels;
        self.coarse_factor = Some(factor);
        self.compute_complexities();
        self.statistics.setup_time = Some(started.elapsed());
        self.cycle_timing = Arc::new(Mutex::new(CycleTiming::default()));

        Ok(())
    }
}
