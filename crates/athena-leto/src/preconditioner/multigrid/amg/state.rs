//! The AMG preconditioner state: sparse helpers, the hierarchy owner, and
//! its constructors.

use super::super::{AMGConfig, AMGHierarchy, AMGStatistics, MultigridLevel};
use crate::LetoBackendError;
use eunomia::RealField;
use leto_ops::{CsrMatrix, RealScalar, spgemm};
use std::sync::{Arc, Mutex};
use std::time::Duration;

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
/// smoothers, then applies V-cycles as the preconditioning action. The
/// constructor assembles the hierarchy once; [`Self::apply_to`] and the
/// Athena seam below share one cycle body.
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
    /// Reusable V-cycle vectors, serialized per preconditioner application.
    pub(super) workspace: Arc<Mutex<Option<Vec<AMGLevelWorkspace<T>>>>>,
    /// Wall-clock time of completed cycles. Shared across clones of one hierarchy.
    pub(super) cycle_timing: Arc<Mutex<CycleTiming>>,
}

impl<T: RealField + Copy + eunomia::FloatElement + RealScalar> AlgebraicMultigrid<T> {
    /// Create a new AMG preconditioner.
    ///
    /// # Errors
    ///
    /// Returns the coarsening, interpolation, or sparse-product failure of
    /// the hierarchy assembly.
    pub fn new(matrix: &CsrMatrix<T>, config: AMGConfig<T>) -> Result<Self, LetoBackendError> {
        let mut amg = Self {
            levels: Vec::new(),
            config,
            statistics: AMGStatistics::default(),
            is_setup: false,
            hierarchy: None,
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
    /// sparse-product failure otherwise.
    pub fn recompute(&mut self, fine_matrix: &CsrMatrix<T>) -> Result<(), LetoBackendError> {
        if self.levels.is_empty() {
            return Err(LetoBackendError::Leto(leto::LetoError::InvalidInput(
                "AMG hierarchy not initialized".to_string(),
            )));
        }

        // Update the finest level matrix
        self.levels[0].matrix = fine_matrix.clone();
        self.levels[0].smoother = self.create_smoother(fine_matrix);

        // Recompute coarse matrices using existing transfer operators
        for i in 0..self.levels.len() - 1 {
            let (restriction, interpolation) = {
                let current = &self.levels[i];
                match (&current.restriction, &current.interpolation) {
                    (Some(r), Some(p)) => (r, p),
                    _ => {
                        return Err(LetoBackendError::Leto(leto::LetoError::InvalidInput(
                            "Missing transfer operators".to_string(),
                        )));
                    }
                }
            };

            // A_coarse = R * A_fine * P
            let temp = sparse_product(restriction, &self.levels[i].matrix)?;
            let coarse_matrix = sparse_product(&temp, interpolation)?;

            // Update next level
            self.levels[i + 1].matrix = coarse_matrix.clone();
            self.levels[i + 1].smoother = self.create_smoother(&coarse_matrix);
        }

        Ok(())
    }
}
