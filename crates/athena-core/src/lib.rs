//! Backend-neutral solver law for Athena.
//!
//! This crate owns convergence policy, operator and preconditioner contracts,
//! reusable Krylov workspaces, and solver recurrences. Storage and arithmetic
//! are supplied by a [`KrylovBackend`], so the same recurrence monomorphizes
//! over Leto host arrays and Hephaestus device buffers without dynamic
//! dispatch.

#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

extern crate alloc;

/// Backend contracts.
pub mod backend;
/// Host-native complex linear operators and flexible GMRES.
pub mod complex;
/// Convergence policy.
pub mod convergence;
/// Solver error vocabulary.
pub mod error;
/// Linear-operator contracts.
pub mod operator;
/// Preconditioner contracts and policies.
pub mod preconditioner;
/// Allocation-free iteration and solve reports.
pub mod report;
/// One-time matrix scale for relative guards.
pub mod scale;
/// Iterative solver implementations.
pub mod solver;

pub use backend::KrylovBackend;
pub use complex::lasso::{
    ComplexLassoWorkspace, ComplexRectangularOperator, LassoError, LassoMethod, LassoOptions,
    LassoReport, LassoState, complex_shrink,
};
pub use complex::{
    Complex64, ComplexGmresWorkspace, ComplexIdentity, ComplexLinearOperator,
    ComplexPreconditioner, ComplexWorkspaceError,
};
pub use convergence::{
    AbsoluteTolerance, ConvergencePolicy, InvalidConvergencePolicy, RelativeTolerance,
    residual_noise_floor,
};
pub use error::SolveError;
pub use operator::{LinearOperator, RectangularOperator};
pub use preconditioner::{Identity, Preconditioner};
pub use report::{IterationObserver, IterationState, NoObserver, SolveReport, Termination};
pub use scale::MatrixScale;
pub use solver::{
    BiCgStab, BiCgStabWorkspace, Cg, CgWorkspace, Chebyshev, ChebyshevWorkspace, DeflatedCg,
    DeflatedOperator, DeflationSubspace, DeflationSubspaceError, Gmres, GmresWorkspace, Lsqr,
    LsqrWorkspace, Minres, MinresWorkspace, SpectralBounds, SpectralBoundsError,
};
