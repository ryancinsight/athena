//! Leto-backed CPU execution for Athena.
//!
//! The backend maps Athena vectors to Leto arrays and generic associated views
//! to Leto's zero-copy array views. Operator and preconditioner implementations
//! reuse Leto storage and kernels; solver policy and recurrence remain owned by
//! `athena-core`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

/// Leto backend implementation.
pub mod backend;
/// Native complex Leto host operators and preconditioners.
pub mod complex;
mod complex_rectangular;
/// Backend error vocabulary.
pub mod error;
/// Reusable restarted-GMRES workspaces: the runtime restart bridge.
pub mod krylov;
/// Leto-backed linear operators.
pub mod operator;
/// Leto-backed preconditioners.
pub mod preconditioner;
/// Tiered linear-solver fallback chain.
pub mod solver_chain;

pub use backend::{LetoBackend, LetoVectorBlock};
pub use complex::{
    BorrowedComplexDenseOperator, BorrowedComplexJacobi, ComplexGmresWorkspace, ComplexIdentity,
    ComplexJacobi,
};
pub use complex_rectangular::BorrowedComplexRectangularOperator;
pub use error::LetoBackendError;
pub use krylov::KrylovWorkspace;
pub use operator::{
    BorrowedCsrOperator, BorrowedDenseOperator, CsrOperator, PoissonStencilOperator,
    RectangularCsrOperator,
};
pub use preconditioner::{
    AMGConfig, AMGHierarchy, AMGStatistics, AlgebraicDistances, AlgebraicMultigrid,
    BlockDiagonalPreconditioner, ChebyshevSmoother, CoarseningQuality, CoarseningResult,
    CoarseningStrategy, ComponentBlockPattern, ComponentBlockPreconditioner, CycleType,
    GaussSeidelSmoother, IncompleteLu, InterpolationQuality, InterpolationStrategy, Jacobi,
    JacobiSmoother, MultigridLevel, RestrictionQuality, SORSmoother, SaddlePhysics,
    SimplePreconditioner, Smoother, SmootherType, SuccessiveOverRelaxation,
    SymmetricGaussSeidelSmoother, VelocityComponentCount, aggregation_coarsening,
    analyze_coarsening_quality, create_classical_interpolation, create_direct_interpolation,
    create_full_weighting_restriction, create_half_weighting_restriction,
    create_injection_restriction, create_restriction_from_interpolation,
    create_standard_interpolation, falgout_coarsening, hmis_coarsening, hybrid_coarsening,
    pmis_coarsening, restrict_matrix, restrict_vector, ruge_stueben_coarsening,
    validate_interpolation_operator, validate_restriction_operator,
};
pub use solver_chain::{LinearSolverChain, LinearSolverState};
