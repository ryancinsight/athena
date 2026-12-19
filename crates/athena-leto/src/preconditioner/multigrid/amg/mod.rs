//! Algebraic Multigrid (AMG) preconditioner.
//!
//! A fixed V-, W-, or F-cycle uses Galerkin coarse matrices and a prepared
//! Leto LU factorization of the final matrix. For a symmetric positive
//! definite (SPD) Galerkin hierarchy and stable smoothing, the default
//! balanced forward/backward Gauss-Seidel V-cycle has the symmetry required
//! by CG and MINRES. W-cycles repeat the same child correction; F-cycles
//! compose different child corrections and need not be symmetric.
//!
//! Convergence depends on the smoothing and approximation properties of
//! the selected hierarchy; it is not guaranteed independent of mesh size
//! for arbitrary configurations or operators (Bramble 1993).
//!
//! # References
//!
//! - Ruge, J. W. and Stueben, K. (1987). Algebraic multigrid. In the
//!   volume edited by `McCormick`, SIAM, pp. 73-130.
//! - Stüben, K. (2001). "A review of algebraic multigrid." *J. Comput. Appl.
//!   Math.* 128:281–309.
//! - Bramble, J. H. (1993). *Multigrid Methods.* Pitman Research Notes in
//!   Mathematics, Longman.

mod coarse;
mod cycle;
mod setup;
mod state;

pub use state::AlgebraicMultigrid;
