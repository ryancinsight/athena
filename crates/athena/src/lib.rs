//! Athena iterative linear solvers.
//!
//! `athena-core` owns backend-neutral solver law. Enable `cpu` for the Leto
//! host implementation and `accelerator` for the Hephaestus implementation,
//! which serves every Hephaestus device rather than one device API.
//!
//! # Examples
//!
//! ```
//! use athena::{AbsoluteTolerance, ConvergencePolicy, RelativeTolerance};
//!
//! let policy = ConvergencePolicy::new(
//!     AbsoluteTolerance::from_residual_units(1.0e-12_f64),
//!     RelativeTolerance::from_ratio(1.0e-10),
//!     100,
//! )?;
//! assert_eq!(policy.max_iterations(), 100);
//! # Ok::<(), athena::InvalidConvergencePolicy>(())
//! ```

#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub use athena_core::*;

/// Leto CPU implementation.
#[cfg(feature = "cpu")]
pub use athena_leto as cpu;

/// Hephaestus accelerator implementation.
#[cfg(feature = "accelerator")]
pub use athena_hephaestus as accelerator;
