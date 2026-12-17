//! Convergence policy.

mod policy;
mod residual_noise;
mod tolerance;

pub use policy::{ConvergencePolicy, InvalidConvergencePolicy};
pub use residual_noise::residual_noise_floor;
pub use tolerance::{AbsoluteTolerance, RelativeTolerance};
