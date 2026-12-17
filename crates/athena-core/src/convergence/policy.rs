use core::fmt;
use eunomia::{NumericElement, RealField};

use super::{AbsoluteTolerance, RelativeTolerance};

/// Invalid convergence-policy reason.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidConvergencePolicy {
    /// An absolute or relative tolerance was negative or non-finite.
    InvalidTolerance,
    /// No iterations were permitted.
    ZeroIterations,
    /// Residual checks were disabled by a zero interval.
    ZeroCheckInterval,
}

impl fmt::Display for InvalidConvergencePolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTolerance => formatter
                .write_str("absolute and relative tolerances must be finite and non-negative"),
            Self::ZeroIterations => formatter.write_str("maximum iterations must be positive"),
            Self::ZeroCheckInterval => {
                formatter.write_str("residual check interval must be positive")
            }
        }
    }
}

impl core::error::Error for InvalidConvergencePolicy {}

/// Absolute-plus-relative convergence policy.
///
/// A residual `r` is converged when
/// `‖r‖₂ <= max(absolute_tolerance, relative_tolerance * ‖b‖₂)`.
///
/// The absolute tolerance is a residual magnitude and the relative tolerance
/// is a dimensionless ratio. Passing one where the other is required does
/// not compile:
///
/// ```compile_fail
/// use athena_core::{AbsoluteTolerance, ConvergencePolicy, RelativeTolerance};
/// let absolute = AbsoluteTolerance::from_residual_units(1.0e-8_f64);
/// let relative = RelativeTolerance::from_ratio(1.0e-6_f64);
/// let _policy = ConvergencePolicy::new(relative, absolute, 4);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvergencePolicy<T> {
    absolute_tolerance: AbsoluteTolerance<T>,
    relative_tolerance: RelativeTolerance<T>,
    max_iterations: usize,
    check_interval: usize,
}

impl<T: RealField> ConvergencePolicy<T> {
    /// Construct a validated policy that checks every iteration.
    ///
    /// # Errors
    ///
    /// Returns the exact invalid-policy reason.
    pub fn new(
        absolute_tolerance: AbsoluteTolerance<T>,
        relative_tolerance: RelativeTolerance<T>,
        max_iterations: usize,
    ) -> Result<Self, InvalidConvergencePolicy> {
        Self::with_check_interval(absolute_tolerance, relative_tolerance, max_iterations, 1)
    }

    /// Construct a policy with a residual check interval.
    ///
    /// # Errors
    ///
    /// Returns the exact invalid-policy reason.
    pub fn with_check_interval(
        absolute_tolerance: AbsoluteTolerance<T>,
        relative_tolerance: RelativeTolerance<T>,
        max_iterations: usize,
        check_interval: usize,
    ) -> Result<Self, InvalidConvergencePolicy> {
        let absolute = absolute_tolerance.value();
        let relative = relative_tolerance.ratio();
        let zero = <T as NumericElement>::ZERO;
        if !absolute.is_finite() || !relative.is_finite() || absolute < zero || relative < zero {
            return Err(InvalidConvergencePolicy::InvalidTolerance);
        }
        if max_iterations == 0 {
            return Err(InvalidConvergencePolicy::ZeroIterations);
        }
        if check_interval == 0 {
            return Err(InvalidConvergencePolicy::ZeroCheckInterval);
        }
        Ok(Self {
            absolute_tolerance,
            relative_tolerance,
            max_iterations,
            check_interval,
        })
    }

    /// Absolute residual tolerance.
    #[must_use]
    pub const fn absolute_tolerance(&self) -> AbsoluteTolerance<T> {
        self.absolute_tolerance
    }

    /// Relative residual tolerance.
    #[must_use]
    pub const fn relative_tolerance(&self) -> RelativeTolerance<T> {
        self.relative_tolerance
    }

    /// Maximum Krylov iterations.
    #[must_use]
    pub const fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    /// Iteration interval between explicit convergence checks.
    ///
    /// Solvers also check terminal conditions when their recurrence cannot continue.
    #[must_use]
    pub const fn check_interval(&self) -> usize {
        self.check_interval
    }

    /// Compute the effective residual threshold for `right_hand_side_norm`.
    #[must_use]
    pub fn threshold(&self, right_hand_side_norm: T) -> T {
        let absolute = self.absolute_tolerance.value();
        let relative = self.relative_tolerance.ratio() * right_hand_side_norm;
        if relative > absolute {
            relative
        } else {
            absolute
        }
    }

    /// Use an already validated absolute threshold for a transformed
    /// system, preserving the caller's iteration budget and check cadence.
    /// The caller verifies this threshold is finite and nonnegative.
    pub(crate) const fn with_absolute_threshold(self, threshold: T) -> Self {
        Self {
            absolute_tolerance: AbsoluteTolerance::from_residual_units(threshold),
            relative_tolerance: RelativeTolerance::from_ratio(<T as NumericElement>::ZERO),
            ..self
        }
    }

    /// Return whether iteration `iteration` is a configured check point.
    #[must_use]
    pub const fn should_check(&self, iteration: usize) -> bool {
        iteration.is_multiple_of(self.check_interval) || iteration == self.max_iterations
    }
}

#[cfg(test)]
mod tests {
    use super::{ConvergencePolicy, InvalidConvergencePolicy};
    use crate::{AbsoluteTolerance, RelativeTolerance};

    fn absolute(value: f64) -> AbsoluteTolerance<f64> {
        AbsoluteTolerance::from_residual_units(value)
    }

    fn relative(value: f64) -> RelativeTolerance<f64> {
        RelativeTolerance::from_ratio(value)
    }

    #[test]
    fn validates_every_policy_boundary() {
        assert_eq!(
            ConvergencePolicy::new(absolute(f64::NAN), relative(0.0), 1),
            Err(InvalidConvergencePolicy::InvalidTolerance)
        );
        assert_eq!(
            ConvergencePolicy::new(absolute(-f64::EPSILON), relative(0.0), 1),
            Err(InvalidConvergencePolicy::InvalidTolerance)
        );
        assert_eq!(
            ConvergencePolicy::new(absolute(0.0), relative(0.0), 0),
            Err(InvalidConvergencePolicy::ZeroIterations)
        );
        assert_eq!(
            ConvergencePolicy::with_check_interval(absolute(0.0), relative(0.0), 1, 0),
            Err(InvalidConvergencePolicy::ZeroCheckInterval)
        );
    }

    #[test]
    fn combines_absolute_and_relative_thresholds() {
        let policy = ConvergencePolicy::new(absolute(0.25), relative(0.1), 8)
            .expect("invariant: valid policy");
        assert!((policy.threshold(1.0) - 0.25).abs() <= f64::EPSILON);
        assert!((policy.threshold(10.0) - 1.0).abs() <= f64::EPSILON);
        assert_eq!(
            policy.absolute_tolerance().value().to_bits(),
            0.25_f64.to_bits()
        );
        assert_eq!(
            policy.relative_tolerance().ratio().to_bits(),
            0.1_f64.to_bits()
        );
    }
}
