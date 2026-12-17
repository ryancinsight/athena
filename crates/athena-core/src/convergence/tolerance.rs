//! Residual-magnitude and dimensionless-ratio tolerances.
//!
//! The two stopping numbers in a convergence policy are not interchangeable:
//! an absolute tolerance lives in residual units, and a relative tolerance is
//! a pure ratio. Distinct types make swapping them a compile error.

use aequitas::systems::si::quantities::Dimensionless;

/// Absolute residual tolerance, in the units of the residual norm.
///
/// The solver layer does not know the physical dimension of a residual, so
/// this newtype names the role without inventing a unit. Validation of
/// finiteness and sign belongs to [`super::ConvergencePolicy::new`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsoluteTolerance<T> {
    residual: T,
}

impl<T> AbsoluteTolerance<T> {
    /// Wrap a residual-magnitude tolerance.
    #[must_use]
    pub const fn from_residual_units(residual: T) -> Self {
        Self { residual }
    }
}

impl<T: Copy> AbsoluteTolerance<T> {
    /// The residual-magnitude value.
    #[must_use]
    pub const fn value(self) -> T {
        self.residual
    }
}

/// Dimensionless relative tolerance.
///
/// Stored as an Aequitas [`Dimensionless`] ratio. A matrix guard uses it as
/// `ratio · scale`; a convergence test uses it as `ratio · ‖b‖`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeTolerance<T> {
    ratio: Dimensionless<T>,
}

impl<T> RelativeTolerance<T> {
    /// Wrap a dimensionless ratio.
    ///
    /// The value is the SI coefficient of a dimensionless quantity, which is
    /// the number itself.
    #[must_use]
    pub const fn from_ratio(ratio: T) -> Self {
        Self {
            ratio: Dimensionless::from_base(ratio),
        }
    }

    /// Borrow the underlying dimensionless quantity.
    #[must_use]
    pub const fn as_dimensionless(&self) -> &Dimensionless<T> {
        &self.ratio
    }
}

impl<T: Copy> RelativeTolerance<T> {
    /// The dimensionless ratio as a bare coefficient.
    #[must_use]
    pub const fn ratio(self) -> T {
        *self.ratio.as_base()
    }
}
