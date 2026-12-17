//! One-time scale of a matrix, used to turn a dimensionless guard into an
//! absolute threshold.
//!
//! The scale is `max_i |a_ii|`. It is computed once when a preconditioner is
//! built and then carried as a raw coefficient into the apply loop.

use eunomia::{NumericElement, RealField};

use crate::convergence::RelativeTolerance;

/// Maximum absolute diagonal entry of a matrix.
///
/// An empty diagonal, or a diagonal of exact zeros, records scale zero. A
/// positive relative tolerance then yields a zero threshold, so only exact
/// zeros compare as absent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MatrixScale<T> {
    max_abs: T,
}

impl<T: NumericElement> MatrixScale<T> {
    /// Scale of a matrix with no finite diagonal entry.
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            max_abs: <T as NumericElement>::ZERO,
        }
    }

    /// The recorded maximum absolute diagonal.
    #[must_use]
    pub const fn max_abs(self) -> T {
        self.max_abs
    }
}

impl<T: RealField> MatrixScale<T> {
    /// Scale from diagonal entries. Off-diagonal values are not read.
    #[must_use]
    pub fn from_entries<I>(entries: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut scale = Self::zero();
        for entry in entries {
            scale.include(entry);
        }
        scale
    }

    /// Fold one diagonal entry into the scale.
    pub fn include(&mut self, entry: T) {
        let magnitude = NumericElement::abs(entry);
        if magnitude > self.max_abs {
            self.max_abs = magnitude;
        }
    }

    /// Absolute guard `tolerance · scale`.
    ///
    /// The product is zero when the scale is zero, independent of the ratio.
    #[must_use]
    pub fn threshold(self, tolerance: RelativeTolerance<T>) -> T {
        self.max_abs * tolerance.ratio()
    }
}

#[cfg(test)]
mod tests {
    use super::MatrixScale;
    use crate::RelativeTolerance;

    #[test]
    fn threshold_tracks_the_diagonal_scale() {
        let scale = MatrixScale::from_entries([1.0_f64, -4.0, 0.5]);
        let tolerance = RelativeTolerance::from_ratio(1.0e-14);
        let threshold = scale.threshold(tolerance);
        assert_eq!(scale.max_abs().to_bits(), 4.0_f64.to_bits());
        assert_eq!(threshold.to_bits(), (scale.max_abs() * 1.0e-14).to_bits());

        let scaled = MatrixScale::from_entries([1.0e-16_f64, -4.0e-16, 0.5e-16]);
        let scaled_threshold = scaled.threshold(tolerance);
        let ratio = scaled.max_abs() / scale.max_abs();
        assert!((ratio - 1.0e-16).abs() <= 4.0 * f64::EPSILON * 1.0e-16);
        assert_eq!(
            scaled_threshold.to_bits(),
            (scaled.max_abs() * tolerance.ratio()).to_bits()
        );
    }

    #[test]
    fn an_empty_diagonal_has_zero_scale() {
        let scale = MatrixScale::from_entries([] as [f64; 0]);
        assert_eq!(
            scale
                .threshold(RelativeTolerance::from_ratio(1.0e-14))
                .to_bits(),
            0.0_f64.to_bits()
        );
    }
}
