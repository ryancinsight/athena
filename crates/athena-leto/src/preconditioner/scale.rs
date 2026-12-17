//! Scale-relative guards shared by the saddle and multigrid families.
//!
//! Each absolute literal that used to be compared with a matrix entry is a
//! dimensionless ratio times [`MatrixScale`], the maximum absolute diagonal.
//! The ratio is the historical literal, so a matrix whose maximum absolute
//! diagonal is one keeps the old threshold exactly. The scale is one pass at
//! setup; apply loops compare against the resulting raw coefficient.

use aequitas::systems::si::quantities::Dimensionless;
use athena_core::{MatrixScale, RelativeTolerance};
use eunomia::{FloatElement, NumericElement, RealField};
use leto_ops::{CsrMatrix, RealScalar};

/// Saddle-family diagonal absence ratio.
///
/// At unit diagonal scale this is the historical absolute guard `1e-14`.
#[must_use]
pub(crate) fn saddle_diagonal_tolerance<T: FloatElement>() -> RelativeTolerance<T> {
    RelativeTolerance::from_ratio(<T as FloatElement>::from_f64(1.0e-14))
}

/// Multigrid-family diagonal absence ratio.
///
/// At unit diagonal scale this is the historical absolute guard `1e-15`.
#[must_use]
pub(crate) fn multigrid_diagonal_tolerance<T: FloatElement>() -> RelativeTolerance<T> {
    RelativeTolerance::from_ratio(<T as FloatElement>::from_f64(1.0e-15))
}

/// Fraction of the diagonal scale substituted for a missing strength entry.
///
/// At unit diagonal scale this is the historical fill-in `1e-6`.
#[must_use]
pub(crate) fn missing_strength_fill<T: FloatElement>() -> Dimensionless<T> {
    Dimensionless::from_base(<T as FloatElement>::from_f64(1.0e-6))
}

/// Maximum absolute diagonal of a CSR matrix.
#[must_use]
pub(crate) fn csr_matrix_scale<T>(matrix: &CsrMatrix<T>) -> MatrixScale<T>
where
    T: RealField + Copy + RealScalar,
{
    let mut scale = MatrixScale::zero();
    let offsets = matrix.row_ptr();
    let columns = matrix.col_indices();
    let values = matrix.values();
    for row in 0..matrix.nrows() {
        let mut diagonal = <T as NumericElement>::ZERO;
        for index in offsets[row]..offsets[row + 1] {
            if columns[index] == row {
                diagonal = values[index];
                break;
            }
        }
        scale.include(diagonal);
    }
    scale
}

/// `tolerance · max_i |a_ii|` for `matrix`.
#[must_use]
pub(crate) fn diagonal_threshold<T>(matrix: &CsrMatrix<T>, tolerance: RelativeTolerance<T>) -> T
where
    T: RealField + Copy + RealScalar,
{
    csr_matrix_scale(matrix).threshold(tolerance)
}

/// Machine-epsilon pivot guard relative to the diagonal scale.
///
/// A zero scale keeps one unit roundoff, which is the historical absolute
/// `T::EPSILON` comparison on a matrix with no diagonal.
#[must_use]
pub(crate) fn relative_unit_roundoff<T>(scale: MatrixScale<T>) -> T
where
    T: RealField,
{
    let scaled = scale.max_abs() * <T as RealField>::EPSILON;
    if scaled > <T as NumericElement>::ZERO {
        scaled
    } else {
        <T as RealField>::EPSILON
    }
}

/// Multiply a dimensionless ratio by the diagonal scale.
///
/// A zero scale uses one, so the historical absolute literal is recovered
/// when the matrix carries no diagonal.
#[must_use]
pub(crate) fn ratio_times_scale<T>(ratio: Dimensionless<T>, scale: MatrixScale<T>) -> T
where
    T: RealField + Copy,
{
    let coefficient = *ratio.as_base();
    let magnitude = scale.max_abs();
    if magnitude > <T as NumericElement>::ZERO {
        coefficient * magnitude
    } else {
        coefficient
    }
}
