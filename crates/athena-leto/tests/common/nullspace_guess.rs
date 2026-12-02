//! A system whose second unknown no operator application ever reads.
//!
//! The operator is `[[1, 0], [0, 0]]`. Its empty second column hides
//! `x[1]` from `A·x`, so a residual formed through the operator is finite
//! for every value of that entry, including `NaN` and the infinities.

use eunomia::RealField;
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};

/// The operator `[[1, 0], [0, 0]]` as a CSR matrix.
pub fn matrix<T>() -> CsrMatrix<T>
where
    T: RealScalar + RealField,
{
    CsrMatrix::from_parts(vec![T::from_f64(1.0)], vec![0], vec![0, 1, 1], 2, 2)
        .expect("valid sparse diagonal")
}

/// The right-hand side `(first, 0)`.
pub fn right_hand_side<T>(first: T) -> Array1<T>
where
    T: RealScalar + RealField,
{
    Array1::from_shape_vec([2], vec![first, T::from_f64(0.0)]).expect("two entries")
}

/// The initial guess `(0, hidden)`.
pub fn guess<T>(hidden: T) -> Array1<T>
where
    T: RealScalar + RealField,
{
    Array1::from_shape_vec([2], vec![T::from_f64(0.0), hidden]).expect("two entries")
}

/// Hidden entries with whether each is finite: `large`, `NaN` and both
/// infinities.
pub fn hidden_entries<T>(large: T) -> [(T, bool); 4]
where
    T: RealScalar + RealField,
{
    [
        (large, true),
        (T::from_f64(f64::NAN), false),
        (T::from_f64(f64::INFINITY), false),
        (T::from_f64(f64::NEG_INFINITY), false),
    ]
}
