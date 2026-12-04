//! Damped LSQR on finite systems whose squares leave the representable range.

use eunomia::RealField;
use leto_ops::RealScalar;

use super::{
    damped_solution_and_residual_match_closed_form_at, dense_operator, solve_with_damping, vector,
};

/// A right-hand side whose square leaves the finite range of the scalar keeps
/// a finite system: `‖b‖₂ = 2^e·√5` and the solution `2^e·x*` are finite while
/// `φ̄²` and `ψ²` are not, so the residual `√(φ̄² + Σψ²)` must not be formed
/// from squares.
pub(super) fn check_right_hand_side_square_overflows<T: RealScalar + RealField>(exponent: i32) {
    let scale = T::from_f64(2.0_f64.powi(exponent));
    assert!(
        !(scale * scale).is_finite(),
        "precondition: 2^{exponent} squared leaves the finite range"
    );
    damped_solution_and_residual_match_closed_form_at::<T>(exponent);
}

pub(super) fn check_overflowing_damping<T: RealScalar + RealField>(
    lambda: f64,
    subnormal_spacing: f64,
) {
    let operator = dense_operator::<T>(&[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 2.0]]);
    let rhs = vector::<T>(&[1.0, 0.0, 2.0]);
    let (solution, report) = solve_with_damping(&operator, &rhs, 16, lambda);
    assert!(report.termination.converged(), "λ={lambda:e}: {report:?}");
    assert_eq!(report.iterations, 1);

    // Factor λ² out of the normal matrix [[3 + λ², 3], [3, 5 + λ²]].
    // t may round to zero in f64, where both exact entries round to zero too.
    let lambda = eunomia::NumericElement::to_f64(T::from_f64(lambda));
    let t = 1.0 / lambda / lambda;
    let determinant = 1.0 + t * (8.0 + 6.0 * t);
    let numerators = [3.0 + 3.0 * t, 4.0 + 3.0 * t];
    for (i, numerator) in numerators.into_iter().enumerate() {
        let oracle = (numerator / determinant) / lambda / lambda;
        let observed = eunomia::NumericElement::to_f64(solution[i]);
        // The initial two norms, scalings and three-term transpose
        // product cost <32 eps on these positive data. The two rotations
        // and RHS multiplications cost <16 more. Even 48 eps times 5/λ²
        // is <2.1 spacings for both nonzero oracles. The step phi/rho, the
        // final direction product and the oracle's final division each add
        // at most half a spacing. Four spacings suffice. At λ=1e200 require zero.
        assert!(
            (observed - oracle).abs() <= 4.0 * subnormal_spacing,
            "λ={lambda:e}, x[{i}]={observed:e}, expected {oracle:e}"
        );
    }

    let (_, infinite) = solve_with_damping(&operator, &rhs, 16, f64::INFINITY);
    assert_eq!(infinite.termination, athena_core::Termination::Breakdown);
    assert_eq!(infinite.iterations, 1);
}
