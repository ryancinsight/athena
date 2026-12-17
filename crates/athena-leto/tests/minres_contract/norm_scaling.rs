//! MINRES on finite systems whose norm squares leave the representable range.
//!
//! The base system is the ADR 0062 oracle `diag(1, -1) x = (1, 2)` from
//! `x0 = 0`. Rescaling the operator by `2^k`, `k < 0`, underflows its Lanczos
//! image squares while `x* = 2^-k (1, -2)` stays finite; rescaling the
//! right-hand side by `2^k`, `k > 0`, overflows the seed squares while
//! `x* = 2^k (1, -2)` stays finite.
//!
//! A scaled norm makes every Lanczos quantity a power-of-two multiple of its
//! unit-system value up to the rounding of the norm, which differs between the
//! `dot` kernel and the scaled pass by one unit in the last place. The
//! rescaled solution, multiplied back by the exact power of two, therefore
//! meets the closed form within the unit system's bound
//! (`indefinite_oracle_bound`), which counts that rounding among its
//! operations, and ends as the unit solve does.

use athena_core::{
    AbsoluteTolerance, ConvergencePolicy, Minres, MinresWorkspace, RelativeTolerance, SolveReport,
    Termination,
};
use athena_leto::{CsrOperator, LetoBackend};
use eunomia::RealField;
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};

use super::{assert_closed_form, indefinite_oracle_bound};

/// Which factor of the system carries the power of two.
#[derive(Clone, Copy, Debug)]
enum Scaled {
    /// The operator is `2^k diag(1, -1)`; the solution carries `2^-k`.
    Operator,
    /// The right-hand side is `2^k (1, 2)`; the solution carries `2^k`.
    RightHandSide,
}

fn power_of_two<T: RealField>(exponent: i32) -> T {
    T::from_f64(2.0_f64.powi(exponent))
}

fn solve<T>(scaled: Scaled, exponent: i32) -> (Array1<T>, SolveReport<T>)
where
    T: RealScalar + RealField + core::fmt::Debug,
{
    let backend = LetoBackend::<T>::default();
    let (operator_scale, rhs_scale) = match scaled {
        Scaled::Operator => (power_of_two::<T>(exponent), power_of_two::<T>(0)),
        Scaled::RightHandSide => (power_of_two::<T>(0), power_of_two::<T>(exponent)),
    };
    let matrix = CsrMatrix::from_parts(
        vec![operator_scale, -operator_scale],
        vec![0, 1],
        vec![0, 1, 2],
        2,
        2,
    )
    .expect("invariant: manufactured CSR parts are valid");
    let operator = CsrOperator::new(matrix).expect("invariant: matrix is square");
    let right_hand_side = Array1::from_shape_vec([2], vec![rhs_scale, rhs_scale + rhs_scale])
        .expect("invariant: vector shape is exact");
    let mut solution = Array1::zeros([2]);
    let mut workspace =
        MinresWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(<T as RealField>::EPSILON),
        RelativeTolerance::from_ratio(<T as RealField>::EPSILON),
        3,
    )
    .expect("invariant: tolerance is finite and positive");
    let report = Minres::<LetoBackend<T>>::solve_into(
        &backend,
        &operator,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: manufactured solve has valid dimensions");
    (solution, report)
}

fn entries<T: RealField>(vector: &Array1<T>) -> &[T] {
    vector.as_slice().expect("invariant: Array1 is contiguous")
}

/// Solve the rescaled system and require the unit system's termination and
/// step count, and the closed form once the power of two is divided out.
fn assert_rescaled_solve_meets_the_closed_form<T>(scaled: Scaled, exponent: i32)
where
    T: RealScalar + RealField + core::fmt::Debug,
{
    let unit = power_of_two::<T>(exponent);
    assert!(
        match scaled {
            Scaled::Operator => unit * unit == <T as eunomia::NumericElement>::ZERO,
            Scaled::RightHandSide => !(unit * unit).is_finite(),
        },
        "precondition: the rescaled square leaves the finite range ({scaled:?}, 2^{exponent})"
    );

    let (reference, reference_report) = solve::<T>(scaled, 0);
    assert_eq!(reference_report.termination, Termination::Converged);
    assert_closed_form(&reference, indefinite_oracle_bound());

    let (rescaled, report) = solve::<T>(scaled, exponent);
    assert_eq!(report.termination, Termination::Converged, "{scaled:?}");
    assert_eq!(report.iterations, reference_report.iterations, "{scaled:?}");

    let solution_exponent = match scaled {
        Scaled::Operator => -exponent,
        Scaled::RightHandSide => exponent,
    };
    let unscale = power_of_two::<T>(-solution_exponent);
    let unscaled = Array1::from_shape_vec(
        [2],
        entries(&rescaled)
            .iter()
            .map(|entry| *entry * unscale)
            .collect(),
    )
    .expect("invariant: vector shape is exact");
    assert_closed_form(&unscaled, indefinite_oracle_bound());
}

pub(super) fn survives_norm_underflow_and_overflow<T>(
    underflow_exponent: i32,
    overflow_exponent: i32,
) where
    T: RealScalar + RealField + core::fmt::Debug,
{
    assert_rescaled_solve_meets_the_closed_form::<T>(Scaled::Operator, underflow_exponent);
    assert_rescaled_solve_meets_the_closed_form::<T>(Scaled::RightHandSide, overflow_exponent);
}
