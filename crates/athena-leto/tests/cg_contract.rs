//! Value-semantic CPU solver conformance.

use athena_core::{
    AbsoluteTolerance, Cg, CgWorkspace, ConvergencePolicy, Identity, IterationObserver,
    IterationState, KrylovBackend, RelativeTolerance, SolveError, Termination,
};
use athena_leto::{BorrowedDenseOperator, CsrOperator, Jacobi, LetoBackend};
use eunomia::{FloatElement, NumericElement, RealField};
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};

#[path = "cg_contract/residual_stall.rs"]
mod residual_stall;
#[path = "cg_contract/terminal_residual.rs"]
mod terminal_residual;

fn spd_matrix<T>() -> CsrMatrix<T>
where
    T: RealScalar + FloatElement,
{
    CsrMatrix::from_parts(
        vec![
            T::from_f64(4.0),
            T::from_f64(1.0),
            T::from_f64(1.0),
            T::from_f64(3.0),
        ],
        vec![0, 1, 0, 1],
        vec![0, 2, 4],
        2,
        2,
    )
    .expect("invariant: manufactured CSR parts are valid")
}

fn assert_manufactured_solution<T>(solution: &Array1<T>, bound: T)
where
    T: RealField + core::fmt::Debug,
{
    let values = solution
        .as_slice()
        .expect("invariant: Array1 is contiguous");
    assert_eq!(values.len(), 2, "manufactured system dimension");
    assert!((values[0] - T::from_f64(1.0)).abs() <= bound);
    assert!((values[1] - T::from_f64(2.0)).abs() <= bound);

    // Direct substitution verifies A*x=b independently of PCG. The matrix
    // infinity norm is five, so six times the forward bound covers propagated
    // solution error plus the final row-operation rounding.
    let residual_bound = T::from_f64(6.0) * bound;
    let first = T::from_f64(4.0) * values[0] + values[1] - T::from_f64(6.0);
    let second = values[0] + T::from_f64(3.0) * values[1] - T::from_f64(7.0);
    assert!(first.abs() <= residual_bound);
    assert!(second.abs() <= residual_bound);
}

fn verifies_spd_solution<T>()
where
    T: RealScalar + RealField + core::fmt::Debug,
{
    let backend = LetoBackend::<T>::default();
    let matrix = spd_matrix();
    let operator = CsrOperator::new(matrix.clone()).expect("invariant: matrix is square");
    let right_hand_side = Array1::from_shape_vec([2], vec![T::from_f64(6.0), T::from_f64(7.0)])
        .expect("invariant: vector shape is exact");
    let mut solution = Array1::zeros([2]);
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(T::from_f64(64.0) * <T as RealField>::EPSILON),
        RelativeTolerance::from_ratio(T::from_f64(64.0) * <T as RealField>::EPSILON),
        4,
    )
    .expect("invariant: tolerance is finite and positive");

    let report = Cg::<LetoBackend<T>>::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: manufactured solve has valid dimensions");

    assert_eq!(report.termination, Termination::Converged);
    // Two length-two recurrence steps perform fewer than 32 rounded scalar
    // operations. Multiplying by κ∞(A)=25/11 and a factor-four safety margin
    // remains below 256 first-order rounding units.
    let bound = T::from_f64(256.0) * <T as RealField>::EPSILON;
    assert_manufactured_solution(&solution, bound);

    let jacobi = Jacobi::from_csr(&matrix).expect("invariant: diagonal is nonzero");
    solution.fill(<T as NumericElement>::ZERO);
    let report = Cg::<LetoBackend<T>>::solve_into(
        &backend,
        &operator,
        &jacobi,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: Jacobi solve has valid dimensions");
    assert_eq!(report.termination, Termination::Converged);
    assert_manufactured_solution(&solution, bound);
}

#[test]
fn cg_solves_spd_system_for_every_cpu_scalar() {
    verifies_spd_solution::<f32>();
    verifies_spd_solution::<f64>();
}

#[test]
fn borrowed_dense_operator_remains_zero_copy() {
    let backend = LetoBackend::<f64>::default();
    let coefficients = [4.0, 1.0, 1.0, 3.0];
    let operator =
        BorrowedDenseOperator::new(2, &coefficients).expect("invariant: dense shape is exact");
    assert!(operator.is_borrowed());

    let right_hand_side =
        Array1::from_shape_vec([2], vec![6.0, 7.0]).expect("invariant: exact shape");
    let mut solution = Array1::zeros([2]);
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(64.0 * f64::EPSILON),
        RelativeTolerance::from_ratio(64.0 * f64::EPSILON),
        4,
    )
    .expect("invariant: valid policy");

    let report = Cg::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: manufactured solve succeeds");

    assert_eq!(report.termination, Termination::Converged);
    assert!(operator.is_borrowed());
}

#[test]
fn cg_reports_non_positive_curvature() {
    let backend = LetoBackend::<f64>::default();
    let matrix = CsrMatrix::from_parts(vec![-1.0], vec![0], vec![0, 1], 1, 1)
        .expect("invariant: one-entry CSR is valid");
    let operator = CsrOperator::new(matrix).expect("invariant: matrix is square");
    let right_hand_side = Array1::from_shape_vec([1], vec![1.0]).expect("invariant: exact shape");
    let mut solution = Array1::zeros([1]);
    let mut workspace = CgWorkspace::new(&backend, 1).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(f64::EPSILON),
        RelativeTolerance::from_ratio(f64::EPSILON),
        2,
    )
    .expect("invariant: valid policy");

    let report = Cg::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: numerical termination is value-semantic");

    assert_eq!(report.termination, Termination::NonPositiveCurvature);
    assert_eq!(report.iterations, 0);
}

#[test]
fn zero_right_hand_side_converges_without_iteration() {
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(spd_matrix()).expect("invariant: matrix is square");
    let right_hand_side = Array1::zeros([2]);
    let mut solution = Array1::zeros([2]);
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(0.0),
        2,
    )
    .expect("invariant: valid policy");

    let report = Cg::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: zero system is valid");

    assert_eq!(report.termination, Termination::InitialResidual);
    assert_eq!(report.iterations, 0);
    assert!(
        solution
            .as_slice()
            .expect("invariant: Array1 is contiguous")
            .iter()
            .all(|value| value.to_bits() == 0.0_f64.to_bits())
    );
}

/// `||b - A x||` for `A = [[4, 1], [1, 3]]`, by direct substitution.
///
/// For two entries the backend norm is one rounding of `fl(a0*a0) + fl(a1*a1)`
/// in every dot dispatch arm, so it equals this value bitwise.
fn original_residual_norm<T: RealField>(x: &[T], rhs: [T; 2]) -> T {
    let first = rhs[0] - (T::from_f64(4.0) * x[0] + x[1]);
    let second = rhs[1] - (x[0] + T::from_f64(3.0) * x[1]);
    (first * first + second * second).sqrt()
}

fn budget_exit_reports_the_original_residual<T>()
where
    T: RealScalar + RealField + core::fmt::Debug,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(spd_matrix()).expect("invariant: matrix is square");
    let rhs = [T::from_f64(6.0), T::from_f64(7.0)];
    let right_hand_side =
        Array1::from_shape_vec([2], rhs.to_vec()).expect("invariant: exact shape");
    let mut solution = Array1::zeros([2]);
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let zero = <T as NumericElement>::ZERO;
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(zero),
        RelativeTolerance::from_ratio(zero),
        1,
    )
    .expect("invariant: valid policy");

    let report = Cg::<LetoBackend<T>>::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("iteration exhaustion is not a backend failure");

    assert_eq!(report.termination, Termination::MaxIterations);
    assert_eq!(report.iterations, 1);
    // The initial residual, the CG step and the budget-exit verification
    // each apply A once; the recurrence norm alone would give two.
    assert_eq!(report.operator_applications, 3);
    let x = solution
        .as_slice()
        .expect("invariant: Array1 is contiguous");
    assert_eq!(report.final_residual_norm, original_residual_norm(x, rhs));
}

#[test]
fn iteration_budget_is_a_value_semantic_termination() {
    budget_exit_reports_the_original_residual::<f32>();
    budget_exit_reports_the_original_residual::<f64>();
}

#[test]
fn cg_rejects_vector_dimension_mismatch_before_dispatch() {
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(spd_matrix()).expect("invariant: matrix is square");
    let right_hand_side = Array1::from_shape_vec([1], vec![1.0]).expect("invariant: exact shape");
    let mut solution = Array1::zeros([2]);
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(f64::EPSILON),
        RelativeTolerance::from_ratio(f64::EPSILON),
        2,
    )
    .expect("invariant: valid policy");

    let error = Cg::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect_err("a length-one right-hand side must be rejected");

    assert!(matches!(
        error,
        SolveError::DimensionMismatch {
            context: "right-hand side",
            expected: 2,
            actual: 1,
        }
    ));
}

#[derive(Default)]
struct ResidualTrace {
    values: Vec<f64>,
}

impl IterationObserver<f64> for ResidualTrace {
    fn observe(&mut self, state: IterationState<f64>) {
        self.values.push(state.residual_norm);
    }
}

#[test]
fn observer_receives_decreasing_checked_residuals() {
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(spd_matrix()).expect("invariant: matrix is square");
    let right_hand_side =
        Array1::from_shape_vec([2], vec![6.0, 7.0]).expect("invariant: exact shape");
    let mut solution = Array1::zeros([2]);
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(64.0 * f64::EPSILON),
        RelativeTolerance::from_ratio(64.0 * f64::EPSILON),
        4,
    )
    .expect("invariant: valid policy");
    let mut trace = ResidualTrace::default();

    let report = Cg::<LetoBackend<f64>>::solve_with_observer(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
        &mut trace,
    )
    .expect("invariant: manufactured solve succeeds");

    assert_eq!(report.termination, Termination::Converged);
    assert!(!trace.values.is_empty());
    assert!(trace.values.windows(2).all(|pair| pair[1] <= pair[0]));
}

#[test]
fn backend_and_algorithm_markers_are_zero_sized() {
    assert_eq!(core::mem::size_of::<LetoBackend<f64>>(), 0);
    assert_eq!(core::mem::size_of::<Cg<LetoBackend<f64>>>(), 0);
    assert_eq!(core::mem::size_of::<Identity>(), 0);

    let backend = LetoBackend::<f64>::default();
    let left = Array1::zeros([2]);
    let right = Array1::zeros([2]);
    let dot = backend
        .prepare_dot(left.view(), right.view())
        .expect("equal-length host views must prepare");
    let norm = backend
        .prepare_norm_l2(left.view())
        .expect("host norm preparation cannot fail");
    assert_eq!(core::mem::size_of_val(&dot), 0);
    assert_eq!(core::mem::size_of_val(&norm), 0);
}

fn rejects_nonfinite_convergence_scale<T: RealScalar + RealField + core::fmt::Debug>(
    rhs: T,
    guess: T,
    relative: T,
) {
    let backend = LetoBackend::<T>::default();
    let one = T::from_f64(1.0);
    let zero = T::from_f64(0.0);
    let identity = [one, zero, zero, one];
    let operator = BorrowedDenseOperator::new(2, &identity).expect("invariant: square identity");
    let right_hand_side =
        Array1::from_shape_vec([2], vec![rhs; 2]).expect("invariant: vector shape");
    let mut solution =
        Array1::from_shape_vec([2], vec![guess; 2]).expect("invariant: vector shape");
    let mut workspace = CgWorkspace::new(&backend, 2).expect("invariant: host workspace");
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(one),
        RelativeTolerance::from_ratio(relative),
        10,
    )
    .expect("invariant: finite tolerance");
    let report = Cg::solve_into(
        &backend,
        &operator,
        &Identity,
        &right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: matching dimensions");
    assert!(report.initial_residual_norm.is_finite());
    assert_eq!(report.termination, Termination::NonFinite);
    assert!(!report.converged());
    assert_eq!(report.iterations, 0);
    assert_eq!(report.preconditioner_applications, 0);
    assert_eq!(
        solution.as_slice().expect("invariant: contiguous shape"),
        &[guess; 2]
    );
}

#[test]
fn cg_rejects_overflowing_rhs_norm_with_finite_f64_residual() {
    rejects_nonfinite_convergence_scale(1.5e308_f64, 0.5e308, 1.0e-12);
}

#[test]
fn cg_rejects_overflowing_rhs_norm_with_finite_f32_residual() {
    rejects_nonfinite_convergence_scale(3.0e38_f32, 1.0e38, 1.0e-6);
}

#[test]
fn cg_rejects_overflowing_rhs_norm_with_absolute_tolerance_only() {
    rejects_nonfinite_convergence_scale(1.5e308_f64, 1.5e308, 0.0);
}

#[test]
fn cg_rejects_overflowing_threshold_with_finite_rhs_norm() {
    rejects_nonfinite_convergence_scale(1.0e308_f64, 0.5e308, 2.0);
}
