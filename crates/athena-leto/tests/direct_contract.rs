//! End-to-end direct refusal, including the former iterative fall-through.
use athena_core::{AbsoluteTolerance, ConvergencePolicy, RelativeTolerance};
use athena_leto::{LetoBackendError, LinearSolverChain, LinearSolverState};
use leto::{Array1, LetoError};
use leto_ops::application::sparse::CooMatrix;

fn chain() -> LinearSolverChain<f64> {
    LinearSolverChain::new(
        ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.0),
            RelativeTolerance::from_ratio(1e-11),
            50,
        )
        .expect("policy"),
    )
}

#[test]
fn free_conduction_is_singular_even_for_a_compatible_load() {
    // D^T D for the incidence matrix of an ungrounded path, null vector 1.
    for n in [2, 32, 33, 1024, 1025] {
        let mut a = CooMatrix::new(n, n);
        for i in 1..n {
            a.push(i - 1, i - 1, 1.0);
            a.push(i, i, 1.0);
            a.push(i - 1, i, -1.0);
            a.push(i, i - 1, -1.0);
        }
        let a = a.to_csr();
        let guess = Array1::from_shape_vec([n], vec![1.; n]).expect("shape");
        let mut state = LinearSolverState::default();
        for load in [0., 1.] {
            let rhs = Array1::from_shape_vec([n], vec![load; n]).expect("shape");
            for result in [
                chain().solve(&a, &rhs, n),
                chain().solve_with_guess_state(&a, &rhs, n, Some(&guess), &mut state),
                chain().solve_direct(&a, &rhs),
            ] {
                assert!(
                    matches!(result,Err(LetoBackendError::Leto(LetoError::SingularMatrix { column })) if column == n-1),
                    "{result:?}"
                );
            }
        }
    }
}

#[test]
fn pivoted_recovery_has_a_small_independent_residual() {
    // The first column requires a row exchange. The remaining rows are diagonal.
    let n = 64;
    let mut a = CooMatrix::new(n, n);
    a.push(0, 1, 3.);
    a.push(1, 0, 5.);
    a.push(1, 1, 2.);
    for i in 2..n {
        a.push(i, i, 7.);
    }
    let mut rhs = Array1::from_shape_vec([n], vec![1.; n]).expect("shape");
    rhs[1] = -1.;
    let a = a.to_csr();
    let x = chain().solve(&a, &rhs, n).expect("invertible");
    let mut residual = (3. * x[1] - 1.)
        .abs()
        .max((5. * x[0] + 2. * x[1] + 1.).abs());
    for i in 2..n {
        residual = residual.max((7. * x[i] - 1.).abs());
    }
    assert!(residual <= 8. * f64::EPSILON);
}

#[test]
fn invalid_shape_size_and_overflow_are_not_singularity() {
    let mut a = CooMatrix::new(1, 1);
    a.push(0, 0, 0.25);
    let a = a.to_csr();
    let b = Array1::from_shape_vec([1], vec![f64::MAX]).expect("shape");
    assert!(matches!(
        chain().solve(&a, &b, 1),
        Err(LetoBackendError::Leto(LetoError::NumericalBreakdown(_)))
    ));
    assert!(matches!(
        chain().with_direct_threshold(1).solve_direct(&a, &b),
        Err(LetoBackendError::Leto(LetoError::StorageError { .. }))
    ));
    assert!(matches!(
        chain().solve(&a, &Array1::zeros([2]), 1),
        Err(LetoBackendError::Leto(LetoError::StorageError { .. }))
    ));
}

#[test]
fn single_precision_refuses_a_cancelled_pivot() {
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0_f32),
        RelativeTolerance::from_ratio(1e-5_f32),
        32,
    )
    .expect("policy");
    let mut matrix = CooMatrix::new(2, 2);
    matrix.push(0, 0, 1.0_f32);
    matrix.push(0, 1, 1.0);
    matrix.push(1, 0, 1.0);
    matrix.push(1, 1, 1.0 - f32::EPSILON / 2.);
    let result = LinearSolverChain::new(policy).solve_direct(&matrix.to_csr(), &Array1::zeros([2]));
    assert!(matches!(
        result,
        Err(LetoBackendError::Leto(LetoError::SingularMatrix {
            column: 1
        }))
    ));
}
