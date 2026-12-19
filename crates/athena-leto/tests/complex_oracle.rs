//! Independent complex GMRES oracles from NumPy/SciPy LAPACK projected SVD
//! and an analytic one-step right-preconditioned minimization. Reference cases
//! use a nonnormal, non-Hermitian matrix and a nonzero initial guess.

use athena_core::{
    AbsoluteTolerance, Complex64, ComplexIdentity, ComplexPreconditioner, ComplexWorkspaceError,
    ConvergencePolicy, RelativeTolerance, Termination,
};
use athena_leto::{BorrowedComplexDenseOperator, ComplexGmresWorkspace, ComplexJacobi};

const fn c(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

const A: [Complex64; 16] = [
    c(3.0, 2.0),
    c(-1.0, 4.0),
    c(2.0, -3.0),
    c(0.5, 0.8),
    c(0.2, -1.5),
    c(4.0, -3.0),
    c(1.0, 2.0),
    c(-0.4, 1.0),
    c(0.0, 0.0),
    c(-2.0, 0.1),
    c(2.0, 3.0),
    c(3.0, -0.2),
    c(0.7, 1.5),
    c(0.0, -1.0),
    c(0.5, 2.0),
    c(-3.0, 4.0),
];
const B: [Complex64; 4] = [c(-6.1, 3.4), c(2.75, 3.1), c(15.875, -8.2), c(-5.3, 15.4)];
const INITIAL: [Complex64; 4] = [c(0.1, 0.2), c(-0.25, 0.01), c(0.7, -0.2), c(-0.4, 1.3)];
const EXACT: [Complex64; 4] = [c(1.0, 2.0), c(-1.0, 0.25), c(-0.5, -2.0), c(3.0, -0.5)];

fn policy(rtol: f64, budget: usize) -> ConvergencePolicy<f64> {
    ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(rtol),
        budget,
    )
    .expect("valid numerical policy")
}

// Independent residual path: scalar real/imaginary matrix products and
// hypot reduction, rather than the provider matvec and workspace norm.
fn residual(a: &[Complex64], b: &[Complex64], x: &[Complex64]) -> f64 {
    a.chunks_exact(b.len())
        .zip(b)
        .fold(0.0_f64, |acc, (row, rhs)| {
            let (real, imaginary) = row.iter().zip(x).fold((0.0, 0.0), |(re, im), (v, w)| {
                (
                    re + v.re * w.re - v.im * w.im,
                    im + v.re * w.im + v.im * w.re,
                )
            });
            acc.hypot(rhs.re - real).hypot(rhs.im - imaginary)
        })
}

fn assert_vector(x: &[Complex64], expected: &[Complex64]) {
    for (actual, target) in x.iter().zip(expected) {
        assert!(
            (*actual - *target).norm() < 1.0e-12,
            "actual {actual:?}, independent target {target:?}"
        );
    }
}

#[test]
fn pure_imaginary_scalar_requires_a_complex_direction() {
    let a = [c(0.0, 2.0)];
    let op = BorrowedComplexDenseOperator::new(1, &a).expect("square");
    let mut ws = ComplexGmresWorkspace::new(1, 1).expect("workspace");
    let b = [c(1.0, 2.0)];
    let mut x = [Complex64::ZERO];
    let report = ws
        .solve(&op, &ComplexIdentity, &b, &mut x, policy(1.0e-12, 1))
        .expect("solve");
    assert!(report.converged());
    assert_eq!(report.iterations, 1);
    assert_vector(&x, &[c(1.0, -0.5)]);
    assert!(residual(&a, &b, &x) < 1.0e-12);
}

#[test]
fn partial_restart_matches_independent_projected_svd() {
    let op = BorrowedComplexDenseOperator::new(4, &A).expect("square");
    let mut ws = ComplexGmresWorkspace::new(2, 4).expect("workspace");
    let mut x = INITIAL;
    let report = ws
        .solve(&op, &ComplexIdentity, &B, &mut x, policy(0.0, 3))
        .expect("solve");
    assert_eq!(report.termination, Termination::MaxIterations);
    assert_eq!(report.iterations, 3);
    assert_eq!(report.preconditioner_applications, 3);
    assert_eq!(report.operator_applications, 6);
    assert_vector(
        &x,
        &[
            c(1.080_041_613_736_825_6, -2.346_347_558_643_264_7),
            c(0.719_196_390_974_820_2, 2.479_704_769_623_853_4),
            c(-1.760_053_143_797_889_2, -1.164_861_066_281_616_1),
            c(5.383_784_224_914_594, 0.747_871_528_591_788_7),
        ],
    );
    let measured = residual(&A, &B, &x);
    assert!((measured - 7.687_458_326_473_965).abs() < 1.0e-12);
    assert!((report.final_residual_norm - measured).abs() < 1.0e-12);
}

#[test]
fn jacobi_one_step_matches_analytic_complex_line_minimization() {
    let op = BorrowedComplexDenseOperator::new(4, &A).expect("square");
    let jacobi = ComplexJacobi::from_dense(&op).expect("nonzero diagonal");
    let mut ws = ComplexGmresWorkspace::new(4, 4).expect("workspace");
    let mut x = INITIAL;
    let report = ws
        .solve(&op, &jacobi, &B, &mut x, policy(0.0, 1))
        .expect("solve");
    assert_eq!(report.termination, Termination::MaxIterations);
    assert_eq!(report.iterations, 1);
    // Independent closed-form minimizer where z=D⁻¹r and w=Az:
    // x1 = x0 + z (wᴴr)/(wᴴw). LAPACK SVD independently agrees.
    assert_vector(
        &x,
        &[
            c(-0.156_314_991_833_062_27, 1.338_109_843_657_383_5),
            c(-0.108_551_652_849_083_44, 0.402_606_726_655_172_83),
            c(0.260_056_496_987_583_7, -3.009_588_250_932_919_7),
            c(1.308_871_272_654_562_4, 0.315_210_293_305_781_3),
        ],
    );
    let measured = residual(&A, &B, &x);
    assert!((measured - 16.612_915_542_427_714).abs() < 1.0e-12);
    assert!((report.final_residual_norm - measured).abs() < 1.0e-12);
}

#[test]
fn scale_phase_and_repeated_workspace_preserve_physical_convergence() {
    let mut ws = ComplexGmresWorkspace::new(4, 4).expect("workspace");
    let bytes = ws.reserved_bytes();
    for factor in [
        c(1.0, 0.0),
        c(1.0e-150, 0.0),
        c(1.0e150, 0.0),
        c(0.9_f64.cos(), 0.9_f64.sin()),
    ] {
        let a = A.map(|entry| entry * factor);
        let b = B.map(|entry| entry * factor);
        let op = BorrowedComplexDenseOperator::new(4, &a).expect("square");
        let mut x = INITIAL;
        let report = ws
            .solve(&op, &ComplexIdentity, &b, &mut x, policy(1.0e-12, 4))
            .expect("solve");
        assert!(report.converged(), "{report:?}");
        assert_eq!(report.iterations, 4);
        assert_vector(&x, &EXACT);
        assert!(residual(&a, &b, &x) <= report.threshold);
        assert!(report.final_residual_norm <= report.threshold);
        assert_eq!(ws.reserved_bytes(), bytes);
    }

    // Cross-check the manufactured solution with Leto's independent direct
    // Gaussian elimination path at ordinary scaling.
    let matrix = leto::Array2::from_vec([4, 4], A.to_vec()).expect("matrix");
    let rhs = leto::Array1::from_vec([4], B.to_vec()).expect("right-hand side");
    let direct = leto_ops::complex_solve(&matrix, &rhs).expect("direct solve");
    assert_vector(direct.as_slice().expect("contiguous"), &EXACT);
}

#[test]
fn singular_systems_do_not_claim_false_convergence() {
    let a = [
        c(0.0, 1.0),
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::ZERO,
    ];
    let op = BorrowedComplexDenseOperator::new(2, &a).expect("square");
    let mut ws = ComplexGmresWorkspace::new(2, 2).expect("workspace");
    let mut consistent = [Complex64::ZERO; 2];
    let b = [c(2.0, 1.0), Complex64::ZERO];
    let report = ws
        .solve(
            &op,
            &ComplexIdentity,
            &b,
            &mut consistent,
            policy(1.0e-12, 2),
        )
        .expect("solve");
    assert!(report.converged());
    assert_vector(&consistent, &[c(1.0, -2.0), Complex64::ZERO]);

    let inconsistent_rhs = [c(2.0, 1.0), Complex64::ONE];
    let mut inconsistent = [Complex64::ZERO; 2];
    let report = ws
        .solve(
            &op,
            &ComplexIdentity,
            &inconsistent_rhs,
            &mut inconsistent,
            policy(1.0e-12, 2),
        )
        .expect("solve");
    assert!(!report.converged());
    assert_eq!(report.termination, Termination::Breakdown);
    let measured = residual(&a, &inconsistent_rhs, &inconsistent);
    assert!((report.final_residual_norm - measured).abs() < 1.0e-12);
    // Independent least-squares lower bound is exactly the magnitude of
    // the inconsistent second equation. Rank recovery must attain it,
    // while reporting Breakdown rather than false convergence.
    assert!((measured - 1.0).abs() < 1.0e-12);
    assert_vector(&inconsistent[..1], &[c(1.0, -2.0)]);
}

// A different complex multiplier on each application tests that GMRES
// updates x from the actual stored preconditioned directions, not the
// unpreconditioned basis or a fresh preconditioner application.
#[derive(Default)]
struct VaryingPreconditioner(core::cell::Cell<usize>);

impl ComplexPreconditioner for VaryingPreconditioner {
    fn apply(
        &self,
        input: &[Complex64],
        output: &mut [Complex64],
    ) -> Result<(), ComplexWorkspaceError> {
        if input.len() != output.len() {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        let call = self.0.get();
        self.0.set(call + 1);
        let factor = [c(2.0, 1.0), c(-0.5, 1.0), c(1.0, -1.0), c(0.75, 0.4)][call % 4];
        for (target, entry) in output.iter_mut().zip(input) {
            *target = *entry * factor;
        }
        Ok(())
    }
}

#[test]
fn flexible_complex_preconditioner_retains_each_actual_direction() {
    let op = BorrowedComplexDenseOperator::new(4, &A).expect("square");
    let pre = VaryingPreconditioner::default();
    let mut ws = ComplexGmresWorkspace::new(4, 4).expect("workspace");
    let mut x = INITIAL;
    let report = ws
        .solve(&op, &pre, &B, &mut x, policy(1.0e-12, 4))
        .expect("solve");
    assert!(report.converged(), "{report:?}");
    assert_eq!(report.iterations, 4);
    assert_eq!(report.preconditioner_applications, pre.0.get());
    assert_vector(&x, &EXACT);
    assert!(residual(&A, &B, &x) <= report.threshold);
}

#[test]
fn borrowed_jacobi_uses_current_coefficients_and_validates_without_copy() {
    use athena_leto::BorrowedComplexJacobi;
    let b = [c(1.0, 2.0)];
    let mut diagonal = [c(2.0, 3.0)];
    let mut out = [Complex64::ZERO];
    for pivot in [c(2.0, 3.0), c(1.0, -4.0)] {
        diagonal[0] = pivot;
        let jacobi = BorrowedComplexJacobi::new(&diagonal).expect("valid diagonal");
        jacobi.apply(&b, &mut out).expect("matching sizes");
        assert!((out[0] * pivot - b[0]).norm() < 1.0e-14);
    }
    assert!(BorrowedComplexJacobi::new(&[Complex64::ZERO]).is_err());
    assert!(BorrowedComplexJacobi::new(&[c(f64::NAN, 0.0)]).is_err());
}
