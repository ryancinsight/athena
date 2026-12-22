//! Independent optimality, adjoint, recovery and failure regressions.
use athena_core::{
    AbsoluteTolerance, Complex64 as C, ComplexLassoWorkspace as Workspace,
    ComplexRectangularOperator, ComplexWorkspaceError as Error, ConvergencePolicy, LassoError,
    LassoMethod::{self, Fista, Ista},
    LassoOptions, RelativeTolerance, Termination, complex_shrink,
};
use athena_leto::BorrowedComplexRectangularOperator as Dense;

const ZERO: C = C::new(0.0, 0.0);
const ONE: C = C::new(1.0, 0.0);
const I: C = C::new(0.0, 1.0);

fn options(method: LassoMethod, lambda: f64) -> LassoOptions {
    LassoOptions {
        method,
        lambda,
        initial_lipschitz: 1.0,
        policy: ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(1e-11),
            RelativeTolerance::from_ratio(1e-12),
            2000,
        )
        .expect("policy"),
    }
}

fn close(actual: C, expected: C, tol: f64) {
    assert!(
        (actual.re - expected.re).hypot(actual.im - expected.im) < tol,
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn shrinkage_is_radial_and_kkt_uses_unit_phase_even_for_subnormals() {
    for p in [ONE, I, -I, -ONE] {
        close(
            complex_shrink(p * C::new(3.0, 4.0), 2.0).expect("prox"),
            p * C::new(1.8, 2.4),
            1e-15,
        );
    }
    for x in [ZERO, ONE, C::new(3.0, 4.0)] {
        assert_eq!(complex_shrink(x, 5.0), Ok(ZERO));
    }
    for radius in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            complex_shrink(ONE, radius),
            Err(LassoError::InvalidParameter)
        );
    }
    let eta = f64::from_bits(1);
    let mut x = [C::new(eta, eta)];
    let mut history = Vec::new();
    let result = Workspace::new(1, 1)
        .expect("workspace")
        .solve(
            &Dense::new(1, 1, &[ONE]).expect("shape"),
            &[ONE + I],
            &mut x,
            options(Ista, 1.0),
            |s| history.push(s),
        )
        .expect("solve");
    assert_eq!(result.termination, Termination::Converged);
    assert!((history[0].kkt - (2.0_f64.sqrt() - 1.0)).abs() < 1e-14);
    close(x[0], (ONE + I).scale(1.0 - 0.5_f64.sqrt()), 1e-14);
}

#[test]
fn hermitian_identity_and_invalid_shapes() {
    let values = [ONE, I, -ONE, -I, ONE, I];
    let a = Dense::new(2, 3, &values).expect("shape");
    let x = [I, ONE + I, -ONE];
    let y = [ONE - I, I];
    let mut ax = [I; 2];
    let mut ahy = [I; 3];
    a.apply(&x, &mut ax).expect("forward");
    a.apply_adjoint(&y, &mut ahy).expect("adjoint");
    let dot = |u: &[C], v: &[C]| u.iter().zip(v).fold(ZERO, |s, (&l, &r)| s + l.conj() * r);
    close(dot(&ax, &y), dot(&x, &ahy), 1e-14);
    assert_eq!(a.apply_adjoint(&x, &mut ax), Err(Error::InvalidShape));
    assert_eq!(a.apply(&y, &mut ax), Err(Error::InvalidShape));
    assert!(Dense::new(usize::MAX, 2, &[]).is_err());
    assert!(Workspace::new(0, 2).is_err());
    assert!(Workspace::new(1, usize::MAX).is_err());
}

#[test]
fn manufactured_dual_certificate_with_correlated_columns() {
    // Construct b = A x* + r, r=(1,0,0). Aᴴr=(i, 0.3+0.4i, -1)
    // certifies the two active phases and a strictly inactive middle column.
    // Full column rank makes the optimum unique, with cost 0.5+2+3.
    let values = [-I, C::new(0.3, -0.4), -ONE, ONE, ONE, I, I, -ONE, ONE];
    let a = Dense::new(3, 3, &values).expect("shape");
    let rhs = [C::new(6.0, 0.0), -I, C::new(-5.0, 0.0)];
    let mut work = Workspace::new(3, 3).expect("workspace");
    for method in [Ista, Fista] {
        let mut x = [ONE, I, -I];
        let mut states = Vec::new();
        let opts = options(method, 1.0);
        let r = work
            .solve(&a, &rhs, &mut x, opts, |s| states.push(s))
            .expect("solve");
        assert_eq!(r.termination, Termination::Converged);
        assert!(r.backtracks > 0);
        assert_eq!(states.len(), r.state.iterations + 1);
        if method == Ista {
            assert!(
                states
                    .windows(2)
                    .all(|w| w[1].objective <= w[0].objective + 1e-13)
            );
        }
        assert_eq!(r.state.nonzeros, 2);
        assert!((r.state.objective - 5.5).abs() < 1e-12);
        assert!((r.state.residual - 1.0).abs() < 1e-10);
        for (&actual, expected) in x.iter().zip([I.scale(2.0), ZERO, ONE.scale(-3.0)]) {
            close(actual, expected, 1e-9);
        }
        let warm = work.solve(&a, &rhs, &mut x, opts, |_| {}).expect("reuse");
        assert_eq!(warm.termination, Termination::InitialResidual);
        assert_eq!(warm.state.iterations, 0);
    }
}

#[test]
fn bounded_work_stagnation_and_invalid_inputs() {
    let a = Dense::new(1, 1, &[ONE]).expect("shape");
    let mut work = Workspace::new(1, 1).expect("workspace");
    let mut x = [ONE];
    let mut opts = options(Fista, 0.0);
    opts.initial_lipschitz = 1e100;
    let result = work
        .solve(&a, &[ZERO], &mut x, opts, |_| {})
        .expect("solve");
    assert_eq!(result.termination, Termination::Stagnated);
    assert!(result.state.kkt > result.threshold);
    opts.initial_lipschitz = 1e-30;
    assert_eq!(
        work.solve(&a, &[ZERO], &mut x, opts, |_| {})
            .expect_err("search"),
        LassoError::LineSearch
    );
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        opts.initial_lipschitz = bad;
        assert_eq!(
            work.solve(&a, &[ZERO], &mut x, opts, |_| {})
                .expect_err("curvature"),
            LassoError::InvalidParameter
        );
    }
    opts.initial_lipschitz = 2.0;
    opts.lambda = -1.0;
    assert_eq!(
        work.solve(&a, &[ZERO], &mut x, opts, |_| {})
            .expect_err("lambda"),
        LassoError::InvalidParameter
    );
    opts.lambda = 0.0;
    assert!(work.solve(&a, &[], &mut x, opts, |_| {}).is_err());
    assert_eq!(
        work.solve(&a, &[C::new(f64::NAN, 0.0)], &mut x, opts, |_| {})
            .expect_err("data"),
        LassoError::Numerical
    );
    assert_eq!(x, [ONE]);
    opts.policy = ConvergencePolicy::with_check_interval(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(0.0),
        2,
        5,
    )
    .expect("policy");
    let result = work
        .solve(&a, &[ZERO], &mut x, opts, |_| {})
        .expect("partial");
    assert_eq!(result.termination, Termination::MaxIterations);
    assert_eq!(result.state.iterations, 2);
    close(x[0], ONE.scale(0.25), 1e-15);
    opts.initial_lipschitz = 1.0;
    let result = work
        .solve(&a, &[ZERO], &mut x, opts, |_| {})
        .expect("least squares");
    assert_eq!(result.termination, Termination::Converged);
    assert_eq!(x, [ZERO]);
}

// Rectangular matrix-free map x -> [2ix, x]. Exercise failure after
// a committed update, including an invalid adjoint result.
struct Map {
    calls: std::cell::Cell<usize>,
    poison: bool,
}
impl ComplexRectangularOperator for Map {
    fn rows(&self) -> usize {
        2
    }
    fn columns(&self) -> usize {
        1
    }
    fn apply(&self, x: &[C], y: &mut [C]) -> Result<(), Error> {
        y[0] = I.scale(2.0) * x[0];
        y[1] = x[0];
        Ok(())
    }
    fn apply_adjoint(&self, y: &[C], x: &mut [C]) -> Result<(), Error> {
        self.calls.set(self.calls.get() + 1);
        if self.calls.get() == 4 {
            if !self.poison {
                return Err(Error::OperatorFailure);
            }
            x[0] = C::new(f64::NAN, 0.0);
        } else {
            x[0] = y[1] - I.scale(2.0) * y[0];
        }
        Ok(())
    }
}

#[test]
fn matrix_free_failure_preserves_last_commit_and_reuse() {
    let mut work = Workspace::new(2, 1).expect("shape");
    for poison in [false, true] {
        let op = Map {
            calls: std::cell::Cell::new(0),
            poison,
        };
        let mut x = [ZERO];
        let rhs = [I.scale(2.0), ONE];
        let opts = options(Fista, 1.0);
        let mut observations = 0;
        let err = work
            .solve(&op, &rhs, &mut x, opts, |_| observations += 1)
            .expect_err("fourth adjoint fails");
        assert_eq!(observations, 2);
        assert_eq!(
            err,
            if poison {
                LassoError::Numerical
            } else {
                LassoError::Workspace(Error::OperatorFailure)
            }
        );
        close(x[0], ONE.scale(0.5), 1e-15);
        let r = work.solve(&op, &rhs, &mut x, opts, |_| {}).expect("retry");
        assert_eq!(r.termination, Termination::Converged);
        close(x[0], ONE.scale(0.8), 1e-10);
    }
}

#[test]
fn acceleration_and_restart_follow_the_scalar_quadratic() {
    // For A=b=1 and L=2 a plain step halves the distance to one.
    // The first nonzero momentum acts on x2 - x1 = 1/4 before step 3.
    let a = Dense::new(1, 1, &[ONE]).expect("shape");
    let mut work = Workspace::new(1, 1).expect("workspace");
    let t1 = 0.5 * (1.0 + 5.0_f64.sqrt());
    let t2 = 0.5 * (1.0 + (1.0 + 4.0 * t1 * t1).sqrt());
    for method in [Ista, Fista] {
        let mut x = [ZERO];
        let mut history = Vec::new();
        let mut opts = options(method, 0.0);
        opts.initial_lipschitz = 2.0;
        opts.policy = ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.0),
            RelativeTolerance::from_ratio(0.0),
            6,
        )
        .expect("policy");
        let report = work
            .solve(&a, &[ONE], &mut x, opts, |s| history.push(s))
            .expect("solve");
        assert_eq!(report.termination, Termination::MaxIterations);
        assert_eq!(report.state.iterations, 6);
        assert_eq!(history.len(), 7);
        let beta = if method == Fista {
            (t1 - 1.0) / t2
        } else {
            0.0
        };
        assert!((history[3].residual - (1.0 - beta) / 8.0).abs() < 1e-15);
        if method == Fista {
            // Step five overshoots. Dropping momentum then quarters the cost.
            assert!(history[5].objective > history[4].objective);
            assert!((history[6].objective - 0.25 * history[5].objective).abs() < 1e-16);
            close(x[0], ONE.scale(1.008_046_467_823_825_2), 1e-14);
        } else {
            close(x[0], ONE.scale(63.0 / 64.0), 1e-15);
        }
    }
}
