//! No solver reports convergence with a non-finite entry in its solution.
//!
//! The nullspace-guess system hides one unknown from every operator
//! application, so a residual formed through the operator is finite however
//! that unknown is set. Each solver must still end in
//! [`Termination::NonFinite`] when the hidden entry is `NaN` or infinite, and
//! must end as it does for a zero guess when the entry is finite.

use athena_core::{
    AbsoluteTolerance, BiCgStab, BiCgStabWorkspace, Cg, CgWorkspace, Chebyshev, ChebyshevWorkspace,
    ConvergencePolicy, DeflatedCg, DeflationSubspace, Gmres, GmresWorkspace, Identity, Lsqr,
    LsqrWorkspace, Minres, MinresWorkspace, RelativeTolerance, SpectralBounds, Termination,
};
use athena_leto::{CsrOperator, LetoBackend, RectangularCsrOperator};
use eunomia::{FloatElement, RealField};
use leto::Array1;
use leto_ops::RealScalar;
use mnemosyne_arena::ScratchElement;

#[path = "common/nullspace_guess.rs"]
mod nullspace_guess;

/// One solver run on the nullspace-guess system.
type Run<T> = fn(&Array1<T>, &mut Array1<T>) -> Termination;

fn policy<T>() -> ConvergencePolicy<T>
where
    T: RealScalar + RealField,
{
    ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(T::from_f64(0.0)),
        RelativeTolerance::from_ratio(T::from_f64(0.0)),
        4,
    )
    .expect("exact convergence")
}

fn cg<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(nullspace_guess::matrix()).expect("square operator");
    let mut workspace = CgWorkspace::new(&backend, 2).expect("workspace");
    Cg::solve_into(
        &backend,
        &operator,
        &Identity,
        rhs,
        x,
        &mut workspace,
        policy(),
    )
    .expect("valid dimensions")
    .termination
}

fn minres<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(nullspace_guess::matrix()).expect("square operator");
    let mut workspace = MinresWorkspace::new(&backend, 2).expect("workspace");
    Minres::solve_into(&backend, &operator, rhs, x, &mut workspace, policy())
        .expect("valid dimensions")
        .termination
}

fn gmres<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement + ScratchElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(nullspace_guess::matrix()).expect("square operator");
    let mut workspace = GmresWorkspace::<_, 2>::new(&backend, 2).expect("workspace");
    Gmres::<LetoBackend<T>, 2>::solve_into(
        &backend,
        &operator,
        &Identity,
        rhs,
        x,
        &mut workspace,
        policy(),
    )
    .expect("valid dimensions")
    .termination
}

fn bicgstab<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(nullspace_guess::matrix()).expect("square operator");
    let mut workspace = BiCgStabWorkspace::new(&backend, 2).expect("workspace");
    BiCgStab::solve_into(
        &backend,
        &operator,
        &Identity,
        rhs,
        x,
        &mut workspace,
        policy(),
    )
    .expect("valid dimensions")
    .termination
}

fn lsqr<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = RectangularCsrOperator::new(nullspace_guess::matrix());
    let mut workspace = LsqrWorkspace::new(&backend, 2, 2).expect("workspace");
    Lsqr::solve_into(&backend, &operator, rhs, x, &mut workspace, policy())
        .expect("valid dimensions")
        .termination
}

/// The operator is singular and the singleton bounds `(1, 1)` omit its zero
/// eigenvalue, so this run lies outside the symmetric positive-definite
/// domain `Chebyshev` documents. The hidden entry needs an empty column, so no
/// positive-definite operator can carry it; the rows pin only which exit the
/// solver takes and that it checks the solution there.
fn chebyshev<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(nullspace_guess::matrix()).expect("square operator");
    let mut workspace = ChebyshevWorkspace::new(&backend, 2).expect("workspace");
    let bounds = SpectralBounds::new(T::from_f64(1.0), T::from_f64(1.0)).expect("ordered bounds");
    Chebyshev::solve_into(
        &backend,
        &operator,
        rhs,
        x,
        &mut workspace,
        policy(),
        bounds,
    )
    .expect("valid dimensions")
    .termination
}

fn deflated_cg<T>(rhs: &Array1<T>, x: &mut Array1<T>) -> Termination
where
    T: RealScalar + RealField + FloatElement,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(nullspace_guess::matrix()).expect("square operator");
    let first = nullspace_guess::right_hand_side(T::from_f64(1.0));
    let subspace = DeflationSubspace::from_vectors(&backend, &operator, &[first])
        .expect("independent basis and invertible coarse matrix");
    let mut workspace = CgWorkspace::new(&backend, 2).expect("workspace");
    DeflatedCg::solve_into(
        &backend,
        &operator,
        &subspace,
        rhs,
        x,
        &mut workspace,
        policy(),
    )
    .expect("valid dimensions")
    .termination
}

fn every_solver_checks_the_hidden_entry<T>(large: T)
where
    T: RealScalar + RealField + FloatElement + ScratchElement,
{
    let solvers: [(&str, Run<T>); 7] = [
        ("cg", cg::<T>),
        ("minres", minres::<T>),
        ("gmres", gmres::<T>),
        ("bicgstab", bicgstab::<T>),
        ("lsqr", lsqr::<T>),
        ("chebyshev", chebyshev::<T>),
        ("deflated cg", deflated_cg::<T>),
    ];
    let mut mismatches = Vec::new();
    for (name, run) in solvers {
        for first in [T::from_f64(0.0), T::from_f64(1.0)] {
            let rhs = nullspace_guess::right_hand_side(first);
            let reference = run(&rhs, &mut nullspace_guess::guess(T::from_f64(0.0)));
            assert!(
                matches!(
                    reference,
                    Termination::InitialResidual | Termination::Converged
                ),
                "{name}: the zero guess must converge, got {reference:?}"
            );
            for (hidden, finite) in nullspace_guess::hidden_entries(large) {
                let expected = if finite {
                    reference
                } else {
                    Termination::NonFinite
                };
                let got = run(&rhs, &mut nullspace_guess::guess(hidden));
                if got != expected {
                    mismatches.push(format!(
                        "{name}, rhs {first:?}, hidden {hidden:?}: {got:?}, expected {expected:?}"
                    ));
                }
            }
        }
    }
    assert_eq!(mismatches, Vec::<String>::new());
}

/// `b = (0, 1)` lies in the left null space of the operator, so `Aᵀ r = 0`
/// and LSQR ends [`Termination::NormalEquations`] at initialization, whatever
/// the hidden entry is. Its check must still demote a non-finite entry.
fn lsqr_checks_the_normal_equations_exit<T>(large: T)
where
    T: RealScalar + RealField + FloatElement,
{
    let rhs =
        Array1::from_shape_vec([2], vec![T::from_f64(0.0), T::from_f64(1.0)]).expect("two entries");
    let mut mismatches = Vec::new();
    for (hidden, finite) in nullspace_guess::hidden_entries(large) {
        let expected = if finite {
            Termination::NormalEquations
        } else {
            Termination::NonFinite
        };
        let got = lsqr(&rhs, &mut nullspace_guess::guess(hidden));
        if got != expected {
            mismatches.push(format!("hidden {hidden:?}: {got:?}, expected {expected:?}"));
        }
    }
    assert_eq!(mismatches, Vec::<String>::new());
}

#[test]
fn lsqr_checks_the_normal_equations_exit_for_every_hidden_entry() {
    lsqr_checks_the_normal_equations_exit(f32::MAX);
    lsqr_checks_the_normal_equations_exit(f64::MAX);
}

#[test]
fn solvers_never_report_a_non_finite_solution_as_converged() {
    every_solver_checks_the_hidden_entry(f32::MAX);
    every_solver_checks_the_hidden_entry(f64::MAX);
}
