//! Each solver listed here reports convergence only for a finite solution.
//!
//! The nullspace-guess system hides one unknown from every operator
//! application, so a residual formed through the operator is finite however
//! that unknown is set. Each listed solver must still end in
//! [`Termination::NonFinite`] when the hidden entry is `NaN` or infinite, and
//! must end as it does for a zero guess when the entry is finite.

use athena_core::{
    Cg, CgWorkspace, ConvergencePolicy, Identity, Minres, MinresWorkspace, Termination,
};
use athena_leto::{CsrOperator, LetoBackend};
use eunomia::{FloatElement, RealField};
use leto::Array1;
use leto_ops::RealScalar;

#[path = "common/nullspace_guess.rs"]
mod nullspace_guess;

/// One solver run on the nullspace-guess system.
type Run<T> = fn(&Array1<T>, &mut Array1<T>) -> Termination;

fn policy<T>() -> ConvergencePolicy<T>
where
    T: RealScalar + RealField,
{
    ConvergencePolicy::new(T::from_f64(0.0), T::from_f64(0.0), 4).expect("exact convergence")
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

fn every_solver_checks_the_hidden_entry<T>(large: T)
where
    T: RealScalar + RealField + FloatElement,
{
    let solvers: [(&str, Run<T>); 2] = [("cg", cg::<T>), ("minres", minres::<T>)];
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

#[test]
fn solvers_never_report_a_non_finite_solution_as_converged() {
    every_solver_checks_the_hidden_entry(f32::MAX);
    every_solver_checks_the_hidden_entry(f64::MAX);
}
