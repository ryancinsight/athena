//! End-to-end Krylov qualification for the configured AMG cycles.

use athena_core::{
    AbsoluteTolerance, Cg, CgWorkspace, ConvergencePolicy, Gmres, GmresWorkspace,
    RelativeTolerance, Termination,
};
use athena_leto::{AMGConfig, AlgebraicMultigrid, CsrOperator, CycleType, Jacobi, LetoBackend};
use leto::Array1;
use leto_ops::CsrMatrix;

const ORDER: usize = 128;

fn tridiagonal(lower: f64, upper: f64) -> CsrMatrix<f64> {
    let mut values = Vec::new();
    let mut columns = Vec::new();
    let mut offsets = vec![0];
    for row in 0..ORDER {
        if row > 0 {
            values.push(lower);
            columns.push(row - 1);
        }
        values.push(2.0);
        columns.push(row);
        if row + 1 < ORDER {
            values.push(upper);
            columns.push(row + 1);
        }
        offsets.push(values.len());
    }
    CsrMatrix::from_parts(values, columns, offsets, ORDER, ORDER)
        .expect("manufactured tridiagonal system")
}

fn check_residual(solution: &Array1<f64>, lower: f64, upper: f64) {
    // Direct substitution into the stencil with b_i = 1, independent of
    // the CSR matrix implementation and the solver's convergence report.
    let solution = solution.as_slice().expect("contiguous solution");
    let squared_residual: f64 = solution
        .iter()
        .enumerate()
        .map(|(row, &center)| {
            let left = if row > 0 { solution[row - 1] } else { 0.0 };
            let right = solution.get(row + 1).copied().unwrap_or(0.0);
            (1.0 - (lower * left + 2.0 * center + upper * right)).powi(2)
        })
        .sum();
    let rhs_squared = f64::from(u32::try_from(ORDER).expect("fixture order fits"));
    let relative = (squared_residual / rhs_squared).sqrt();
    assert!(
        relative <= 1.01e-8,
        "independent true residual {relative:e}"
    );
}

fn policy() -> ConvergencePolicy<f64> {
    ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(1.0e-8),
        ORDER * 2,
    )
    .expect("positive iteration budget and valid tolerance")
}

fn config(cycle_type: CycleType) -> AMGConfig<f64> {
    AMGConfig {
        cycle_type,
        min_coarse_size: 8,
        ..AMGConfig::default()
    }
}

#[test]
fn default_gauss_seidel_v_and_w_cycles_converge_with_pcg() {
    let matrix = tridiagonal(-1.0, -1.0);
    let operator = CsrOperator::new(matrix.clone()).expect("square matrix");
    let backend = LetoBackend::<f64>::default();
    let rhs = Array1::from_shape_vec([ORDER], vec![1.0; ORDER]).expect("right-hand side shape");
    let mut output = Array1::zeros([ORDER]);
    let mut workspace = CgWorkspace::new(&backend, ORDER).expect("CG workspace");
    let jacobi = Jacobi::from_csr(&matrix).expect("nonzero diagonal");
    let jacobi_report = Cg::<LetoBackend<f64>>::solve_into(
        &backend,
        &operator,
        &jacobi,
        &rhs,
        &mut output,
        &mut workspace,
        policy(),
    )
    .expect("Jacobi PCG solve");
    assert_eq!(jacobi_report.termination, Termination::Converged);
    check_residual(&output, -1.0, -1.0);

    for cycle_type in [CycleType::VCycle, CycleType::WCycle] {
        let amg = AlgebraicMultigrid::new(&matrix, config(cycle_type)).expect("AMG setup");
        assert!(amg.statistics().num_levels >= 3);
        output.fill(0.0);
        let report = Cg::<LetoBackend<f64>>::solve_into(
            &backend,
            &operator,
            &amg,
            &rhs,
            &mut output,
            &mut workspace,
            policy(),
        )
        .expect("AMG PCG solve");
        assert_eq!(report.termination, Termination::Converged);
        check_residual(&output, -1.0, -1.0);
        assert!(
            report.iterations <= jacobi_report.iterations,
            "{cycle_type:?} unexpectedly worse than Jacobi"
        );
    }
}

#[test]
fn f_cycle_converges_with_gmres_on_nonsymmetric_system() {
    let matrix = tridiagonal(-1.0, -0.5);
    let amg =
        AlgebraicMultigrid::new(&matrix, config(CycleType::FCycle)).expect("AMG F-cycle setup");
    assert!(amg.statistics().num_levels >= 3);
    let operator = CsrOperator::new(matrix).expect("square matrix");
    let backend = LetoBackend::<f64>::default();
    let rhs = Array1::from_shape_vec([ORDER], vec![1.0; ORDER]).expect("right-hand side shape");
    let mut output = Array1::zeros([ORDER]);
    let mut workspace = GmresWorkspace::<_, 16>::new(&backend, ORDER).expect("GMRES workspace");
    let report = Gmres::<LetoBackend<f64>, 16>::solve_into(
        &backend,
        &operator,
        &amg,
        &rhs,
        &mut output,
        &mut workspace,
        policy(),
    )
    .expect("F-cycle GMRES solve");
    assert_eq!(report.termination, Termination::Converged);
    check_residual(&output, -1.0, -0.5);
}
