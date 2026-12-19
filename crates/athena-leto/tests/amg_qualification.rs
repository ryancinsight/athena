//! Same-input, same-runner AMG baseline/candidate measurement.
//!
//! This harness deliberately uses only public APIs present on both revisions.
//! The hosted qualification workflow copies this file into a detached baseline
//! checkout; it does not modify the baseline's implementation or lockfile.
//! Run the ignored test in release mode, alone, with output enabled.

use athena_core::{
    AbsoluteTolerance, Cg, CgWorkspace, ConvergencePolicy, RelativeTolerance, Termination,
};
use athena_leto::{
    AMGConfig, AlgebraicMultigrid, CsrOperator, CycleType, LetoBackend, SmootherType,
};
use leto::Array1;
use leto_ops::CsrMatrix;
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 7;
const APPLICATIONS: u32 = 128;

struct Fixture {
    name: &'static str,
    width: usize,
    height: usize,
    diagonal: f64,
}

fn matrix(fixture: &Fixture) -> CsrMatrix<f64> {
    let unknowns = fixture.width * fixture.height;
    let mut values = Vec::with_capacity(unknowns * 5);
    let mut columns = Vec::with_capacity(unknowns * 5);
    let mut offsets = Vec::with_capacity(unknowns + 1);
    offsets.push(0);
    for row in 0..fixture.height {
        for col in 0..fixture.width {
            let index = row * fixture.width + col;
            if row > 0 {
                values.push(-1.0);
                columns.push(index - fixture.width);
            }
            if col > 0 {
                values.push(-1.0);
                columns.push(index - 1);
            }
            values.push(fixture.diagonal);
            columns.push(index);
            if col + 1 < fixture.width {
                values.push(-1.0);
                columns.push(index + 1);
            }
            if row + 1 < fixture.height {
                values.push(-1.0);
                columns.push(index + fixture.width);
            }
            offsets.push(values.len());
        }
    }
    CsrMatrix::from_parts(values, columns, offsets, unknowns, unknowns)
        .expect("pinned fixture is valid CSR")
}

// Independent scalar row sum: no Athena backend operation, Leto matvec,
// preconditioner residual or recurrence residual is used for certification.
fn row_image(matrix: &CsrMatrix<f64>, vector: &[f64], row: usize) -> f64 {
    (matrix.row_ptr()[row]..matrix.row_ptr()[row + 1])
        .map(|entry| matrix.values()[entry] * vector[matrix.col_indices()[entry]])
        .sum()
}

fn relative_residual(matrix: &CsrMatrix<f64>, solution: &[f64], rhs: &[f64]) -> f64 {
    let squared_residual: f64 = rhs
        .iter()
        .enumerate()
        .map(|(row, value)| (value - row_image(matrix, solution, row)).powi(2))
        .sum();
    let squared_rhs: f64 = rhs.iter().map(|value| value.powi(2)).sum();
    (squared_residual / squared_rhs).sqrt()
}

fn config() -> AMGConfig<f64> {
    // Explicit symmetry is essential for an apples-to-apples PCG comparison:
    // the predecessor defaults to forward GS before AND after correction.
    AMGConfig {
        cycle_type: CycleType::VCycle,
        smoother_type: SmootherType::SymmetricGaussSeidel,
        ..AMGConfig::default()
    }
}

fn median(mut measurements: [u128; SAMPLES]) -> u128 {
    measurements.sort_unstable();
    measurements[SAMPLES / 2]
}

fn measure_setup(matrix: &CsrMatrix<f64>) -> u128 {
    let mut measurements = [0; SAMPLES];
    for sample in &mut measurements {
        let started = Instant::now();
        let prepared = AlgebraicMultigrid::new(matrix, config()).expect("AMG setup must succeed");
        *sample = started.elapsed().as_nanos();
        drop(black_box(prepared));
    }
    median(measurements)
}

fn measure_apply(amg: &AlgebraicMultigrid<f64>, rhs: &Array1<f64>) -> u128 {
    let mut output = Array1::zeros([rhs.shape()[0]]);
    amg.apply_to(rhs, &mut output).expect("warm-up AMG apply");
    let mut measurements = [0; SAMPLES];
    for sample in &mut measurements {
        let started = Instant::now();
        for _ in 0..APPLICATIONS {
            amg.apply_to(black_box(rhs), &mut output)
                .expect("measured AMG apply");
            let _ = black_box(&output);
        }
        *sample = started.elapsed().as_nanos() / u128::from(APPLICATIONS);
    }
    median(measurements)
}

fn measure_pcg(
    matrix: &CsrMatrix<f64>,
    amg: &AlgebraicMultigrid<f64>,
    rhs: &Array1<f64>,
) -> (u128, usize, f64) {
    let backend = LetoBackend::<f64>::default();
    let operator = CsrOperator::new(matrix.clone()).expect("matrix is square");
    let mut workspace = CgWorkspace::new(&backend, rhs.shape()[0]).expect("CG workspace");
    let mut solution = Array1::zeros([rhs.shape()[0]]);
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(0.0),
        RelativeTolerance::from_ratio(1.0e-8),
        rhs.shape()[0],
    )
    .expect("valid convergence policy");

    let mut solve_once = || {
        solution.fill(0.0);
        let started = Instant::now();
        let report = Cg::<LetoBackend<f64>>::solve_into(
            &backend,
            &operator,
            amg,
            rhs,
            &mut solution,
            &mut workspace,
            policy,
        )
        .expect("PCG execution must succeed");
        let elapsed = started.elapsed().as_nanos();
        assert_eq!(report.termination, Termination::Converged);
        let residual = relative_residual(
            matrix,
            solution.as_slice().expect("contiguous solution"),
            rhs.as_slice().expect("contiguous rhs"),
        );
        assert!(
            residual <= 1.01e-8,
            "independent true residual {residual:e}"
        );
        (elapsed, report.iterations, residual)
    };

    let (_, iterations, _) = solve_once();
    let mut measurements = [0; SAMPLES];
    let mut worst_residual: f64 = 0.0;
    for sample in &mut measurements {
        let (elapsed, count, residual) = solve_once();
        *sample = elapsed;
        assert_eq!(
            count, iterations,
            "same start must give the same iteration count"
        );
        worst_residual = worst_residual.max(residual);
    }
    (median(measurements), iterations, worst_residual)
}

fn qualify(fixture: &Fixture) {
    let operator = matrix(fixture);
    let n = operator.nrows();
    let manufactured: Vec<f64> = (0..n)
        .map(|index| 0.25 + f64::from(u32::try_from(index % 17).expect("small residue")) / 16.0)
        .collect();
    let rhs = Array1::from_shape_vec(
        [n],
        (0..n)
            .map(|row| row_image(&operator, &manufactured, row))
            .collect(),
    )
    .expect("pinned right-hand side shape");
    let setup_ns = measure_setup(&operator);
    let amg = AlgebraicMultigrid::new(&operator, config()).expect("AMG setup");
    let levels = amg.statistics().num_levels;
    assert!(levels > 1, "fixture must exercise multilevel traversal");
    let apply_ns = measure_apply(&amg, &rhs);
    let (pcg_ns, iterations, residual) = measure_pcg(&operator, &amg, &rhs);
    println!(
        "AMG_QUALIFY {} n={n} levels={levels} setup_ns={setup_ns} apply_ns={apply_ns} pcg_ns={pcg_ns} iterations={iterations} residual={residual:e}",
        fixture.name
    );
}

#[test]
#[ignore = "release same-runner qualification; run by amg-qualification workflow"]
fn amg_v_cycle_same_runner() {
    for fixture in [
        Fixture {
            name: "dominant-tridiagonal-128",
            width: 128,
            height: 1,
            diagonal: 4.0,
        },
        Fixture {
            name: "poisson-1d-512",
            width: 512,
            height: 1,
            diagonal: 2.0,
        },
        Fixture {
            name: "poisson-2d-16",
            width: 16,
            height: 16,
            diagonal: 4.0,
        },
        Fixture {
            name: "poisson-2d-32",
            width: 32,
            height: 32,
            diagonal: 4.0,
        },
    ] {
        qualify(&fixture);
    }
}
