//! Component-block preconditioning of an enclosed Stokes flow on a staggered grid.

use athena_core::{
    AbsoluteTolerance, ConvergencePolicy, Gmres, GmresWorkspace, Identity, Preconditioner,
    RelativeTolerance, Termination,
};
use athena_leto::{ComponentBlockPreconditioner, CsrOperator, LetoBackend, VelocityComponentCount};
use eunomia::{FloatElement, NumericElement, RealField};
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};
use mnemosyne_arena::ScratchElement;

const CELLS: usize = 12;
const FACES: usize = (CELLS - 1) * CELLS;
const ORDER: usize = 2 * FACES + CELLS * CELLS;

/// `[A G; G' 0]` in units of the cell size: the velocities across the interior faces
/// of each direction, then the cell pressures, which are free up to a constant.
fn stokes<T: RealScalar + FloatElement>() -> CsrMatrix<T> {
    // A face lies at `along + 1` cells in its own direction and in row `across`.
    let face =
        |axis: usize, along: usize, across: usize| axis * FACES + across * (CELLS - 1) + along;
    let cell = |axis: usize, along: usize, across: usize| {
        let (x, y) = if axis == 0 {
            (along, across)
        } else {
            (across, along)
        };
        2 * FACES + y * CELLS + x
    };
    let mut rows = vec![Vec::<(usize, f64)>::new(); ORDER];
    for axis in 0..2 {
        for across in 0..CELLS {
            for along in 0..CELLS - 1 {
                let this = face(axis, along, across);
                let mut diagonal = 4.0;
                if along > 0 {
                    rows[this].push((face(axis, along - 1, across), -1.0));
                }
                if along + 1 < CELLS - 1 {
                    rows[this].push((face(axis, along + 1, across), -1.0));
                }
                for (inside, other) in [
                    (across > 0, across.wrapping_sub(1)),
                    (across + 1 < CELLS, across + 1),
                ] {
                    if inside {
                        rows[this].push((face(axis, along, other), -1.0));
                    } else {
                        // The wall is half a cell away.
                        diagonal += 1.0;
                    }
                }
                rows[this].push((this, diagonal));
                for (side, sign) in [(along, -1.0), (along + 1, 1.0)] {
                    let pressure = cell(axis, side, across);
                    rows[this].push((pressure, sign));
                    rows[pressure].push((this, sign));
                }
            }
        }
    }
    let (mut values, mut columns, mut row_ptr) = (Vec::new(), Vec::new(), vec![0]);
    for mut row in rows {
        row.sort_unstable_by_key(|entry| entry.0);
        for (column, value) in row {
            columns.push(column);
            values.push(<T as FloatElement>::from_f64(value));
        }
        row_ptr.push(values.len());
    }
    CsrMatrix::from_parts(values, columns, row_ptr, ORDER, ORDER)
        .expect("invariant: sorted rows make a valid matrix")
}

fn iterations<T, P>(matrix: &CsrMatrix<T>, preconditioner: &P, reduction: f64) -> usize
where
    T: RealScalar + RealField + ScratchElement,
    P: Preconditioner<LetoBackend<T>>,
{
    let backend = LetoBackend::<T>::default();
    let operator = CsrOperator::new(matrix.clone()).expect("invariant: matrix is square");
    // A stirring force that no pressure balances.
    let force = (0..ORDER)
        .map(|k| {
            let value = if k < FACES {
                let row = u32::try_from(k / (CELLS - 1)).expect("invariant: a small grid");
                f64::from(row)
            } else {
                0.0
            };
            <T as FloatElement>::from_f64(value)
        })
        .collect();
    let rhs = Array1::from_shape_vec([ORDER], force).expect("invariant: vector shape");
    let mut solution = Array1::zeros([ORDER]);
    let mut workspace =
        GmresWorkspace::<_, 60>::new(&backend, ORDER).expect("invariant: host allocation");
    let ratio = <T as FloatElement>::from_f64(reduction);
    let policy = ConvergencePolicy::new(
        AbsoluteTolerance::from_residual_units(<T as NumericElement>::ZERO),
        RelativeTolerance::from_ratio(ratio),
        600,
    )
    .expect("invariant: tolerance is finite and non-negative");
    let report = Gmres::<LetoBackend<T>, 60>::solve_into(
        &backend,
        &operator,
        preconditioner,
        &rhs,
        &mut solution,
        &mut workspace,
        policy,
    )
    .expect("invariant: dimensions agree");
    if report.termination == Termination::Converged {
        report.iterations
    } else {
        usize::MAX
    }
}

fn component_blocks_pay_off<T>(reduction: f64)
where
    T: RealScalar + RealField + ScratchElement,
{
    let matrix = stokes::<T>();
    let blocks = ComponentBlockPreconditioner::with_velocity_components(
        &matrix,
        2 * FACES,
        CELLS * CELLS,
        VelocityComponentCount::new(2),
    )
    .expect("a mesh couples every velocity to two pressures");
    let with = iterations(&matrix, &blocks, reduction);
    let without = iterations(&matrix, &Identity, reduction);
    assert!(with != usize::MAX, "the preconditioned solve converges");
    assert!(3 * with < without, "{with} against {without} iterations");
}

#[test]
fn component_blocks_precondition_an_enclosed_flow() {
    component_blocks_pay_off::<f64>(1e-9);
    component_blocks_pay_off::<f32>(1e-4);
}
