//! Saddle-point preconditioner tests, from the recorded `CFDrs` fixtures.
//!
//! Every value test runs at both shipped precisions with a bound derived from
//! the arithmetic depth of the `SIMPLE` recurrence: one reciprocal plus a few
//! O(1) products and sums per entry, so `16·ε_T·max(|expected|, 1)` bounds
//! each side of the comparison. The fixtures are dyadic, so the entries
//! themselves are exact at `f32` and `f64`.

use athena_core::Preconditioner;
use eunomia::{FloatElement, NumericElement, RealField};
use leto::{Array1, LetoError};
use leto_ops::CsrMatrix;

use super::diagonal::DiagonalPreconditioner;
use super::physics::{SaddlePhysics, VelocityComponentCount};
use super::{BlockDiagonalPreconditioner, ComponentBlockPreconditioner, SimplePreconditioner};
use crate::LetoBackend;
use aequitas::systems::si::quantities::KinematicViscosity;
use aequitas::systems::si::units::SquareMeterPerSecond;

macro_rules! csr {
    ($t:ty, $values:expr, $cols:expr, $row_ptr:expr, $rows:expr, $cols_count:expr) => {
        CsrMatrix::from_parts(
            $values
                .iter()
                .map(|&v| <$t as FloatElement>::from_f64(v))
                .collect(),
            $cols.to_vec(),
            $row_ptr.to_vec(),
            $rows,
            $cols_count,
        )
        .expect("invariant: fixture CSR structure is valid")
    };
}

macro_rules! saddle_point_matrix {
    ($t:ty) => {
        csr!(
            $t,
            [4.0, 1.0, 4.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [0usize, 2, 1, 3, 0, 2, 1, 3],
            [0usize, 2, 4, 6, 8],
            4,
            4
        )
    };
}

macro_rules! normalized_saddle_point_matrix {
    ($t:ty) => {
        csr!(
            $t,
            [4.0, -1.0, 4.0, -1.0, -1.0, -1.0],
            [0usize, 2, 1, 3, 0, 1],
            [0usize, 2, 4, 5, 6],
            4,
            4
        )
    };
}

macro_rules! component_saddle_point_matrix {
    ($t:ty) => {
        csr!(
            $t,
            [4.0, -1.0, 4.0, -1.0, 4.0, 4.0, 4.0, 4.0, -1.0, -1.0],
            [0usize, 6, 1, 7, 2, 3, 4, 5, 0, 1],
            [0usize, 2, 4, 5, 6, 7, 8, 9, 10],
            8,
            8
        )
    };
}

/// Saddle system with several couplings per pressure row and column.
///
/// Six component-major velocity DOFs (component size 2, no cross-component
/// momentum entries) and two pressure DOFs. Every pressure row couples three
/// or four velocities, pressure columns share velocity 5, and the pressure
/// block carries an off-diagonal entry, so the coupling stores hold
/// multi-entry rows and columns in both directions. All entries are dyadic,
/// so every product and sum before the Schur reciprocals is exact.
macro_rules! coupled_saddle_point_matrix {
    ($t:ty) => {
        csr!(
            $t,
            [
                4.0, -1.0, 1.0, -1.0, 4.0, -0.5, 4.0, -1.0, 1.0, -0.5, 4.0, 0.25, 4.0, -1.0, 4.0,
                2.0, 0.5, 1.0, -1.0, 0.5, 1.0, 2.0, 0.5, 1.0, -0.5, 0.25, 3.0
            ],
            [
                0usize, 1, 6, 0, 1, 6, 2, 3, 7, 2, 3, 6, 4, 7, 5, 6, 7, 0, 1, 3, 5, 6, 7, 2, 4, 5,
                7
            ],
            [0usize, 3, 6, 9, 12, 14, 17, 23, 27],
            8,
            8
        )
    };
}

macro_rules! close {
    ($t:ty, $actual:expr, $expected:expr) => {{
        let expected = <$t as FloatElement>::from_f64($expected);
        let bound = <$t as FloatElement>::from_f64(16.0)
            * <$t as RealField>::EPSILON
            * expected.abs().max(<$t as NumericElement>::ONE);
        assert!(
            ($actual - expected).abs() <= bound,
            "value {} deviates from {expected} beyond {bound}",
            $actual
        );
    }};
}

macro_rules! diagonal_values_invert_the_matrix_diagonal_case {
    ($t:ty) => {{
        let matrix = csr!($t, [2.0, 4.0, 8.0], [0usize, 1, 2], [0usize, 1, 2, 3], 3, 3);
        let precond = DiagonalPreconditioner::new(&matrix);
        close!($t, precond.diag_inv()[0], 0.5);
        close!($t, precond.diag_inv()[1], 0.25);
        close!($t, precond.diag_inv()[2], 0.125);
    }};
}

#[test]
fn diagonal_values_invert_the_matrix_diagonal() {
    diagonal_values_invert_the_matrix_diagonal_case!(f32);
    diagonal_values_invert_the_matrix_diagonal_case!(f64);
}

macro_rules! block_diagonal_scales_both_blocks_case {
    ($t:ty) => {{
        let matrix = saddle_point_matrix!($t);
        let precond = BlockDiagonalPreconditioner::new(&matrix, 2, 2)
            .expect("invariant: matrix order matches the block split");
        let backend = LetoBackend::<$t>::default();
        let b = Array1::from_shape_vec(
            [4],
            vec![
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(1.0),
                <$t as FloatElement>::from_f64(1.0),
            ],
        )
        .expect("invariant: rhs shape");
        let mut x = Array1::zeros([4]);
        Preconditioner::apply(&precond, &backend, b.view(), x.view_mut())
            .expect("invariant: rhs length matches");
        // Momentum block: u = [4/4, 4/4]; pressure block: p = [1/1, 1/1].
        for index in 0..4 {
            close!($t, x[index], 1.0);
        }
    }};
}

#[test]
fn block_diagonal_scales_both_blocks() {
    block_diagonal_scales_both_blocks_case!(f32);
    block_diagonal_scales_both_blocks_case!(f64);
}

macro_rules! simple_coupled_correction_case {
    ($t:ty) => {{
        let matrix = saddle_point_matrix!($t);
        let precond = SimplePreconditioner::new(&matrix, 2, 2)
            .expect("invariant: matrix order matches the block split");
        let backend = LetoBackend::<$t>::default();
        let b = Array1::from_shape_vec(
            [4],
            vec![
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(2.0),
                <$t as FloatElement>::from_f64(2.0),
            ],
        )
        .expect("invariant: rhs shape");
        let mut x = Array1::zeros([4]);
        Preconditioner::apply(&precond, &backend, b.view(), x.view_mut())
            .expect("invariant: rhs length matches");
        // C - D diag(A)^-1 G = 3/4, yielding the exact solution.
        close!($t, x[0], 2.0 / 3.0);
        close!($t, x[1], 2.0 / 3.0);
        close!($t, x[2], 4.0 / 3.0);
        close!($t, x[3], 4.0 / 3.0);
    }};
}

#[test]
fn simple_coupled_correction_is_exact() {
    simple_coupled_correction_case!(f32);
    simple_coupled_correction_case!(f64);
}

macro_rules! simple_preserves_normalized_continuity_sign_case {
    ($t:ty) => {{
        let matrix = normalized_saddle_point_matrix!($t);
        let precond = SimplePreconditioner::new(&matrix, 2, 2)
            .expect("invariant: matrix order matches the block split");
        let backend = LetoBackend::<$t>::default();
        let b = Array1::from_shape_vec(
            [4],
            vec![
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(2.0),
                <$t as FloatElement>::from_f64(2.0),
            ],
        )
        .expect("invariant: rhs shape");
        let mut x = Array1::zeros([4]);
        Preconditioner::apply(&precond, &backend, b.view(), x.view_mut())
            .expect("invariant: rhs length matches");
        close!($t, x[0], -2.0);
        close!($t, x[1], -2.0);
        close!($t, x[2], -12.0);
        close!($t, x[3], -12.0);
    }};
}

#[test]
fn simple_preserves_normalized_continuity_sign() {
    simple_preserves_normalized_continuity_sign_case!(f32);
    simple_preserves_normalized_continuity_sign_case!(f64);
}

macro_rules! component_factors_velocity_blocks_case {
    ($t:ty) => {{
        let matrix = component_saddle_point_matrix!($t);
        let precond = ComponentBlockPreconditioner::new(&matrix, 6, 2)
            .expect("invariant: no cross-component coupling");
        let backend = LetoBackend::<$t>::default();
        let b = Array1::from_shape_vec(
            [8],
            vec![
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(0.0),
                <$t as FloatElement>::from_f64(0.0),
                <$t as FloatElement>::from_f64(0.0),
                <$t as FloatElement>::from_f64(0.0),
                <$t as FloatElement>::from_f64(2.0),
                <$t as FloatElement>::from_f64(2.0),
            ],
        )
        .expect("invariant: rhs shape");
        let mut x = Array1::zeros([8]);
        Preconditioner::apply(&precond, &backend, b.view(), x.view_mut())
            .expect("invariant: rhs length matches");
        close!($t, x[0], -2.0);
        close!($t, x[1], -2.0);
        close!($t, x[2], 0.0);
        close!($t, x[3], 0.0);
        close!($t, x[4], 0.0);
        close!($t, x[5], 0.0);
        close!($t, x[6], -12.0);
        close!($t, x[7], -12.0);
    }};
}

#[test]
fn component_factors_velocity_blocks() {
    component_factors_velocity_blocks_case!(f32);
    component_factors_velocity_blocks_case!(f64);
}

macro_rules! simple_matches_dense_saddle_formula_case {
    ($t:ty) => {{
        let matrix = coupled_saddle_point_matrix!($t);
        let precond = SimplePreconditioner::new(&matrix, 6, 2)
            .expect("invariant: matrix order matches the block split");
        let backend = LetoBackend::<$t>::default();
        let rhs_values: [f64; 8] = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 1.5, -0.5];
        let b = Array1::from_shape_vec(
            [8],
            rhs_values
                .iter()
                .map(|&v| <$t as FloatElement>::from_f64(v))
                .collect(),
        )
        .expect("invariant: rhs shape");
        let mut x = Array1::zeros([8]);
        Preconditioner::apply(&precond, &backend, b.view(), x.view_mut())
            .expect("invariant: rhs length matches");

        // Dense reference: u* = f / diag(A);
        // S_ii = C_ii - sum_v D_iv G_vi / A_vv; p = (g - D u*) / S_ii;
        // u = u* - diag(A)^-1 G p.
        let entry = |row: usize, column: usize| {
            matrix
                .get(row, column)
                .map(<$t as NumericElement>::to_f64)
                .unwrap_or(0.0)
        };
        let u_star: Vec<f64> = (0..6)
            .map(|velocity| rhs_values[velocity] / entry(velocity, velocity))
            .collect();
        let pressure: Vec<f64> = (0..2)
            .map(|i| {
                let schur = entry(6 + i, 6 + i)
                    - (0..6)
                        .map(|v| entry(6 + i, v) * entry(v, 6 + i) / entry(v, v))
                        .sum::<f64>();
                let divergence_u: f64 = (0..6).map(|v| entry(6 + i, v) * u_star[v]).sum();
                (rhs_values[6 + i] - divergence_u) / schur
            })
            .collect();
        let expected: Vec<f64> = (0..6)
            .map(|v| {
                u_star[v] - (0..2).map(|i| entry(v, 6 + i) * pressure[i]).sum::<f64>() / entry(v, v)
            })
            .chain(pressure.iter().copied())
            .collect();

        // The fixture is dyadic and the reference computes the same
        // recurrence, so both sides lie within 16 eps of each other at the
        // widest precision.
        let bound = 16.0 * <$t as NumericElement>::to_f64(<$t as RealField>::EPSILON);
        for (index, reference) in expected.iter().enumerate() {
            let actual = <$t as NumericElement>::to_f64(x[index]);
            let tolerance = bound * reference.abs().max(1.0);
            assert!(
                (actual - reference).abs() <= tolerance,
                "SIMPLE entry {index}: {actual} vs dense {reference} (tolerance {tolerance})"
            );
        }
    }};
}

#[test]
fn simple_matches_dense_saddle_formula() {
    simple_matches_dense_saddle_formula_case!(f32);
    simple_matches_dense_saddle_formula_case!(f64);
}

#[test]
fn mismatched_lengths_reject_with_length_mismatch() {
    let matrix = saddle_point_matrix!(f64);
    let block = BlockDiagonalPreconditioner::new(&matrix, 2, 2)
        .expect("invariant: matrix order matches the block split");
    let simple = SimplePreconditioner::new(&matrix, 2, 2)
        .expect("invariant: matrix order matches the block split");
    let backend = LetoBackend::<f64>::default();
    let wrong = Array1::zeros([3]);

    match Preconditioner::apply(
        &block,
        &backend,
        wrong.view(),
        Array1::zeros([4]).view_mut(),
    ) {
        Err(crate::LetoBackendError::LengthMismatch { left, .. }) => {
            assert_eq!(left, 3, "the rejection names the received length");
        }
        Err(crate::LetoBackendError::Leto(LetoError::InvalidInput(reason))) => {
            panic!("unexpected variant: {reason}");
        }
        Err(other) => panic!("a length-3 rhs must reject as a length mismatch, got {other}"),
        Ok(()) => panic!("a length-3 rhs must be rejected"),
    }
    match Preconditioner::apply(
        &simple,
        &backend,
        wrong.view(),
        Array1::zeros([4]).view_mut(),
    ) {
        Err(crate::LetoBackendError::LengthMismatch { left, .. }) => {
            assert_eq!(left, 3, "the rejection names the received length");
        }
        Err(other) => panic!("a length-3 rhs must reject as a length mismatch, got {other}"),
        Ok(()) => panic!("a length-3 rhs must be rejected"),
    }
}

fn diagonal_saddle(velocity: f64, pressure: f64) -> CsrMatrix<f64> {
    csr!(f64, [velocity, pressure], [0usize, 1], [0usize, 1, 2], 2, 2)
}

fn applied(precond: &impl Preconditioner<LetoBackend<f64>>, residual: [f64; 2]) -> [f64; 2] {
    let backend = LetoBackend::<f64>::default();
    let rhs = Array1::from_shape_vec([2], residual.to_vec()).expect("invariant: rhs shape");
    let mut out = Array1::zeros([2]);
    Preconditioner::apply(precond, &backend, rhs.view(), out.view_mut())
        .expect("invariant: shapes agree");
    [out[0], out[1]]
}

#[test]
fn compatibility_physics_matches_the_historical_block_diagonal() {
    let matrix = diagonal_saddle(4.0, 2.0);
    let historical =
        BlockDiagonalPreconditioner::new(&matrix, 1, 1).expect("invariant: block split matches");
    let typed =
        BlockDiagonalPreconditioner::with_physics(&matrix, 1, 1, SaddlePhysics::compatibility())
            .expect("invariant: block split matches");
    let historical_action = applied(&historical, [1.0, 1.0]);
    let typed_action = applied(&typed, [1.0, 1.0]);
    assert_eq!(historical_action[0].to_bits(), typed_action[0].to_bits());
    assert_eq!(historical_action[1].to_bits(), typed_action[1].to_bits());
}

#[test]
fn viscosity_scales_the_pressure_schur_and_not_the_momentum_block() {
    let matrix = diagonal_saddle(4.0, 2.0);
    let viscosity = KinematicViscosity::<f64>::from_unit::<SquareMeterPerSecond>(2.0);
    assert_eq!(viscosity.into_base().to_bits(), 2.0_f64.to_bits());
    let physics = SaddlePhysics {
        kinematic_viscosity: KinematicViscosity::from_unit::<SquareMeterPerSecond>(2.0),
        pressure_mass_scale: aequitas::systems::si::quantities::Dimensionless::from_base(1.0),
    };
    let precond = BlockDiagonalPreconditioner::with_physics(&matrix, 1, 1, physics)
        .expect("invariant: block split matches");
    let [momentum, pressure] = applied(&precond, [1.0, 1.0]);
    assert_eq!(momentum.to_bits(), 0.25_f64.to_bits());
    assert_eq!(pressure.to_bits(), 0.25_f64.to_bits());
}

#[test]
fn block_diagonal_inverse_is_invariant_under_matrix_rescaling() {
    let reference = diagonal_saddle(4.0, 2.0);
    let reference_precond =
        BlockDiagonalPreconditioner::new(&reference, 1, 1).expect("invariant: block split matches");
    let reference_action = applied(&reference_precond, [1.0, 1.0]);
    for scale in [1.0e-20_f64, 1.0e-6, 1.0, 1.0e6, 1.0e20] {
        let matrix = diagonal_saddle(4.0 * scale, 2.0 * scale);
        let precond = BlockDiagonalPreconditioner::new(&matrix, 1, 1)
            .expect("invariant: block split matches");
        let action = applied(&precond, [1.0, 1.0]);
        for (got, want) in action.iter().zip(reference_action) {
            let expected = want / scale;
            let slack = 16.0 * f64::EPSILON * expected.abs();
            assert!(
                (got - expected).abs() <= slack,
                "scale {scale}: {got} vs {expected}"
            );
        }
    }
}

#[test]
fn two_velocity_components_factor_a_planar_split() {
    let matrix = csr!(
        f64,
        [2.0, 3.0, 4.0, 5.0, 6.0],
        [0usize, 1, 2, 3, 4],
        [0usize, 1, 2, 3, 4, 5],
        5,
        5
    );
    assert!(ComponentBlockPreconditioner::new(&matrix, 4, 1).is_err());
    let precond = ComponentBlockPreconditioner::with_velocity_components(
        &matrix,
        4,
        1,
        VelocityComponentCount::new(2),
    )
    .expect("invariant: four velocity unknowns split into two components");
    let backend = LetoBackend::<f64>::default();
    let rhs =
        Array1::from_shape_vec([5], vec![2.0, 3.0, 4.0, 5.0, 6.0]).expect("invariant: rhs shape");
    let mut out = Array1::zeros([5]);
    Preconditioner::apply(&precond, &backend, rhs.view(), out.view_mut())
        .expect("invariant: shapes agree");
    assert_eq!(out[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(out[1].to_bits(), 1.0_f64.to_bits());
}

/// Every velocity touches both pressures, as on any mesh.
#[test]
fn component_blocks_scale_the_pressure_by_the_schur_diagonal() {
    let gradient = [[1.0, -2.0], [2.0, 1.0], [1.0, 1.0], [-1.0, 2.0]];
    let momentum = [4.0, 4.0, 2.0, 2.0];
    let (mut values, mut columns, mut row_ptr) = (Vec::new(), Vec::new(), vec![0_usize]);
    for (row, (diagonal, [first, second])) in momentum.into_iter().zip(gradient).enumerate() {
        values.extend([diagonal, first, second]);
        columns.extend([row, 4, 5]);
        row_ptr.push(values.len());
    }
    for pressure in 0..2 {
        values.extend(gradient.map(|row| row[pressure]));
        columns.extend(0..4);
        row_ptr.push(values.len());
    }
    let matrix = CsrMatrix::<f64>::from_parts(values, columns, row_ptr, 6, 6)
        .expect("invariant: fixture CSR structure is valid");
    let precond = ComponentBlockPreconditioner::with_velocity_components(
        &matrix,
        4,
        2,
        VelocityComponentCount::new(2),
    )
    .expect("a coupled divergence and gradient are the normal case");
    let rhs = Array1::from_shape_vec([6], vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        .expect("invariant: rhs shape");
    let mut out = Array1::zeros([6]);
    Preconditioner::apply(
        &precond,
        &LetoBackend::<f64>::default(),
        rhs.view(),
        out.view_mut(),
    )
    .expect("invariant: shapes agree");
    // -D F^-1 G = [[-2.25, 0.5], [0.5, -3.75]].
    let pressure = [1.0 / -2.25, 1.0 / -3.75];
    for (index, want) in pressure.into_iter().enumerate() {
        assert!((out[4 + index] - want).abs() <= 16.0 * f64::EPSILON);
    }
    for (row, (diagonal, [first, second])) in momentum.into_iter().zip(gradient).enumerate() {
        let want = -(first * pressure[0] + second * pressure[1]) / diagonal;
        assert!((out[row] - want).abs() <= 16.0 * f64::EPSILON, "{row}");
    }
}

/// A pressure row that stores a zero diagonal gets its pivot in that entry.
#[test]
fn a_stored_zero_diagonal_is_replaced_in_place() {
    let matrix = csr!(f64, [2.0, 1.0, 0.0], [0usize, 0, 1], [0usize, 1, 3], 2, 2);
    let stable = super::matrix::stabilize_preconditioner_diagonal(&matrix, 1e-12)
        .expect("a stored zero is no second entry");
    assert_eq!(stable.nnz(), 3);
    assert!(stable.get(1, 1).is_some_and(|value| value > 0.0));
}
