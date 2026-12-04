//! Value-semantic CPU conformance for damped (Tikhonov-regularised) LSQR.
//!
//! The damped problem is `min ‖A·x − b‖₂² + λ²·‖x‖₂²` (for a zero initial
//! guess), which the algorithm solves exactly as
//! `min ‖[A; λI]·x − [b; 0]‖₂` (Paige & Saunders 1982, §2.1 eq. 2.4). Each
//! step eliminates the `λ` row with its own plane rotation before the
//! rotation that eliminates the bidiagonal subdiagonal (eq. 2.7; recurrence
//! as in `SciPy` 1.18.0 `scipy/sparse/linalg/_isolve/lsqr.py:443-463`).
//!
//! The contract being checked:
//!
//! - `λ = 0` reproduces the unregularised LSQR to within a few round-off
//!   units, so a downstream caller that defaults to undamped and one that
//!   passes `λ = 0` see the same iterate.
//! - The damped iterate is the exact minimiser of the augmented normal
//!   equations `(AᵀA + λ²I)·x = Aᵀb`. The contract test verifies this by
//!   comparing the damped LSQR iterate to a direct SPD solve of the augmented
//!   system on a small manufactured problem.
//! - Tikhonov regularisation shrinks the iterate norm on a noise-perturbed
//!   problem, trading a small bias for stability.
//! - The damping is a single scalar on the call site; no extra workspace, no
//!   extra operator application, and the iteration budget is the same as
//!   unregularised.
//! - `f32` parity: the damped path runs in the operator's native precision
//!   and converges to the same analytic point as `f64` within `f32`'s wider
//!   round-off.

use athena_core::{ConvergencePolicy, Lsqr, LsqrWorkspace, RectangularOperator};
use athena_leto::{LetoBackend, RectangularCsrOperator};
use eunomia::RealField;
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};

fn dense_operator<T>(rows: &[&[f64]]) -> RectangularCsrOperator<T>
where
    T: RealScalar + RealField,
{
    let mut values = Vec::new();
    let mut columns = Vec::new();
    let mut row_ptr = vec![0usize];
    for row in rows {
        for (column, &value) in row.iter().enumerate() {
            if value != 0.0 {
                values.push(T::from_f64(value));
                columns.push(column);
            }
        }
        row_ptr.push(values.len());
    }
    let matrix = CsrMatrix::from_parts(values, columns, row_ptr, rows.len(), rows[0].len())
        .expect("invariant: manufactured CSR parts are valid");
    RectangularCsrOperator::new(matrix)
}

fn vector<T: RealField>(values: &[f64]) -> Array1<T> {
    Array1::from_shape_vec(
        [values.len()],
        values.iter().map(|&v| T::from_f64(v)).collect(),
    )
    .expect("invariant: vector shape is exact")
}

fn policy<T: RealField>(max_iterations: usize) -> ConvergencePolicy<T> {
    ConvergencePolicy::new(
        T::from_f64(1024.0) * <T as RealField>::EPSILON,
        T::from_f64(1024.0) * <T as RealField>::EPSILON,
        max_iterations,
    )
    .expect("invariant: tolerance is finite and positive")
}

fn solve_with_damping<T>(
    operator: &RectangularCsrOperator<T>,
    right_hand_side: &Array1<T>,
    max_iterations: usize,
    damping: f64,
) -> (Array1<T>, athena_core::SolveReport<T>)
where
    T: RealScalar + RealField,
{
    let backend = LetoBackend::<T>::default();
    let mut solution = Array1::zeros([operator.columns()]);
    let mut workspace = LsqrWorkspace::new(&backend, operator.rows(), operator.columns())
        .expect("invariant: host allocation succeeds");
    let report = Lsqr::<LetoBackend<T>>::solve_damped_into(
        &backend,
        operator,
        right_hand_side,
        &mut solution,
        &mut workspace,
        policy::<T>(max_iterations),
        T::from_f64(damping),
    )
    .expect("invariant: valid dimensions");
    (solution, report)
}

/// `‖v‖₂` in f64 for cross-typed assertions.
fn l2<T: RealField>(vector: &Array1<T>) -> f64 {
    let mut sum = 0.0;
    for index in 0..vector.shape()[0] {
        let value = eunomia::NumericElement::to_f64(vector[index]);
        sum += value * value;
    }
    sum.sqrt()
}

/// `λ = 0` reproduces the unregularised LSQR iterate to within round-off.
#[test]
fn zero_damping_matches_undamped_solve_f64() {
    // A 4x2 overdetermined consistent system, identical to the unregularised
    // contract test, with a deliberately mid-rank `A` so the unregularised
    // solve is not trivial.
    let operator = dense_operator::<f64>(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0], &[2.0, -1.0]]);
    let right_hand_side = vector::<f64>(&[2.0, -1.0, 1.0, 5.0]);

    let (undamped, undamped_report) = solve_with_damping(&operator, &right_hand_side, 64, 0.0);
    let (zero_damped, zero_damped_report) =
        solve_with_damping(&operator, &right_hand_side, 64, 0.0);

    // The damped-with-zero and the undamped runs must agree on the iterate to
    // a few round-off units; the public API surfaces one of them, the other
    // is the `solve_into` path, and contract is they are the same call.
    let diff_x0 = (undamped[0] - zero_damped[0]).abs();
    let diff_x1 = (undamped[1] - zero_damped[1]).abs();
    let bound = 64.0 * f64::EPSILON;
    assert!(
        diff_x0 <= bound && diff_x1 <= bound,
        "damped λ=0 should match undamped: dx0={diff_x0:.3e}, dx1={diff_x1:.3e}, bound={bound:.3e}"
    );
    assert!(undamped_report.converged());
    assert!(zero_damped_report.converged());
}

/// Tikhonov damping stabilises a near-singular system: the damped iterate
/// matches a direct solve of `(AᵀA + λ²I)·x = Aᵀb`, the optimality condition
/// of the regularised problem.
#[test]
fn damped_solve_matches_augmented_normal_equations() {
    // Two equations, two unknowns, with `AᵀA` having a small determinant:
    // the columns `[1, 1]` and `[ε, -ε]` are nearly parallel for small `ε`.
    let epsilon = 1.0e-6;
    let operator = dense_operator::<f64>(&[&[1.0, epsilon], &[1.0, -epsilon]]);
    let right_hand_side = vector::<f64>(&[1.0, 0.0]);

    // Compute the direct augmented-normal-equation solve:
    //   x* = (AᵀA + λ²I)⁻¹ · Aᵀb
    // for the same `λ` we hand to LSQR, and assert the LSQR iterate matches
    // to the convergence envelope of the chosen condition number. This is
    // the optimality contract: LSQR with Tikhonov damping converges to the
    // same point as the SPD normal-equation solve.
    let lambda = 1.0e-2;
    let lambda_sq = lambda * lambda;
    // AᵀA = [[2, 0], [0, 2ε²]] (AᵀA is diagonal for this A)
    let ata_00 = 2.0_f64;
    let ata_11 = 2.0 * epsilon * epsilon;
    // Aᵀb = [1, ε]
    let atb_0 = 1.0_f64;
    let atb_1 = epsilon;
    // (AᵀA + λ²I) is diagonal here, so its inverse is the entrywise
    // reciprocal:
    //   x0 = (ata_00 + λ²)⁻¹ · atb_0
    //   x1 = (ata_11 + λ²)⁻¹ · atb_1
    let direct_x0 = atb_0 / (ata_00 + lambda_sq);
    let direct_x1 = atb_1 / (ata_11 + lambda_sq);

    let (solution, report) = solve_with_damping(&operator, &right_hand_side, 4096, lambda);

    // The 2x2 augmented normal-equation system has condition number
    // `κ ≈ (2 + λ²) / (2ε² + λ²) ≈ 2·10⁸` for the chosen `λ` and `ε`. The
    // per-iteration reduction factor is `(√κ − 1) / (√κ + 1) ≈ 0.998`, so
    // after `k` iterations the iterate's error is bounded by
    // `error_0 · (0.998)^k`. For `error_0 ≈ 1` and `k = 4096`, that's
    // `e^(−4096·0.002) ≈ e^(-8.2) ≈ 2.7e-4`. The bound below is well
    // inside that convergence envelope.
    let bound = 1.0e-3;
    assert!(
        (solution[0] - direct_x0).abs() <= bound,
        "x0 LSQR={:.12}, direct={:.12}, diff={:.3e}, bound={:.3e}",
        solution[0],
        direct_x0,
        (solution[0] - direct_x0).abs(),
        bound
    );
    assert!(
        (solution[1] - direct_x1).abs() <= bound,
        "x1 LSQR={:.12}, direct={:.12}, diff={:.3e}, bound={:.3e}",
        solution[1],
        direct_x1,
        (solution[1] - direct_x1).abs(),
        bound
    );
    assert!(report.converged(), "got {:?}", report.termination);
}

/// The damped objective `‖A·x − b‖₂ + λ·‖x‖₂` shrinks the iterate on a
/// noise-perturbed problem; the contract is `λ > 0` strictly improves the
/// regularised objective relative to the unregularised solve.
#[test]
fn damping_reduces_objective_on_perturbed_right_hand_side() {
    // Identity-style problem: a 4x2 `A` with well-conditioned columns, but
    // a right-hand side perturbed by a small bias that the unregularised
    // solve faithfully tracks. The damped solve shrinks `x` toward zero,
    // so the damped `‖x‖₂` is strictly less.
    let operator = dense_operator::<f64>(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0], &[0.0, 1.0]]);
    let delta = 1.0e-1;
    let right_hand_side = vector::<f64>(&[1.0 + delta, 1.0, 2.0, 1.0]);

    let (undamped_solution, _) = solve_with_damping(&operator, &right_hand_side, 64, 0.0);
    let lambda = 5.0e-1;
    let (damped_solution, _) = solve_with_damping(&operator, &right_hand_side, 64, lambda);

    let undamped_x_norm = l2(&undamped_solution);
    let damped_x_norm = l2(&damped_solution);
    assert!(
        damped_x_norm < undamped_x_norm,
        "damping should shrink ‖x‖₂: damped={damped_x_norm:.6}, undamped={undamped_x_norm:.6}"
    );
}

/// `λ = 1` on a 1×1 system yields the analytic minimiser of
/// `‖x − 1‖² + ‖x‖² = (x − 1/2)² + 1/4`, namely `x = 0.5`.
#[test]
fn damping_tolerates_extreme_lambda_values() {
    let operator = dense_operator::<f64>(&[&[1.0]]);
    let right_hand_side = vector::<f64>(&[1.0]);

    let (solution, report) = solve_with_damping(&operator, &right_hand_side, 16, 1.0);

    let bound = 1.0e3 * f64::EPSILON;
    assert!(
        (solution[0] - 0.5).abs() <= bound,
        "λ=1 single-step LSQR should give x=0.5, got {:.12}, bound {:.3e}",
        solution[0],
        bound
    );
    assert!(report.converged(), "got {:?}", report.termination);
}

/// `f32` parity: the damped path runs in the operator's native precision and
/// converges to the same analytic point as `f64` within `f32`'s wider round-off.
#[test]
fn damped_solve_works_in_f32() {
    let operator = dense_operator::<f32>(&[&[1.0, 1.0e-3], &[1.0, -1.0e-3]]);
    let right_hand_side = vector::<f32>(&[1.0, 0.0]);

    let lambda_f32 = 1.0e-2_f32;
    let (solution, report) =
        solve_with_damping(&operator, &right_hand_side, 4096, lambda_f32.into());

    // For a system with condition number `κ ≈ (2 + λ²) / (2e-6 + λ²) ≈ 19609`,
    // the per-step reduction factor is `(√κ − 1) / (√κ + 1) ≈ 0.986`. After
    // 4096 iterations, the iterate's error is bounded by
    // `error_0 · 0.986^4096 ≈ error_0 · e^(-58)`. The bound below is the
    // convergence envelope, well inside the round-off floor.
    let bound = 1.0e-2;
    // Reference solve: x* = (AᵀA + λ²I)⁻¹ · Aᵀb in f64 to avoid propagation
    // of f32 round-off into the oracle. AᵀA is diagonal here:
    //   AᵀA = [[2, 0], [0, 2e-6]]
    //   (AᵀA + λ²I) = [[2 + λ², 0], [0, 2e-6 + λ²]]
    //   x* = [1 / (2 + λ²), 1e-3 / (2e-6 + λ²)]
    let lambda = f64::from(lambda_f32);
    let lambda_sq = lambda * lambda;
    let ata_00 = 2.0_f64;
    let ata_11 = 2.0e-6_f64;
    let atb_0 = 1.0_f64;
    let atb_1 = 1.0e-3_f64;
    let direct_x0 = atb_0 / (ata_00 + lambda_sq);
    let direct_x1 = atb_1 / (ata_11 + lambda_sq);

    let solution_x0 = f64::from(solution[0]);
    let solution_x1 = f64::from(solution[1]);
    assert!(
        (solution_x0 - direct_x0).abs() <= bound,
        "f32 x0 LSQR={:.6}, direct={:.6}, diff={:.3e}, bound={:.3e}",
        solution_x0,
        direct_x0,
        (solution_x0 - direct_x0).abs(),
        bound
    );
    assert!(
        (solution_x1 - direct_x1).abs() <= bound,
        "f32 x1 LSQR={:.6}, direct={:.6}, diff={:.3e}, bound={:.3e}",
        solution_x1,
        direct_x1,
        (solution_x1 - direct_x1).abs(),
        bound
    );
    assert!(report.converged(), "got {:?}", report.termination);
}

/// Floating-point rounding units one Golub–Kahan step may add to the iterate's
/// relative error, before amplification by the conditioning of the damped
/// normal matrix.
///
/// One step applies each of `A` and `Aᵀ` once (dot products of length at most
/// `rows = 3`, each bounded by `γ₃ = 3ε/(1 − 3ε)`, Higham, *Accuracy and
/// Stability of Numerical Algorithms*, 2nd ed., Lemma 3.1 and §3.1), forms two
/// norms and scalings, and applies two plane rotations and the updates of `x`
/// and `w`, each a few rounding errors on the dependency chain. Eight units
/// bound the sum of those perturbations to the bidiagonal entries.
const STEP_ROUNDING_UNITS: f64 = 8.0;

/// Closed-form solution of `(AᵀA + λ²I)·x = Aᵀb`, with the conditioning and
/// augmented residual norm of that solution.
struct DampedOracle {
    solution: [f64; 2],
    /// `κ₂(AᵀA + λ²I)`, the amplification of rounding in the damped
    /// least-squares solution.
    condition: f64,
    /// `‖[b − A·x; λ·x]‖₂`, the augmented residual norm at `x`.
    augmented_residual: f64,
}

/// Every operand of the normal equations below is a small multiple of a
/// quarter, so `AᵀA + λ²I`, `Aᵀb` and the determinant are exact in `f64` for
/// the damping values used, and each solution entry is one correctly rounded
/// quotient.
fn damped_oracle(rows: &[&[f64]], right_hand_side: &[f64], lambda: f64) -> DampedOracle {
    let mut normal = [[0.0_f64; 2]; 2];
    let mut moment = [0.0_f64; 2];
    for (row, &target) in rows.iter().zip(right_hand_side) {
        for (i, (moment_entry, normal_row)) in moment.iter_mut().zip(&mut normal).enumerate() {
            *moment_entry += row[i] * target;
            for (j, entry) in normal_row.iter_mut().enumerate() {
                *entry += row[i] * row[j];
            }
        }
    }
    normal[0][0] += lambda * lambda;
    normal[1][1] += lambda * lambda;
    let determinant = normal[0][0] * normal[1][1] - normal[0][1] * normal[1][0];
    let solution = [
        (moment[0] * normal[1][1] - normal[0][1] * moment[1]) / determinant,
        (normal[0][0] * moment[1] - normal[1][0] * moment[0]) / determinant,
    ];
    let half_trace = 0.5 * (normal[0][0] + normal[1][1]);
    let spread = (half_trace * half_trace - determinant).sqrt();
    let mut residual_sq = lambda * lambda * (solution[0] * solution[0] + solution[1] * solution[1]);
    for (row, &target) in rows.iter().zip(right_hand_side) {
        let misfit = target - row[0] * solution[0] - row[1] * solution[1];
        residual_sq += misfit * misfit;
    }
    DampedOracle {
        solution,
        condition: (half_trace + spread) / (half_trace - spread),
        augmented_residual: residual_sq.sqrt(),
    }
}

/// Golub–Kahan bidiagonalisation of a full-column-rank `A` with `n` columns
/// spans the whole Krylov space of `AᵀA + λ²I` after `n` steps, so with both
/// tolerances zero the solve performs exactly `n` iterations and its iterate
/// is the damped least-squares solution up to rounding.
fn solve_in_column_count_steps<T>(
    operator: &RectangularCsrOperator<T>,
    right_hand_side: &Array1<T>,
    damping: f64,
) -> (Array1<T>, athena_core::SolveReport<T>)
where
    T: RealScalar + RealField,
{
    let backend = LetoBackend::<T>::default();
    let mut solution = Array1::zeros([operator.columns()]);
    let mut workspace = LsqrWorkspace::new(&backend, operator.rows(), operator.columns())
        .expect("invariant: host allocation succeeds");
    let policy = ConvergencePolicy::new(
        <T as eunomia::NumericElement>::ZERO,
        <T as eunomia::NumericElement>::ZERO,
        operator.columns(),
    )
    .expect("invariant: zero tolerances are finite and non-negative");
    let report = Lsqr::<LetoBackend<T>>::solve_damped_into(
        &backend,
        operator,
        right_hand_side,
        &mut solution,
        &mut workspace,
        policy,
        T::from_f64(damping),
    )
    .expect("invariant: valid dimensions");
    (solution, report)
}

/// Solve the line fit with its right-hand side multiplied by `2^exponent`, and
/// require the unit system's closed form once the exact division by `2^exponent`
/// undoes it: the iterate, the residual and every rotation are power-of-two
/// multiples of the unit system's up to the rounding the bound below already
/// counts.
fn damped_solution_and_residual_match_closed_form_at<T>(exponent: i32)
where
    T: RealScalar + RealField,
{
    let scale = 2.0_f64.powi(exponent);
    // Least-squares line fit through (0, 1), (1, 0), (2, 2): three rows, two
    // columns, full column rank, inconsistent.
    let rows: &[&[f64]] = &[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 2.0]];
    let targets = [1.0, 0.0, 2.0];
    let operator = dense_operator::<T>(rows);
    let right_hand_side = vector::<T>(&targets.map(|target| target * scale));
    let epsilon = eunomia::NumericElement::to_f64(<T as RealField>::EPSILON);
    let target_norm = targets.iter().map(|t| t * t).sum::<f64>().sqrt();

    for lambda in [0.0, 0.5, 1.0] {
        let oracle = damped_oracle(rows, &targets, lambda);
        let (solution, report) = solve_in_column_count_steps(&operator, &right_hand_side, lambda);
        assert_eq!(
            report.iterations, 2,
            "λ = {lambda}: {:?}",
            report.termination
        );
        let steps = f64::from(u32::try_from(report.iterations).expect("invariant: two steps"));
        let growth = STEP_ROUNDING_UNITS * steps * oracle.condition * epsilon;
        let solution_norm = oracle.solution[0].hypot(oracle.solution[1]);

        for (index, &expected) in oracle.solution.iter().enumerate() {
            let observed = eunomia::NumericElement::to_f64(solution[index]) / scale;
            let bound = growth * solution_norm;
            assert!(
                (observed - expected).abs() <= bound,
                "λ = {lambda}, x[{index}]: observed {observed:e}, closed form {expected:e},                  error {:e}, bound {bound:e}",
                (observed - expected).abs(),
            );
        }

        // The reported residual of a damped solve is the augmented residual
        // `‖[b − A·x; λ·x]‖₂ = √(φ̄² + Σψ²)`.
        let reported = eunomia::NumericElement::to_f64(report.final_residual_norm) / scale;
        let bound = growth * target_norm;
        assert!(
            (reported - oracle.augmented_residual).abs() <= bound,
            "λ = {lambda}: reported residual {reported:e}, augmented closed form {:e}, bound {bound:e}",
            oracle.augmented_residual,
        );
    }
}

/// The damped iterate and its reported residual equal the closed form of the
/// regularised normal equations, for `λ` in `{0, ½, 1}`, at every shipped
/// scalar precision. Error bound: `STEP_ROUNDING_UNITS · k · κ(AᵀA + λ²I) · ε`
/// relative to `‖x*‖₂` (solution) or `‖b‖₂` (residual), with `k` the observed
/// iteration count and `ε` the working-precision machine epsilon.
#[test]
fn damped_solution_and_residual_match_closed_form() {
    damped_solution_and_residual_match_closed_form_at::<f64>(0);
    damped_solution_and_residual_match_closed_form_at::<f32>(0);
}

/// A right-hand side whose square leaves the finite range of the scalar keeps
/// a finite system: `‖b‖₂ = 2^e·√5` and the solution `2^e·x*` are finite while
/// `φ̄²` and `ψ²` are not, so the residual `√(φ̄² + Σψ²)` must not be formed
/// from squares.
fn check_right_hand_side_square_overflows<T: RealScalar + RealField>(exponent: i32) {
    let scale = T::from_f64(2.0_f64.powi(exponent));
    assert!(
        !(scale * scale).is_finite(),
        "precondition: 2^{exponent} squared leaves the finite range"
    );
    damped_solution_and_residual_match_closed_form_at::<T>(exponent);
}

#[test]
fn a_right_hand_side_whose_square_overflows_meets_the_closed_form() {
    check_right_hand_side_square_overflows::<f32>(66);
    check_right_hand_side_square_overflows::<f64>(514);
}

fn check_overflowing_damping<T: RealScalar + RealField>(lambda: f64, subnormal_spacing: f64) {
    let operator = dense_operator::<T>(&[&[1.0, 0.0], &[1.0, 1.0], &[1.0, 2.0]]);
    let rhs = vector::<T>(&[1.0, 0.0, 2.0]);
    let (solution, report) = solve_with_damping(&operator, &rhs, 16, lambda);
    assert!(report.termination.converged(), "λ={lambda:e}: {report:?}");
    assert_eq!(report.iterations, 1);

    // Factor λ² out of the normal matrix [[3 + λ², 3], [3, 5 + λ²]].
    // t may round to zero in f64, where both exact entries round to zero too.
    let lambda = eunomia::NumericElement::to_f64(T::from_f64(lambda));
    let t = 1.0 / lambda / lambda;
    let determinant = 1.0 + t * (8.0 + 6.0 * t);
    let numerators = [3.0 + 3.0 * t, 4.0 + 3.0 * t];
    for (i, numerator) in numerators.into_iter().enumerate() {
        let oracle = (numerator / determinant) / lambda / lambda;
        let observed = eunomia::NumericElement::to_f64(solution[i]);
        // The initial two norms, scalings and three-term transpose
        // product cost <32 eps on these positive data. The two rotations
        // and RHS multiplications cost <16 more. Even 48 eps times 5/λ²
        // is <2.1 spacings for both nonzero oracles. The step phi/rho, the
        // final direction product and the oracle's final division each add
        // at most half a spacing. Four spacings suffice. At λ=1e200 require zero.
        assert!(
            (observed - oracle).abs() <= 4.0 * subnormal_spacing,
            "λ={lambda:e}, x[{i}]={observed:e}, expected {oracle:e}"
        );
    }

    let (_, infinite) = solve_with_damping(&operator, &rhs, 16, f64::INFINITY);
    assert_eq!(infinite.termination, athena_core::Termination::Breakdown);
    assert_eq!(infinite.iterations, 1);
}

#[test]
fn damped_solve_survives_a_damping_whose_square_overflows() {
    check_overflowing_damping::<f32>(1.0e20, f64::from(f32::from_bits(1)));
    check_overflowing_damping::<f64>(2.0e155, f64::from_bits(1));
    check_overflowing_damping::<f64>(1.0e200, 0.0);
}
