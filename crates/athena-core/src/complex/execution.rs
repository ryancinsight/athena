use eunomia::{FloatElement, NumericElement};

use crate::{SolveError, SolveReport, Termination, residual_noise_floor};

use super::{
    Complex64, ComplexGmresWorkspace, ComplexLinearOperator, ComplexPreconditioner,
    ComplexWorkspaceError, ZERO, finite,
};

/// Scaled sum of squares, preserving both complex components and propagating
/// nonfinite input. Squaring unscaled components would overflow/underflow.
pub(super) fn norm(values: &[Complex64]) -> f64 {
    let mut scale = 0.0;
    let mut sum_squares = 1.0;
    for value in values {
        if !finite(*value) {
            return f64::NAN;
        }
        for magnitude in [value.re.abs(), value.im.abs()] {
            if magnitude > scale {
                let ratio = scale / magnitude;
                sum_squares = 1.0 + sum_squares * ratio * ratio;
                scale = magnitude;
            } else if magnitude > 0.0 {
                let ratio = magnitude / scale;
                sum_squares += ratio * ratio;
            }
        }
    }
    scale * <f64 as NumericElement>::sqrt(sum_squares)
}

// Divide the components themselves: 1/norm may overflow for subnormal norms.
pub(super) fn normalized(value: Complex64, divisor: f64) -> Complex64 {
    Complex64::new(value.re / divisor, value.im / divisor)
}

#[derive(Clone, Copy)]
pub(super) struct Rotation {
    cosine: f64,
    sine: Complex64,
}

impl Rotation {
    pub(super) const IDENTITY: Self = Self {
        cosine: 1.0,
        sine: ZERO,
    };

    /// Unitary complex Givens rotation [c s; -conj(s) c].
    pub(super) fn from_pair(upper: Complex64, lower: Complex64) -> Result<Self, Termination> {
        if !finite(upper) || !finite(lower) {
            return Err(Termination::NonFinite);
        }
        let scale = upper
            .re
            .abs()
            .max(upper.im.abs())
            .max(lower.re.abs())
            .max(lower.im.abs());
        if scale == 0.0 {
            return Ok(Self::IDENTITY);
        }
        let upper_scaled = normalized(upper, scale);
        let lower_scaled = normalized(lower, scale);
        let upper_norm = upper_scaled.norm();
        let lower_norm = lower_scaled.norm();
        if lower_norm == 0.0 {
            return Ok(Self::IDENTITY);
        }
        if upper_norm == 0.0 {
            return Ok(Self {
                cosine: 0.0,
                sine: normalized(lower_scaled.conj(), lower_norm),
            });
        }
        let total = Complex64::new(upper_norm, lower_norm).norm();
        let phase = normalized(upper_scaled, upper_norm);
        Ok(Self {
            cosine: upper_norm / total,
            sine: phase * normalized(lower_scaled.conj(), total),
        })
    }

    pub(super) fn apply(self, upper: Complex64, lower: Complex64) -> (Complex64, Complex64) {
        (
            upper.scale(self.cosine) + self.sine * lower,
            lower.scale(self.cosine) - self.sine.conj() * upper,
        )
    }
}

pub(super) struct Counters {
    initial: f64,
    pub(super) last: f64,
    threshold: f64,
    pub(super) iterations: usize,
    pub(super) operator_applications: usize,
    preconditioner_applications: usize,
}

impl Counters {
    pub(super) const fn new(initial: f64, threshold: f64) -> Self {
        Self {
            initial,
            last: initial,
            threshold,
            iterations: 0,
            operator_applications: 1,
            preconditioner_applications: 0,
        }
    }

    pub(super) const fn report(&self, termination: Termination) -> SolveReport<f64> {
        SolveReport::new(
            termination,
            self.iterations,
            self.operator_applications,
            self.preconditioner_applications,
            self.initial,
            self.last,
            self.threshold,
        )
    }
}

type CycleResult = Result<Result<(usize, bool), Termination>, SolveError<ComplexWorkspaceError>>;

impl ComplexGmresWorkspace {
    pub(super) fn cycle<O: ComplexLinearOperator, P: ComplexPreconditioner>(
        &mut self,
        operator: &O,
        preconditioner: &P,
        limit: usize,
        state: &mut Counters,
    ) -> CycleResult {
        let dimension = self.dimension();
        for column in 0..limit {
            let range = column * dimension..(column + 1) * dimension;
            preconditioner
                .apply(
                    &self.basis[range.clone()],
                    &mut self.directions[range.clone()],
                )
                .map_err(SolveError::Backend)?;
            state.preconditioner_applications += 1;
            if !self.directions[range.clone()].iter().copied().all(finite) {
                return Ok(Err(Termination::NonFinite));
            }
            operator
                .apply(&self.directions[range], &mut self.work)
                .map_err(SolveError::Backend)?;
            state.operator_applications += 1;
            state.iterations += 1;
            let happy = match self.orthogonalize(column) {
                Ok(happy) => happy,
                Err(termination) => return Ok(Err(termination)),
            };
            if let Err(termination) = self.rotate_column(column) {
                return Ok(Err(termination));
            }
            let estimate = self.transformed[column + 1].norm();
            if !estimate.is_finite() {
                return Ok(Err(Termination::NonFinite));
            }
            if happy || estimate <= state.threshold || column + 1 == limit {
                return Ok(Ok((column + 1, happy)));
            }
        }
        // Construction and the remaining positive budget ensure limit > 0.
        Ok(Err(Termination::Breakdown))
    }

    fn orthogonalize(&mut self, column: usize) -> Result<bool, Termination> {
        let incoming_norm = norm(&self.work);
        if !incoming_norm.is_finite() {
            return Err(Termination::NonFinite);
        }
        let dimension = self.dimension();
        let offset = column * (self.width() + 1);
        // Twice-modified Gram–Schmidt. Leto's general dot is bilinear, not
        // Hermitian; conjugation here is part of complex Arnoldi's recurrence.
        for _ in 0..2 {
            for (row, basis) in self
                .basis
                .chunks_exact(dimension)
                .take(column + 1)
                .enumerate()
            {
                let coefficient = basis
                    .iter()
                    .zip(&self.work)
                    .fold(ZERO, |sum, (basis_entry, work_entry)| {
                        sum + basis_entry.conj() * *work_entry
                    });
                if !finite(coefficient) {
                    return Err(Termination::NonFinite);
                }
                self.hessenberg[offset + row] += coefficient;
                for (work_entry, basis_entry) in self.work.iter_mut().zip(basis) {
                    *work_entry -= coefficient * *basis_entry;
                }
            }
        }
        let next = norm(&self.work);
        if !next.is_finite() {
            return Err(Termination::NonFinite);
        }
        self.hessenberg[offset + column + 1] = Complex64::new(next, 0.0);
        // Relative to the input column's magnitude; do not use an absolute
        // cutoff, which would reject a perfectly scaled small system.
        let steps = <f64 as FloatElement>::from_count(column + 1);
        let floor =
            residual_noise_floor(dimension, incoming_norm) * <f64 as NumericElement>::sqrt(steps);
        if next <= floor || column + 1 == dimension {
            return Ok(true);
        }
        for (target, entry) in self.basis[(column + 1) * dimension..(column + 2) * dimension]
            .iter_mut()
            .zip(&self.work)
        {
            *target = normalized(*entry, next);
        }
        Ok(false)
    }

    fn rotate_column(&mut self, column: usize) -> Result<(), Termination> {
        let offset = column * (self.width() + 1);
        for (row, rotation) in self.rotations[..column].iter().enumerate() {
            let (upper, lower) = rotation.apply(
                self.hessenberg[offset + row],
                self.hessenberg[offset + row + 1],
            );
            self.hessenberg[offset + row] = upper;
            self.hessenberg[offset + row + 1] = lower;
        }
        let index = offset + column;
        let rotation = Rotation::from_pair(self.hessenberg[index], self.hessenberg[index + 1])?;
        self.rotations[column] = rotation;
        let (diagonal, _) = rotation.apply(self.hessenberg[index], self.hessenberg[index + 1]);
        if !finite(diagonal) {
            return Err(Termination::NonFinite);
        }
        self.hessenberg[index] = diagonal;
        self.hessenberg[index + 1] = ZERO;
        let (upper, lower) = rotation.apply(self.transformed[column], self.transformed[column + 1]);
        self.transformed[column] = upper;
        self.transformed[column + 1] = lower;
        Ok(())
    }

    pub(super) fn triangular_solve(&mut self, count: usize) -> Result<(), Termination> {
        let stride = self.width() + 1;
        let mut pivot_scale = 0.0_f64;
        for row in 0..count {
            let magnitude = self.hessenberg[row * stride + row].norm();
            if !magnitude.is_finite() {
                return Err(Termination::NonFinite);
            }
            pivot_scale = pivot_scale.max(magnitude);
        }
        let floor = residual_noise_floor(count, pivot_scale);
        for row in (0..count).rev() {
            let diagonal = self.hessenberg[row * stride + row];
            if diagonal.norm() <= floor {
                return super::rank_deficient::solve(
                    &mut self.hessenberg,
                    &mut self.transformed,
                    &mut self.coefficients,
                    &mut self.permutation,
                    stride,
                    count,
                );
            }
            let mut value = self.transformed[row];
            for column in row + 1..count {
                value -= self.hessenberg[column * stride + row] * self.coefficients[column];
            }
            let coefficient = value / diagonal;
            if !finite(coefficient) {
                return Err(Termination::NonFinite);
            }
            self.coefficients[row] = coefficient;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_annihilates_complex_lower_component() {
        let upper = Complex64::new(3.0, -4.0);
        let lower = Complex64::new(-2.0, 5.0);
        let rotation = Rotation::from_pair(upper, lower).expect("finite rotation");
        let (rotated, zero) = rotation.apply(upper, lower);
        assert!(zero.norm() < 1e-14);
        assert!((rotated.norm() - norm(&[upper, lower])).abs() < 1e-14);
    }

    #[test]
    fn norm_preserves_extreme_finite_components() {
        for scale in [1.0e-200, 1.0e200] {
            let actual = norm(&[Complex64::new(3.0 * scale, 4.0 * scale)]);
            assert!((actual / scale - 5.0).abs() < 1e-14);
        }
        assert!(norm(&[Complex64::new(f64::NAN, 1.0)]).is_nan());
    }
}
