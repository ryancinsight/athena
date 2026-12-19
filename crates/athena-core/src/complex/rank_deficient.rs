//! Complex counterpart of the real GMRES reduced-factor CPQR recovery.
//! Numerical rank truncation yields a basic least-squares correction, not
//! a minimum-norm solution or a certificate of exact rank.

use crate::{Termination, residual_noise_floor};

use super::execution::{Rotation, norm};
use super::{Complex64, ZERO, finite};

struct Factor<'a> {
    entries: &'a mut [Complex64],
    rhs: &'a mut [Complex64],
    stride: usize,
    count: usize,
}

impl Factor<'_> {
    fn index(&self, row: usize, column: usize) -> usize {
        column * self.stride + row
    }

    fn pivot(&self, step: usize) -> Result<(usize, f64), Termination> {
        let mut pivot = step;
        let mut maximum = 0.0;
        for column in step..self.count {
            let start = self.index(step, column);
            let end = self.index(self.count, column);
            let magnitude = norm(&self.entries[start..end]);
            if !magnitude.is_finite() {
                return Err(Termination::NonFinite);
            }
            if magnitude > maximum {
                maximum = magnitude;
                pivot = column;
            }
        }
        Ok((pivot, maximum))
    }

    fn swap_columns(&mut self, first: usize, second: usize) {
        for row in 0..self.count {
            let left = self.index(row, first);
            let right = self.index(row, second);
            self.entries.swap(left, right);
        }
    }

    fn eliminate(&mut self, step: usize, row: usize) -> Result<(), Termination> {
        let lower_index = self.index(row, step);
        if self.entries[lower_index] == ZERO {
            return Ok(());
        }
        let rotation = Rotation::from_pair(
            self.entries[self.index(step, step)],
            self.entries[lower_index],
        )?;
        for column in step..self.count {
            let upper_index = self.index(step, column);
            let lower_index = self.index(row, column);
            let (upper, lower) =
                rotation.apply(self.entries[upper_index], self.entries[lower_index]);
            if !finite(upper) || !finite(lower) {
                return Err(Termination::NonFinite);
            }
            self.entries[upper_index] = upper;
            self.entries[lower_index] = lower;
        }
        self.entries[lower_index] = ZERO;
        let (upper, lower) = rotation.apply(self.rhs[step], self.rhs[row]);
        if !finite(upper) || !finite(lower) {
            return Err(Termination::NonFinite);
        }
        self.rhs[step] = upper;
        self.rhs[row] = lower;
        Ok(())
    }
}

#[cold]
pub(super) fn solve(
    entries: &mut [Complex64],
    rhs: &mut [Complex64],
    coefficients: &mut [Complex64],
    permutation: &mut [usize],
    stride: usize,
    count: usize,
) -> Result<(), Termination> {
    if !rhs[..count].iter().copied().all(finite) {
        return Err(Termination::NonFinite);
    }
    for (index, slot) in permutation[..count].iter_mut().enumerate() {
        *slot = index;
    }
    let mut factor = Factor {
        entries,
        rhs,
        stride,
        count,
    };
    let mut rank = 0;
    let mut floor = 0.0;
    for step in 0..count {
        let (pivot, magnitude) = factor.pivot(step)?;
        if step == 0 {
            floor = residual_noise_floor(count, magnitude);
        }
        if magnitude <= floor {
            break;
        }
        factor.swap_columns(step, pivot);
        permutation.swap(step, pivot);
        for row in step + 1..count {
            factor.eliminate(step, row)?;
        }
        rank += 1;
    }
    coefficients[..count].fill(ZERO);
    for row in (0..rank).rev() {
        let mut value = factor.rhs[row];
        for column in row + 1..rank {
            value -= factor.entries[factor.index(row, column)] * coefficients[permutation[column]];
        }
        let result = value / factor.entries[factor.index(row, row)];
        if !finite(result) {
            return Err(Termination::NonFinite);
        }
        coefficients[permutation[row]] = result;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_column_pivoting_recovers_a_coupled_rank_one_factor() {
        // R = [[0, 1+i], [0, 0]], g = [2, 3i]. A leading-prefix
        // fallback loses the full first-row minimization.
        let mut entries = [ZERO, ZERO, ZERO, Complex64::new(1.0, 1.0), ZERO, ZERO];
        let mut rhs = [Complex64::new(2.0, 0.0), Complex64::new(0.0, 3.0), ZERO];
        let mut coefficients = [ZERO; 2];
        let mut permutation = [0; 2];
        solve(
            &mut entries,
            &mut rhs,
            &mut coefficients,
            &mut permutation,
            3,
            2,
        )
        .expect("rank-one reduced solve");
        assert_eq!(coefficients[0], ZERO);
        assert!((coefficients[1] - Complex64::new(1.0, -1.0)).norm() <= 1e-15);
    }
}
