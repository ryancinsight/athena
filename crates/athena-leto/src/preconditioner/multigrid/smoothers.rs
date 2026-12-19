//! Multigrid smoothers for AMG preconditioning.
//!
//! Each smoother is a sweep kernel over a CSR system: it damps the
//! high-frequency residual components the coarse-grid correction cannot see.
//! All five dispatch exhaustively from the level's [`Smoother`](super::level::Smoother)
//! enum. Jacobi snapshots the previous iterate and Chebyshev recomputes
//! the residual. Each smoother serves both owned and borrowed operands.

use super::vector::Vector;
use crate::preconditioner::scale::{diagonal_threshold, multigrid_diagonal_tolerance};
use aequitas::systems::si::quantities::Dimensionless;
use eunomia::{FloatElement, NumericElement, RealField};
use leto::Array1;
use leto_ops::{CsrMatrix, RealScalar};
use std::ops::{Index, IndexMut};

fn multigrid_absence<T>(matrix: &CsrMatrix<T>) -> T
where
    T: RealField + Copy + RealScalar,
{
    diagonal_threshold(matrix, multigrid_diagonal_tolerance())
}

/// Dimensionless fraction of the diagonal scale used as a Gershgorin floor.
///
/// At unit diagonal scale the historical absolute floors are `0.1` (lower)
/// and `1` (upper fallback).
fn chebyshev_lower_floor_ratio<T: FloatElement>() -> Dimensionless<T> {
    Dimensionless::from_base(<T as FloatElement>::from_f64(0.1))
}

fn chebyshev_upper_fallback_ratio<T: FloatElement>() -> Dimensionless<T> {
    Dimensionless::from_base(<T as FloatElement>::from_f64(1.0))
}

/// Half-width, as a fraction of the larger spectral bound, below which the
/// Chebyshev recurrence treats the interval as a point. The historical
/// absolute cutoff was `1e-10` at unit spectral scale.
fn chebyshev_degenerate_width_ratio<T: FloatElement>() -> Dimensionless<T> {
    Dimensionless::from_base(<T as FloatElement>::from_f64(1.0e-10))
}

fn ratio_on_scale<T: RealField + Copy>(ratio: Dimensionless<T>, scale: T) -> T {
    if scale > <T as NumericElement>::ZERO {
        *ratio.as_base() * scale
    } else {
        *ratio.as_base()
    }
}

fn residual<T>(
    matrix: &CsrMatrix<T>,
    b: &(impl Index<usize, Output = T> + ?Sized),
    x: &(impl Vector<T> + ?Sized),
) -> Vec<T>
where
    T: RealField + Copy + RealScalar,
{
    let mut out = vec![<T as NumericElement>::ZERO; matrix.nrows()];
    super::vector::sparse_apply_into(matrix, x, &mut out)
        .expect("invariant: smoother SpMV dimensions are valid");
    for (index, value) in out.iter_mut().enumerate() {
        *value = b[index] - *value;
    }
    out
}

/// Gauss-Seidel smoother
#[derive(Debug, Clone)]
pub struct GaussSeidelSmoother<T: RealField + Copy> {
    relaxation_factor: T,
}

impl<T: RealField + Copy> GaussSeidelSmoother<T> {
    /// Create a new Gauss-Seidel smoother
    pub fn new(relaxation_factor: T) -> Self {
        Self { relaxation_factor }
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> GaussSeidelSmoother<T> {
    /// Apply the smoother to the system `Ax = b` for `iterations` sweeps.
    pub fn apply(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut Array1<T>,
        b: &Array1<T>,
        iterations: usize,
    ) {
        self.sweep(matrix, x, b, iterations);
    }

    pub(super) fn sweep(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        self.sweep_ordered(matrix, x, b, iterations, false);
    }

    pub(super) fn sweep_backward(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        self.sweep_ordered(matrix, x, b, iterations, true);
    }

    fn sweep_ordered(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
        backward: bool,
    ) {
        let absence = multigrid_absence(matrix);
        let offsets = matrix.row_ptr();
        let indices = matrix.col_indices();
        let values = matrix.values();

        for _ in 0..iterations {
            for row in 0..matrix.nrows() {
                let i = if backward {
                    matrix.nrows() - 1 - row
                } else {
                    row
                };
                let mut sum = <T as NumericElement>::ZERO;
                let mut diag = <T as NumericElement>::ZERO;

                for k in offsets[i]..offsets[i + 1] {
                    let j = indices[k];
                    let val = values[k];
                    if i == j {
                        diag = val;
                    } else {
                        sum += val * x[j];
                    }
                }

                if NumericElement::abs(diag) > absence {
                    let new_value = (b[i] - sum) / diag;
                    x[i] = x[i] + self.relaxation_factor * (new_value - x[i]);
                }
            }
        }
    }
}

/// Symmetric Gauss-Seidel smoother
#[derive(Debug, Clone)]
pub struct SymmetricGaussSeidelSmoother<T: RealField + Copy> {
    relaxation_factor: T,
}

impl<T: RealField + Copy> SymmetricGaussSeidelSmoother<T> {
    /// Create a new symmetric Gauss-Seidel smoother
    pub fn new(relaxation_factor: T) -> Self {
        Self { relaxation_factor }
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> SymmetricGaussSeidelSmoother<T> {
    /// Apply the smoother to the system `Ax = b` for `iterations` sweeps.
    pub fn apply(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut Array1<T>,
        b: &Array1<T>,
        iterations: usize,
    ) {
        self.sweep(matrix, x, b, iterations);
    }

    pub(super) fn sweep(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        let offsets = matrix.row_ptr();
        let indices = matrix.col_indices();
        let values = matrix.values();

        // Forward sweep
        let gs_forward = GaussSeidelSmoother::new(self.relaxation_factor);
        gs_forward.sweep(matrix, x, b, iterations);

        let absence = multigrid_absence(matrix);
        // Backward sweep
        for _ in 0..iterations {
            for i in (0..matrix.nrows()).rev() {
                let mut sum = <T as NumericElement>::ZERO;
                let mut diag = <T as NumericElement>::ZERO;

                for k in offsets[i]..offsets[i + 1] {
                    let j = indices[k];
                    let val = values[k];
                    if i == j {
                        diag = val;
                    } else {
                        sum += val * x[j];
                    }
                }

                if NumericElement::abs(diag) > absence {
                    let new_value = (b[i] - sum) / diag;
                    x[i] = x[i] + self.relaxation_factor * (new_value - x[i]);
                }
            }
        }
    }
}

/// Jacobi smoother
#[derive(Debug, Clone)]
pub struct JacobiSmoother<T: RealField + Copy> {
    relaxation_factor: T,
}

impl<T: RealField + Copy> JacobiSmoother<T> {
    /// Create a new Jacobi smoother
    pub fn new(relaxation_factor: T) -> Self {
        Self { relaxation_factor }
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> JacobiSmoother<T> {
    /// Apply the smoother to the system `Ax = b` for `iterations` sweeps.
    pub fn apply(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut Array1<T>,
        b: &Array1<T>,
        iterations: usize,
    ) {
        self.sweep(matrix, x, b, iterations);
    }

    pub(super) fn sweep(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        let offsets = matrix.row_ptr();
        let indices = matrix.col_indices();
        let values = matrix.values();

        let absence = multigrid_absence(matrix);
        let mut x_old = vec![<T as NumericElement>::ZERO; x.len()];

        for _ in 0..iterations {
            x.copy_into(&mut x_old);

            for i in 0..matrix.nrows() {
                let mut sum = <T as NumericElement>::ZERO;
                let mut diag = <T as NumericElement>::ZERO;

                for k in offsets[i]..offsets[i + 1] {
                    let j = indices[k];
                    let val = values[k];
                    if i == j {
                        diag = val;
                    } else {
                        sum += val * x_old[j];
                    }
                }

                if NumericElement::abs(diag) > absence {
                    let new_value = (b[i] - sum) / diag;
                    x[i] = x_old[i] + self.relaxation_factor * (new_value - x_old[i]);
                }
            }
        }
    }
}

/// SOR (Successive Over-Relaxation) smoother
#[derive(Debug, Clone)]
pub struct SORSmoother<T: RealField + Copy> {
    relaxation_factor: T,
}

impl<T: RealField + Copy> SORSmoother<T> {
    /// Create a new SOR smoother
    pub fn new(relaxation_factor: T) -> Self {
        Self { relaxation_factor }
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> SORSmoother<T> {
    /// Apply the smoother to the system `Ax = b` for `iterations` sweeps.
    pub fn apply(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut Array1<T>,
        b: &Array1<T>,
        iterations: usize,
    ) {
        self.sweep(matrix, x, b, iterations);
    }

    pub(super) fn sweep(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        GaussSeidelSmoother::new(self.relaxation_factor).sweep(matrix, x, b, iterations);
    }

    pub(super) fn sweep_backward(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        GaussSeidelSmoother::new(self.relaxation_factor)
            .sweep_backward(matrix, x, b, iterations);
    }
}

/// Chebyshev polynomial smoother for high-frequency error components
#[derive(Debug, Clone)]
pub struct ChebyshevSmoother<T: RealField + Copy> {
    eigenvalues_min: T,
    eigenvalues_max: T,
    degree: usize,
}

impl<T: RealField + Copy + FloatElement + RealScalar> ChebyshevSmoother<T> {
    /// Create a new Chebyshev smoother
    pub fn new(eigenvalues_min: T, eigenvalues_max: T, degree: usize) -> Self {
        Self {
            eigenvalues_min,
            eigenvalues_max,
            degree,
        }
    }

    /// Estimate eigenvalue bounds using Gershgorin circle theorem.
    ///
    /// The lower floor and the upper fallback are dimensionless fractions of
    /// the maximum absolute diagonal. An empty matrix has no diagonal scale;
    /// it keeps the historical sentinel `(1e6, 1)`.
    #[must_use]
    pub fn estimate_eigenvalues(matrix: &CsrMatrix<T>) -> (T, T) {
        if matrix.nrows() == 0 {
            return (
                <T as FloatElement>::from_f64(1.0e6),
                <T as FloatElement>::from_f64(1.0),
            );
        }
        let diagonal_scale = crate::preconditioner::scale::csr_matrix_scale(matrix).max_abs();
        let lower_floor = ratio_on_scale(chebyshev_lower_floor_ratio(), diagonal_scale);
        let upper_fallback = ratio_on_scale(chebyshev_upper_fallback_ratio(), diagonal_scale);
        let mut min_eigen: Option<T> = None;
        let mut max_eigen = <T as NumericElement>::ZERO;

        let offsets = matrix.row_ptr();
        let indices = matrix.col_indices();
        let values = matrix.values();

        for i in 0..matrix.nrows().min(100) {
            let mut row_sum = <T as NumericElement>::ZERO;
            let mut diag = <T as NumericElement>::ZERO;

            for k in offsets[i]..offsets[i + 1] {
                let j = indices[k];
                let val = NumericElement::abs(values[k]);
                if i == j {
                    diag = val;
                } else {
                    row_sum += val;
                }
            }

            // Gershgorin discs: [diag - sum, diag + sum]. A non-positive
            // lower edge is replaced by the scale-relative floor.
            let lower = if diag > row_sum {
                diag - row_sum
            } else {
                lower_floor
            };
            let upper = diag + row_sum;

            min_eigen = Some(match min_eigen {
                Some(current) => current.min_scalar(lower),
                None => lower,
            });
            max_eigen = max_eigen.max_scalar(upper);
        }

        (
            min_eigen.unwrap_or(lower_floor).max_scalar(lower_floor),
            max_eigen.max_scalar(upper_fallback),
        )
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> ChebyshevSmoother<T> {
    /// Apply the smoother to the system `Ax = b` for `iterations` sweeps.
    pub fn apply(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut Array1<T>,
        b: &Array1<T>,
        iterations: usize,
    ) {
        self.sweep(matrix, x, b, iterations);
    }

    pub(super) fn sweep(
        &self,
        matrix: &CsrMatrix<T>,
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        b: &(impl Index<usize, Output = T> + ?Sized),
        iterations: usize,
    ) {
        let absence = multigrid_absence(matrix);
        let theta =
            (self.eigenvalues_max + self.eigenvalues_min) / <T as FloatElement>::from_f64(2.0);
        let delta =
            (self.eigenvalues_max - self.eigenvalues_min) / <T as FloatElement>::from_f64(2.0);
        let spectral_scale = NumericElement::abs(self.eigenvalues_max)
            .max_scalar(NumericElement::abs(self.eigenvalues_min));
        let degenerate = ratio_on_scale(chebyshev_degenerate_width_ratio(), spectral_scale);
        let sigma = if NumericElement::abs(delta) < degenerate {
            <T as NumericElement>::ZERO
        } else {
            theta / delta
        };

        let rho_old = if sigma == <T as NumericElement>::ZERO {
            <T as NumericElement>::ZERO
        } else {
            <T as NumericElement>::ONE / sigma
        };

        // Compute initial residual
        let mut r = residual(matrix, b, x);

        let alpha = if sigma == <T as NumericElement>::ZERO {
            <T as NumericElement>::ONE / self.eigenvalues_max
        } else {
            let rho_new =
                <T as NumericElement>::ONE / (<T as FloatElement>::from_f64(2.0) * sigma - rho_old);
            rho_new / rho_old
        };

        let offsets = matrix.row_ptr();
        let indices = matrix.col_indices();
        let values = matrix.values();

        // Chebyshev iterations
        for _ in 0..iterations.min(self.degree) {
            for i in 0..matrix.nrows() {
                let mut diag = <T as NumericElement>::ZERO;
                for k in offsets[i]..offsets[i + 1] {
                    if indices[k] == i {
                        diag = values[k];
                        break;
                    }
                }

                if NumericElement::abs(diag) > absence {
                    x[i] += alpha * r[i] / diag;
                }
            }
            r = residual(matrix, b, x);
        }
    }
}

#[cfg(test)]
mod tests;
