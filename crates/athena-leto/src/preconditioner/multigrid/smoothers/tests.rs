use super::*;

fn assert_vector_eq<const N: usize>(vector: &Array1<f64>, expected: [f64; N]) {
    assert_eq!(vector.shape(), [N]);
    for (idx, expected_value) in expected.into_iter().enumerate() {
        assert_eq!(vector[idx], expected_value);
    }
}

fn create_test_matrix() -> CsrMatrix<f64> {
    let n = 5;
    let mut row_ptr = Vec::with_capacity(n + 1);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    row_ptr.push(0);
    for i in 0..n {
        if i > 0 {
            col_indices.push(i - 1);
            values.push(-1.0);
        }
        col_indices.push(i);
        values.push(2.0);
        if i < n - 1 {
            col_indices.push(i + 1);
            values.push(-1.0);
        }
        row_ptr.push(col_indices.len());
    }
    CsrMatrix::from_parts(values, col_indices, row_ptr, n, n)
        .expect("invariant: tridiagonal fixture CSR structure is valid")
}

#[test]
fn test_gauss_seidel_smoother() {
    let matrix = create_test_matrix();
    let b = Array1::from_shape_vec([5], vec![1.0, 2.0, 3.0, 4.0, 5.0]).expect("expected value");
    let mut x = Array1::zeros([5]);

    let smoother = GaussSeidelSmoother::new(1.0);
    smoother.apply(&matrix, &mut x, &b, 1);

    assert_vector_eq(&x, [0.5, 1.25, 2.125, 3.0625, 4.031_25]);
}

#[test]
fn test_jacobi_smoother() {
    let matrix = create_test_matrix();
    let b = Array1::from_shape_vec([5], vec![1.0, 2.0, 3.0, 4.0, 5.0]).expect("expected value");
    let mut x = Array1::zeros([5]);

    let smoother = JacobiSmoother::new(1.0);
    smoother.apply(&matrix, &mut x, &b, 1);

    assert_vector_eq(&x, [0.5, 1.0, 1.5, 2.0, 2.5]);
}

#[test]
fn test_symmetric_gauss_seidel() {
    let matrix = create_test_matrix();
    let b = Array1::from_shape_vec([5], vec![1.0, 2.0, 3.0, 4.0, 5.0]).expect("expected value");
    let mut x = Array1::zeros([5]);

    let smoother = SymmetricGaussSeidelSmoother::new(1.0);
    smoother.apply(&matrix, &mut x, &b, 1);

    assert_vector_eq(
        &x,
        [
            2.291_015_625,
            3.582_031_25,
            4.664_062_5,
            5.078_125,
            4.031_25,
        ],
    );
}

#[test]
fn test_sor_smoother() {
    let matrix = create_test_matrix();
    let b = Array1::from_shape_vec([5], vec![1.0, 2.0, 3.0, 4.0, 5.0]).expect("expected value");
    let mut x = Array1::zeros([5]);

    let smoother = SORSmoother::new(1.0);
    smoother.apply(&matrix, &mut x, &b, 1);

    assert_vector_eq(&x, [0.5, 1.25, 2.125, 3.0625, 4.031_25]);
}

#[test]
fn test_chebyshev_smoother() {
    let matrix = create_test_matrix();
    let b = Array1::from_shape_vec([5], vec![1.0, 2.0, 3.0, 4.0, 5.0]).expect("expected value");
    let mut x = Array1::zeros([5]);

    let (eigen_min, eigen_max) = ChebyshevSmoother::estimate_eigenvalues(&matrix);
    // The diagonal scale of this tridiagonal is 2. The lower floor is the
    // historical ratio 0.1 times that scale, and the upper bound is the
    // dyadic Gershgorin radius 4, which already exceeds the unit-scale fallback.
    assert_eq!(eigen_min.to_bits(), 0.2_f64.to_bits());
    assert_eq!(eigen_max.to_bits(), 4.0_f64.to_bits());

    let smoother = ChebyshevSmoother::new(eigen_min, eigen_max, 3);
    smoother.apply(&matrix, &mut x, &b, 1);

    let theta = f64::midpoint(eigen_max, eigen_min);
    let delta = (eigen_max - eigen_min) / 2.0;
    let sigma = theta / delta;
    let rho_old = 1.0 / sigma;
    let rho_new = 1.0 / (2.0 * sigma - rho_old);
    let alpha = rho_new / rho_old;
    let expected_first = alpha * b[0] / 2.0;
    assert!((x[0] - expected_first).abs() <= f64::EPSILON * 16.0);
}

#[test]
fn chebyshev_bounds_scale_with_the_matrix() {
    let matrix = create_test_matrix();
    let (min_ref, max_ref) = ChebyshevSmoother::estimate_eigenvalues(&matrix);
    for scale in [1.0e-8_f64, 1.0, 1.0e8] {
        let mut values = matrix.values().to_vec();
        for value in &mut values {
            *value *= scale;
        }
        let scaled = CsrMatrix::from_parts(
            values,
            matrix.col_indices().to_vec(),
            matrix.row_ptr().to_vec(),
            matrix.nrows(),
            matrix.ncols(),
        )
        .expect("invariant: scaled fixture keeps the CSR structure");
        let (min_scaled, max_scaled) = ChebyshevSmoother::estimate_eigenvalues(&scaled);
        let min_error = (min_scaled - min_ref * scale).abs();
        let max_error = (max_scaled - max_ref * scale).abs();
        let slack = 16.0 * f64::EPSILON * scale.max(1.0);
        assert!(
            min_error <= slack && max_error <= slack,
            "scale {scale}: ({min_scaled}, {max_scaled}) vs ({}, {})",
            min_ref * scale,
            max_ref * scale
        );
    }
}
