//! Read dense test fixtures and return the original-order direct solution.
use athena_core::{AbsoluteTolerance, ConvergencePolicy, RelativeTolerance};
use athena_leto::{LetoBackendError, LinearSolverChain};
use leto::{Array1, LetoError};
use leto_ops::application::sparse::CooMatrix;
use std::io::BufRead;
fn main() {
    let chain = LinearSolverChain::new(
        ConvergencePolicy::new(
            AbsoluteTolerance::from_residual_units(0.),
            RelativeTolerance::from_ratio(1e-12),
            32,
        )
        .expect("policy"),
    );
    for line in std::io::stdin().lock().lines() {
        let line = line.expect("line");
        let mut tokens = line.split_whitespace();
        let n: usize = tokens.next().expect("n").parse().expect("order");
        let mut values = tokens.map(|v| v.parse::<f64>().expect("scalar"));
        let mut a = CooMatrix::new(n, n);
        for i in 0..n {
            for j in 0..n {
                let v = values.next().expect("entry");
                if v != 0. {
                    a.push(i, j, v);
                }
            }
        }
        let b = Array1::from_shape_vec([n], values.collect()).expect("rhs");
        match chain.solve(&a.to_csr(), &b, n) {
            Ok(x) => println!("ok {:?}", x.as_slice().expect("contiguous")),
            Err(LetoBackendError::Leto(LetoError::SingularMatrix { column })) => {
                println!("singular {column}")
            }
            Err(e) => println!("other {e:?}"),
        }
    }
}
