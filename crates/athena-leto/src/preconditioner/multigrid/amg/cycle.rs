//! Shared V-, W- and F-cycle recurrence and the Athena seam over it.

use athena_core::{KrylovBackend, Preconditioner};
use eunomia::{FloatElement, NumericElement, RealField};
use leto::Array1;
use leto_ops::RealScalar;

use super::super::CycleType;
use super::state::AlgebraicMultigrid;
use std::ops::{Index, IndexMut};

use super::super::vector::{Vector, sparse_apply_into};
use crate::{LetoBackend, LetoBackendError};

/// Per-level cycle scratch: the applied image, the residual, and the coarse
/// pair, reused across applications. All buffers have dense element storage.
pub(super) struct AMGLevelWorkspace<T: RealField + Copy> {
    applied: Vec<T>,
    residual: Vec<T>,
    coarse_residual: Vec<T>,
    coarse_solution: Vec<T>,
    correction: Vec<T>,
    #[cfg(test)]
    visits: usize,
}

impl<T: RealField + Copy + RealScalar> AMGLevelWorkspace<T> {
    fn new(size: usize, coarse_size: usize) -> Self {
        Self {
            applied: vec![<T as NumericElement>::ZERO; size],
            residual: vec![<T as NumericElement>::ZERO; size],
            coarse_residual: vec![<T as NumericElement>::ZERO; coarse_size],
            coarse_solution: vec![<T as NumericElement>::ZERO; coarse_size],
            correction: vec![<T as NumericElement>::ZERO; size],
            #[cfg(test)]
            visits: 0,
        }
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> AlgebraicMultigrid<T> {
    // Each child visit starts from the previous child iterate. An exact leaf
    // overwrites that iterate with A_c^{-1} b, irrespective of its initial value.
    fn visit_cycle(
        &self,
        level_idx: usize,
        cycle: CycleType,
        b: &(impl Index<usize, Output = T> + ?Sized),
        x: &mut (impl Vector<T> + IndexMut<usize> + ?Sized),
        workspace: &mut [AMGLevelWorkspace<T>],
    ) -> leto::Result<()> {
        let current_level = &self.levels[level_idx];
        let (current_workspace, remaining_workspace) = workspace
            .split_first_mut()
            .expect("invariant: AMG workspace matches hierarchy levels");
        #[cfg(test)]
        {
            current_workspace.visits += 1;
        }

        if remaining_workspace.is_empty() {
            // Pack even a strided RHS into the preallocated leaf vectors.
            let rhs = &mut current_workspace.residual;
            let solution = &mut current_workspace.correction;
            for (index, entry) in rhs.iter_mut().enumerate() {
                *entry = b[index];
            }
            let factor = self
                .coarse_factor
                .as_ref()
                .expect("invariant: successful AMG setup prepared the coarse factor");
            let rhs = leto::ArrayView1::try_new(leto::Layout::c_contiguous([rhs.len()])?, rhs)?;
            let mut output = leto::ArrayViewMut1::try_new(
                leto::Layout::c_contiguous([solution.len()])?,
                solution,
            )?;
            factor.solve_into(&rhs, &mut output)?;
            if solution
                .iter()
                .any(|&value| !NumericElement::is_finite(value))
            {
                return Err(leto::LetoError::NumericalBreakdown(
                    "AMG coarse solve produced nonfinite values".to_string(),
                ));
            }
            for (index, &entry) in solution.iter().enumerate() {
                x[index] = entry;
            }
            return Ok(());
        }

        // 1. Pre-smoothing
        current_level.smoother.sweep(
            &current_level.matrix,
            x,
            b,
            self.config.pre_smooth_iterations,
        );

        // 2. Compute residual: r = b - A*x
        sparse_apply_into(&current_level.matrix, x, &mut current_workspace.applied)?;
        for (index, (entry, applied)) in current_workspace
            .residual
            .iter_mut()
            .zip(&current_workspace.applied)
            .enumerate()
        {
            *entry = b[index] - *applied;
        }

        // 3. Restrict. The child right-hand side remains fixed for every visit.
        sparse_apply_into(
            current_level
                .restriction
                .as_ref()
                .expect("invariant: non-coarsest AMG level has restriction"),
            current_workspace.residual.as_slice(),
            &mut current_workspace.coarse_residual,
        )?;

        // 4. V: one V; W: two W; F: first F, then V. Do not clear the
        // child iterate between visits: each visit refines the same solution.
        current_workspace
            .coarse_solution
            .fill(<T as NumericElement>::ZERO);
        let children: &[CycleType] = match cycle {
            CycleType::VCycle => &[CycleType::VCycle],
            CycleType::WCycle => &[CycleType::WCycle, CycleType::WCycle],
            CycleType::FCycle => &[CycleType::FCycle, CycleType::VCycle],
        };
        for &child in children {
            self.visit_cycle(
                level_idx + 1,
                child,
                current_workspace.coarse_residual.as_slice(),
                current_workspace.coarse_solution.as_mut_slice(),
                remaining_workspace,
            )?;
        }

        // 5. Interpolate and add the correction.
        sparse_apply_into(
            current_level
                .interpolation
                .as_ref()
                .expect("invariant: non-coarsest AMG level has interpolation"),
            current_workspace.coarse_solution.as_slice(),
            &mut current_workspace.correction,
        )?;
        for (index, correction) in current_workspace.correction.iter().enumerate() {
            x[index] += *correction;
        }

        // 6. Pair forward triangular relaxation with its backward sweep.
        current_level.smoother.post_sweep(
            &current_level.matrix,
            x,
            b,
            self.config.post_smooth_iterations,
        );
        Ok(())
    }

    /// Apply one multigrid cycle as a preconditioner: `z = M^-1 r`.
    ///
    /// # Errors
    ///
    /// Returns [`leto::LetoError::InvalidInput`] if a vector length differs
    /// from the fine system size or the level workspace lock is poisoned.
    /// Also propagates sparse matrix and prepared coarse solve failures.
    pub fn apply_to(&self, r: &Array1<T>, z: &mut Array1<T>) -> Result<(), leto::LetoError> {
        self.cycle(r.view(), z.view_mut())
    }

    fn cycle(
        &self,
        r: leto::ArrayView1<'_, T>,
        mut z: leto::ArrayViewMut1<'_, T>,
    ) -> leto::Result<()> {
        let size = self.levels[0].matrix.nrows();
        let [residual] = r.shape();
        let [output] = z.shape();
        if residual != size || output != size {
            return Err(leto::LetoError::InvalidInput(format!(
                "AMG system size {size} differs from residual {residual} or output {output}"
            )));
        }
        let mut workspace_guard = self.workspace.lock().map_err(|_| {
            leto::LetoError::InvalidInput("AMG workspace lock poisoned".to_string())
        })?;
        let needs_workspace = workspace_guard.as_ref().is_none_or(|workspace| {
            workspace.len() != self.levels.len()
                || workspace.iter().zip(&self.levels).enumerate().any(
                    |(level_idx, (workspace, level))| {
                        let coarse_size = self
                            .levels
                            .get(level_idx + 1)
                            .map_or(0, |coarse_level| coarse_level.matrix.nrows());
                        workspace.applied.len() != level.matrix.nrows()
                            || workspace.coarse_residual.len() != coarse_size
                    },
                )
        });
        if needs_workspace {
            *workspace_guard = Some(
                self.levels
                    .iter()
                    .enumerate()
                    .map(|(level_idx, level)| {
                        let coarse_size = self
                            .levels
                            .get(level_idx + 1)
                            .map_or(0, |coarse_level| coarse_level.matrix.nrows());
                        AMGLevelWorkspace::new(level.matrix.nrows(), coarse_size)
                    })
                    .collect(),
            );
        }
        let workspace = workspace_guard
            .as_mut()
            .expect("invariant: AMG workspace initialized above");
        #[cfg(test)]
        for level in workspace.iter_mut() {
            level.visits = 0;
        }
        let zero = <T as NumericElement>::ZERO;
        let started = std::time::Instant::now();
        if let (Some(residual), Some(output)) = (r.as_slice(), z.as_mut_slice()) {
            output.fill(zero);
            self.visit_cycle(0, self.config.cycle_type, residual, output, workspace)?;
        } else {
            for index in 0..size {
                z[index] = zero;
            }
            self.visit_cycle(0, self.config.cycle_type, &r, &mut z, workspace)?;
        }
        self.record_cycle(started.elapsed());

        Ok(())
    }
}

impl<T: RealField + Copy + FloatElement + RealScalar> Preconditioner<LetoBackend<T>>
    for AlgebraicMultigrid<T>
{
    fn apply(
        &self,
        _backend: &LetoBackend<T>,
        residual: <LetoBackend<T> as KrylovBackend>::View<'_>,
        output: <LetoBackend<T> as KrylovBackend>::ViewMut<'_>,
    ) -> Result<(), LetoBackendError> {
        let length = residual.shape()[0];
        if output.shape()[0] != length {
            return Err(LetoBackendError::LengthMismatch {
                left: length,
                right: output.shape()[0],
            });
        }
        self.cycle(residual, output).map_err(LetoBackendError::Leto)
    }
}

#[cfg(test)]
mod tests {
    use super::super::state::AlgebraicMultigrid;
    use crate::LetoBackend;
    use crate::{AMGConfig, AMGHierarchy, CycleType};
    use athena_core::Preconditioner;
    use eunomia::{FloatElement, NumericElement};
    use leto::Array1;
    use leto_ops::CsrMatrix;

    /// A diagonally dominant SPD tridiagonal fixture.
    macro_rules! tridiagonal {
        ($t:ty, $n:expr) => {
            tridiagonal!($t, $n, 4.0)
        };
        ($t:ty, $n:expr, $diagonal:expr) => {{
            let mut row_ptr = Vec::with_capacity($n + 1);
            let mut col_indices = Vec::new();
            let mut values = Vec::new();
            row_ptr.push(0);
            for i in 0..$n {
                if i > 0 {
                    col_indices.push(i - 1);
                    values.push(<$t as FloatElement>::from_f64(-1.0));
                }
                col_indices.push(i);
                values.push(<$t as FloatElement>::from_f64($diagonal));
                if i + 1 < $n {
                    col_indices.push(i + 1);
                    values.push(<$t as FloatElement>::from_f64(-1.0));
                }
                row_ptr.push(col_indices.len());
            }
            CsrMatrix::from_parts(values, col_indices, row_ptr, $n, $n)
                .expect("invariant: tridiagonal fixture CSR structure is valid")
        }};
    }

    /// The cycle is linear: a zero right-hand side from a zero iterate
    /// produces exactly zero.
    #[test]
    fn zero_rhs_yields_zero() {
        for dimension in [4usize, 16] {
            let matrix = tridiagonal!(f64, dimension);
            let amg = AlgebraicMultigrid::new(&matrix, AMGConfig::default())
                .expect("invariant: tridiagonal SPD system assembles");
            let backend = LetoBackend::<f64>::default();
            let zero = Array1::zeros([dimension]);
            let mut out = Array1::zeros([dimension]);
            Preconditioner::apply(&amg, &backend, zero.view(), out.view_mut())
                .expect("invariant: shapes agree");
            for &value in &out {
                assert_eq!(value.to_bits(), 0.0_f64.to_bits());
            }
            let statistics = amg.statistics();
            assert!(statistics.setup_time.is_some());
            assert!(statistics.solve_time_per_cycle.is_some());
        }
    }

    /// A prepared coarse factor exactly reproduces a dyadic diagonal inverse
    /// at both precisions.
    macro_rules! diagonal_case {
        ($t:ty) => {{
            let dimension = 4;
            let values = [
                <$t as FloatElement>::from_f64(2.0),
                <$t as FloatElement>::from_f64(4.0),
                <$t as FloatElement>::from_f64(8.0),
                <$t as FloatElement>::from_f64(16.0),
            ];
            let matrix = CsrMatrix::from_parts(
                values.to_vec(),
                vec![0usize, 1, 2, 3],
                vec![0usize, 1, 2, 3, 4],
                dimension,
                dimension,
            )
            .expect("invariant: diagonal fixture CSR structure is valid");
            let amg = AlgebraicMultigrid::new(&matrix, AMGConfig::default())
                .expect("invariant: diagonal system assembles");
            let backend = LetoBackend::<$t>::default();
            let rhs =
                Array1::from_shape_vec([dimension], values.iter().copied().collect::<Vec<_>>())
                    .expect("invariant: rhs shape matches");
            let mut out = Array1::zeros([dimension]);
            Preconditioner::apply(&amg, &backend, rhs.view(), out.view_mut())
                .expect("invariant: shapes agree");
            // z_i = r_i / d_i = 1 exactly in floating point (dyadic inputs).
            for &value in &out {
                assert_eq!(
                    value.to_bits(),
                    <$t as NumericElement>::ONE.to_bits(),
                    "diagonal solve must be exact"
                );
            }
        }};
    }

    #[test]
    fn diagonal_system_solve_is_exact() {
        diagonal_case!(f32);
        diagonal_case!(f64);
    }

    #[test]
    fn borrowed_cycle_matches_contiguous_output_bits() {
        let dimension = 256;
        let matrix = tridiagonal!(f64, dimension);
        let amg = AlgebraicMultigrid::new(&matrix, AMGConfig::default())
            .expect("invariant: tridiagonal SPD system assembles");
        assert!(amg.levels.len() > 1);
        let rhs = Array1::from_shape_vec(
            [dimension],
            (0..dimension)
                .map(|index| (f64::from(u32::try_from(index).expect("index fits")) + 1.0) * 0.5)
                .collect(),
        )
        .expect("invariant: fixture shape");
        let mut expected = Array1::zeros([dimension]);
        amg.apply_to(&rhs, &mut expected).expect("contiguous cycle");
        let backend = LetoBackend::<f64>::default();

        for stride in [1usize, 2] {
            let extent = dimension * stride + 1;
            let mut rhs = Array1::zeros([extent]);
            let mut output = Array1::zeros([extent]);
            output.fill(-1.0);
            for index in 0..dimension {
                rhs[1 + index * stride] =
                    (f64::from(u32::try_from(index).expect("invariant: fixture index fits")) + 1.0)
                        * 0.5;
            }
            let range = [(
                1,
                extent,
                isize::try_from(stride).expect("invariant: stride fits"),
            )];
            Preconditioner::apply(
                &amg,
                &backend,
                rhs.slice(&range).expect("invariant: residual range fits"),
                output
                    .slice_mut(&range)
                    .expect("invariant: output range fits"),
            )
            .expect("invariant: both views match the system");
            for (index, entry) in output.iter().enumerate() {
                let bits = if index > 0 && (index - 1).is_multiple_of(stride) {
                    expected[(index - 1) / stride].to_bits()
                } else {
                    (-1.0_f64).to_bits()
                };
                assert_eq!(
                    entry.to_bits(),
                    bits,
                    "stride {stride}, storage index {index}"
                );
            }
        }
        let mut invalid = Array1::from_shape_vec([1], vec![3.0])
            .expect("invariant: backing length matches shape");
        let residual = invalid.clone();
        assert!(matches!(
            Preconditioner::apply(&amg, &backend, residual.view(), invalid.view_mut()),
            Err(crate::LetoBackendError::Leto(
                leto::LetoError::InvalidInput(_)
            ))
        ));
        assert_eq!(invalid[0].to_bits(), 3.0_f64.to_bits());
    }

    // Pairwise constant prolongation is an independently specified hierarchy,
    // not dependent on the coarsener's heuristics or selected cycle.
    fn pairwise_hierarchy(mut size: usize, depth: usize) -> AMGHierarchy<f64> {
        let mut operators = Vec::new();
        for _ in 1..depth {
            let interpolation = CsrMatrix::from_parts(
                vec![1.0; size],
                (0..size).map(|index| index / 2).collect(),
                (0..=size).collect(),
                size,
                size / 2,
            )
            .expect("pairwise transfer CSR");
            operators.push((interpolation.transpose(), interpolation));
            size /= 2;
        }
        AMGHierarchy { operators }
    }

    #[test]
    fn cycle_dispatch_counts_actual_visits_and_reuses_buffers() {
        let matrix = tridiagonal!(f64, 32);
        let rhs = Array1::from_shape_vec([32], vec![1.0; 32]).expect("shape");
        let mut output = Array1::zeros([32]);
        for (cycle_type, expected) in [
            (CycleType::VCycle, [1, 1, 1, 1]),
            (CycleType::WCycle, [1, 2, 4, 8]),
            (CycleType::FCycle, [1, 2, 3, 4]),
        ] {
            for depth in [1, 3, 4] {
                let config = AMGConfig {
                    cycle_type,
                    ..AMGConfig::default()
                };
                let amg = AlgebraicMultigrid::with_hierarchy(
                    &matrix,
                    config,
                    pairwise_hierarchy(32, depth),
                )
                .expect("fixture assembles");
                let mut first = None;
                for _ in 0..2 {
                    amg.apply_to(&rhs, &mut output).expect("cycle");
                    let guard = amg.workspace.lock().expect("workspace");
                    let levels = guard.as_ref().expect("initialized");
                    let visits: Vec<_> = levels.iter().map(|level| level.visits).collect();
                    assert_eq!(visits, expected[..depth]);
                    let buffers: Vec<_> = levels
                        .iter()
                        .map(|level| (level.residual.as_ptr(), level.correction.as_ptr()))
                        .collect();
                    if let Some(previous) = &first {
                        assert_eq!(&buffers, previous);
                    } else {
                        first = Some(buffers);
                    }
                }
            }
        }
    }

    fn scalar_as_f64<T: Into<f64>>(value: T) -> f64 {
        value.into()
    }

    macro_rules! poisson_coarse_case {
        ($t:ty, $size:expr, $bound:expr) => {{
            let size = $size;
            let mut offsets = vec![0];
            let mut indices = Vec::new();
            let mut values = Vec::new();
            for row in 0..size {
                if row > 0 {
                    indices.push(row - 1);
                    values.push(<$t as FloatElement>::from_f64(-1.0));
                }
                indices.push(row);
                values.push(<$t as FloatElement>::from_f64(2.0));
                if row + 1 < size {
                    indices.push(row + 1);
                    values.push(<$t as FloatElement>::from_f64(-1.0));
                }
                offsets.push(indices.len());
            }
            let matrix =
                CsrMatrix::from_parts(values, indices, offsets, size, size).expect("Poisson CSR");
            let rhs =
                Array1::from_shape_vec([size], vec![<$t as FloatElement>::from_f64(1.0); size])
                    .expect("shape");
            let mut output = Array1::zeros([size]);
            // No smoothing at all: the coarsest factor must do the solving.
            let config = AMGConfig {
                pre_smooth_iterations: 0,
                post_smooth_iterations: 0,
                ..AMGConfig::default()
            };
            let amg = AlgebraicMultigrid::new(&matrix, config).expect("SPD factor");
            assert_eq!(amg.statistics().num_levels, 1);
            amg.apply_to(&rhs, &mut output).expect("exact coarse solve");
            for index in 0..size {
                let left = if index == 0 {
                    0.0
                } else {
                    scalar_as_f64(output[index - 1])
                };
                let right = if index + 1 == size {
                    0.0
                } else {
                    scalar_as_f64(output[index + 1])
                };
                let x = scalar_as_f64(output[index]);
                let exact = f64::from(
                    u32::try_from((index + 1) * (size - index)).expect("fixture index fits"),
                ) / 2.0;
                let residual = (1.0 - (2.0 * x - left - right)).abs();
                assert!(residual <= $bound, "coarse residual {residual} at {index}");
                assert!(
                    (x - exact).abs() <= $bound * exact,
                    "coarse solution {x} vs {exact}"
                );
            }
        }};
    }

    #[test]
    fn dense_and_sparse_coarse_factors_solve_ill_conditioned_poisson() {
        poisson_coarse_case!(f64, 16, 1.0e-11);
        poisson_coarse_case!(f64, 48, 1.0e-11);
        poisson_coarse_case!(f32, 16, 2.0e-4);
        poisson_coarse_case!(f32, 48, 2.0e-4);
    }

    fn pivoted_system(scale: f64) -> CsrMatrix<f64> {
        CsrMatrix::from_parts(
            vec![scale, 2.0 * scale, 3.0 * scale],
            vec![1, 0, 1],
            vec![0, 1, 3],
            2,
            2,
        )
        .expect("nonsymmetric pivot fixture")
    }

    #[test]
    fn refactor_is_transactional_and_clone_keeps_its_factor() {
        let mut amg = AlgebraicMultigrid::new(&pivoted_system(1.0), AMGConfig::default())
            .expect("pivoted factor");
        let clone = amg.clone();
        let rhs = Array1::from_shape_vec([2], vec![2.0, 8.0]).expect("shape");
        let mut output = Array1::zeros([2]);
        amg.apply_to(&rhs, &mut output).expect("original solve");
        assert_eq!(output[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(output[1].to_bits(), 2.0_f64.to_bits());

        amg.recompute(&pivoted_system(2.0))
            .expect("new numeric factor");
        amg.apply_to(&rhs, &mut output).expect("replacement solve");
        assert_eq!(output[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(output[1].to_bits(), 1.0_f64.to_bits());

        assert!(amg.recompute(&pivoted_system(0.0)).is_err());
        amg.apply_to(&rhs, &mut output)
            .expect("previous factor retained");
        assert_eq!(output[0].to_bits(), 0.5_f64.to_bits());
        assert_eq!(output[1].to_bits(), 1.0_f64.to_bits());

        clone
            .apply_to(&rhs, &mut output)
            .expect("clone factor retained");
        assert_eq!(output[0].to_bits(), 1.0_f64.to_bits());
        assert_eq!(output[1].to_bits(), 2.0_f64.to_bits());
        assert!(AlgebraicMultigrid::new(&pivoted_system(0.0), AMGConfig::default()).is_err());
    }

    #[test]
    fn balanced_v_and_w_are_symmetric_on_spd_galerkin_hierarchy() {
        let size = 16;
        let matrix = tridiagonal!(f64, size);
        for cycle_type in [CycleType::VCycle, CycleType::WCycle] {
            let amg = AlgebraicMultigrid::with_hierarchy(
                &matrix,
                AMGConfig {
                    cycle_type,
                    ..AMGConfig::default()
                },
                pairwise_hierarchy(size, 4),
            )
            .expect("SPD hierarchy");
            let columns: Vec<_> = (0..size)
                .map(|index| {
                    let mut rhs = Array1::zeros([size]);
                    rhs[index] = 1.0;
                    let mut column = Array1::zeros([size]);
                    amg.apply_to(&rhs, &mut column).expect("cycle");
                    column
                })
                .collect();
            for (row, row_column) in columns.iter().enumerate() {
                assert!(row_column[row] > 0.0);
                for (col, column) in columns.iter().enumerate() {
                    assert!((column[row] - row_column[col]).abs() < 1.0e-13);
                }
            }
        }
    }

    #[test]
    fn repeated_child_visits_refine_the_same_iterate() {
        // Independent dense Galerkin reference: pairwise prolongation,
        // scalar forward/backward GS, and a dense direct leaf solve.
        // These values distinguish an accumulated W/F correction from
        // accidentally resetting the child iterate on each visit.
        let size = 16;
        let matrix = tridiagonal!(f64, size, 2.0);
        let rhs = Array1::from_shape_vec([size], vec![1.0; size]).expect("shape");
        for (cycle_type, expected) in [
            (
                CycleType::VCycle,
                [
                    4.679_941_815_615_166,
                    13.519_066_669_046_879,
                    2.786_316_871_643_066_4,
                ],
            ),
            (
                CycleType::WCycle,
                [
                    5.529_481_142_256_451,
                    18.431_275_005_878_34,
                    3.968_528_023_314_934,
                ],
            ),
            (
                CycleType::FCycle,
                [
                    5.465_967_352_205_384,
                    18.088_076_725_008_094,
                    3.875_691_233_855_579_6,
                ],
            ),
        ] {
            let amg = AlgebraicMultigrid::with_hierarchy(
                &matrix,
                AMGConfig {
                    cycle_type,
                    pre_smooth_iterations: 1,
                    post_smooth_iterations: 1,
                    ..AMGConfig::default()
                },
                pairwise_hierarchy(size, 4),
            )
            .expect("reference hierarchy");
            let mut output = Array1::zeros([size]);
            amg.apply_to(&rhs, &mut output).expect("cycle");
            for (index, target) in [0, 7, 15].into_iter().zip(expected) {
                assert!((output[index] - target).abs() < 1.0e-11);
            }
        }
    }
}
