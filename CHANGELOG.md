# Changelog

All notable changes to Athena are documented in this file.

## Unreleased

## athena-core 0.8.0, athena-leto, athena-hephaestus and athena-krylov 0.9.0 - 2026-12-24

### Breaking

- [minor] athena-core 0.8.0 and athena-leto, athena-hephaestus and
  athena-krylov 0.9.0 adopt Aequitas 0.14.0, Leto 0.56.0, Leto Ops 0.57.0,
  Hephaestus Core 0.44.0 and Hephaestus WGPU 0.42.0. The public tolerances of
  athena-core and the operators of athena-leto expose Aequitas and Leto types,
  so update Athena and these providers together. No Athena source changes were
  required. The lockfile resolves Eunomia 0.13.15 and Leto Ops 0.57.2. The
  tests use Mnemosyne Memory 0.14.0 and Mnemosyne Arena 0.11.0. A build
  with the `accelerator` feature also resolves Aequitas 0.12.0 and Leto 0.55.2,
  which Hephaestus still requires; no public item of athena-hephaestus carries
  a type of either.

### Added

- [minor] `Preconditioner::is_identity`, false by default and true for
  `Identity`. GMRES then reads the Arnoldi basis in place and does not copy each
  direction. `GmresWorkspace::new_unpreconditioned` and
  `KrylovWorkspace::new_unpreconditioned` omit the preconditioned basis, which
  is 46 % of the workspace at restart 16. The solver chain uses it for its
  unpreconditioned tier. Solutions are unchanged.

### Fixed

- [patch] `ComponentBlockPreconditioner` accepts saddle systems whose velocities
  touch several pressures, which is every system from a mesh. The constructor
  refused their pressure block for duplicate columns, so `LinearSolverChain`
  passed over this tier with only a debug message. The pressure is now scaled
  by the diagonal of `C − D diag(A)⁻¹ G`, as in SIMPLE, and no longer by its row
  sums, which cancel. An enclosed Stokes flow on 12 × 12 cells takes 14 GMRES
  iterations, against 104 with SIMPLE and 245 without a preconditioner.
- [patch] A preconditioner row that stores a zero diagonal gets its pivot in that
  entry. It got a second entry before, and the block was refused.
- [patch] The warm solver chain builds its block-diagonal preconditioner once
  instead of twice.

## athena-core 0.7.0, athena-leto, athena-hephaestus and athena-krylov 0.8.0 - 2026-12-22

### Breaking

- [minor] athena-core 0.7.0 and athena-leto, athena-hephaestus and
  athena-krylov 0.8.0 adopt the Aequitas 0.12.0, Eunomia 0.13.6, Leto 0.55.0,
  Leto Ops 0.56.0, Hephaestus Core 0.39.0, and Hephaestus WGPU 0.37.0 cohort
  (keeping published Mnemosyne Memory 0.11.0 and Mnemosyne Arena 0.8.0 in the
  lockfile). Because Athena's public contracts expose Aequitas, Eunomia, Leto,
  and Hephaestus types, update Athena and these providers together. No Athena
  source changes were required. The lockfile resolves compatible patches
  Eunomia 0.13.13, Leto 0.55.2, and Leto Ops 0.56.1.

### Fixed

- BiCGSTAB now starts a fresh recurrence when a true-residual check rejects
  apparent convergence and reports that true residual to the configured
  observer ([#253](https://github.com/ryancinsight/athena/issues/253)).

- Conjugate gradient no longer reports initial convergence when the
  right-hand-side norm or residual threshold is non-finite ([#254](https://github.com/ryancinsight/athena/issues/254)).

## athena-core 0.6.1, athena-leto, athena-hephaestus and athena-krylov 0.7.1 - 2026-12-19

### Added

- Native host complex restarted GMRES, with reusable workspace and right
  complex preconditioning, verifies the original-system residual and spends
  at most the requested Krylov-step budget. The dense Leto adapter borrows
  complex coefficients without forming a real-equivalent system.
  (kwavers#1912)

## athena-core 0.6.0, athena-leto, athena-hephaestus and athena-krylov 0.7.0 - 2026-12-19

### Breaking

- [minor] athena-core 0.6.0 and athena-leto, athena-hephaestus and
  athena-krylov 0.7.0. `ConvergencePolicy::new` takes
  `AbsoluteTolerance<T>` and `RelativeTolerance<T>` (an Aequitas
  `Dimensionless`) so the residual magnitude and the ratio cannot be
  swapped. `AMGConfig<T>` stores those two knobs as `Dimensionless<T>`.
  `AMGStatistics::{setup_time, solve_time_per_cycle}` are
  `Option<std::time::Duration>` wall-clock measurements; `None` means the
  timer has not run, and a cycle records `solve_time_per_cycle`.
  `ComponentBlockPattern::matches` takes a `VelocityComponentCount`.
  Athena depends on Aequitas 0.11.0. Callers, including CFDrs and Venturi,
  update the policy constructor and any `AMGConfig` field writes together.
  `PoissonStencilOperator::new`, `BlockDiagonalPreconditioner::new`,
  `SimplePreconditioner::new` and `ComponentBlockPreconditioner::new` keep
  their previous signatures: spacing defaults to 1 m, the Schur multiplier
  defaults to 1, and the component count defaults to 3.
  `PoissonStencilOperator::with_spacing`,
  `BlockDiagonalPreconditioner::with_physics`,
  `SimplePreconditioner::with_physics`,
  `ComponentBlockPreconditioner::with_velocity_components` and
  `LinearSolverChain::with_saddle_physics` /
  `with_velocity_components` are the typed extensions.
  Diagonal guards are `ratio · max |a_ii|` (saddle ratio `1e-14`,
  multigrid ratio `1e-15`). Chebyshev spectral floors use the same
  diagonal scale, so the reference tridiagonal's lower bound is `0.2`
  rather than the old absolute `0.1`.
  `KinematicViscosity` is still an untagged alias of thermal diffusivity
  (`TODO(aequitas#231)`).

### Fixed

- [patch] AMG now dispatches fixed V/W/F cycles, reusing the child iterate
  and level scratch. The final coarse matrix is factored once by Leto
  sparse LU, with explicit setup failure if it cannot be factored. Numeric
  recompute is transactional and refreshes the factor. Balanced forward/
  backward Gauss-Seidel and SOR sweeps restore the symmetric default
  V-cycle for SPD Galerkin hierarchies; F-cycles are not generally symmetric.
  Setup stops when automatic coarsening makes no progress. Leto's sparse
  triangular solve still owns temporary storage; Athena reuses its own
  buffers. (#246, #247, #222; partial #223)

### Changed

- [patch] The lock resolves Moirai 0.12.1, which Hephaestus WGPU pulls in
  for the accelerator tests. Moirai 0.12.1 moves onto Mnemosyne Memory 0.11,
  so the graph carries a single Mnemosyne Memory 0.11 instead of 0.10.2
  beside 0.11.0. Athena declares no Moirai requirement of its own.

## athena-core 0.5.0, athena-leto, athena-hephaestus and athena-krylov 0.6.0 - 2026-12-14

### Breaking

- [major] athena-core 0.5.0 and athena-leto, athena-hephaestus and
  athena-krylov 0.6.0 use Eunomia 0.13.1, Leto and Leto Ops 0.53.0 and
  Hephaestus 0.35.0. The solver contracts are bounded by Eunomia's
  `RealField`, the CPU adapter exposes Leto arrays and the accelerator
  adapter exposes Hephaestus devices, so earlier provider versions are
  distinct Rust types; update Athena and these providers together. The
  Eunomia floor is 0.13.1 because 0.13.0 multiplies complex floats about
  19 times slower. Athena's real-scalar solvers need no source change:
  none uses the renamed `AbsoluteTolerance::ZERO`, integer element
  division, `Complex` scalars or `UnitScalar`. The allocation tests use
  Mnemosyne Memory 0.11.0 and Mnemosyne Arena 0.8.0.

### Fixed

- [patch] MINRES checks that every solution entry is finite before reporting
  initial or iterative convergence. A candidate containing NaN or infinity
  now returns `Termination::NonFinite`, even when the residual meets tolerance.

- [patch] LSQR scales both plane rotations before forming their radii. A
  finite damping whose square overflows can now produce a converged iterate
  when the radii themselves fit in the working precision.

- [patch] Damped LSQR (`Lsqr::solve_damped_into` and
  `solve_damped_with_observer`) eliminates the damping term with its own plane
  rotation before eliminating the bidiagonal subdiagonal, as Paige and
  Saunders (1982) §2.1 and the SciPy recurrence do, instead of folding `λ²`
  into one rotation. The iterate now equals the closed form
  `(AᵀA + λ²I)⁻¹Aᵀb` within the derived rounding bound; the old rotation
  converged to a point that differed by about `1e-5` on a 3×2 system at
  `λ = 0.5`. For `λ > 0` the reported residual norms and the
  `Termination::NormalEquations` test use the augmented residual
  `‖[b − A·x; λ·(x − x₀)]‖₂`, no longer `|φ̄|` alone. `λ = 0` is unchanged.
- [patch] `Chebyshev` resets `ChebyshevWorkspace::step` when it seeds a solve.
  Step one scales that buffer by `τ₁ − 1 = 0`, and `0·∞` and `0·NaN` are NaN,
  so a workspace reused after a solve that overflowed made the next
  well-posed solve end `NonFinite`. A reused workspace now gives the same
  report and iterate as a fresh one.
- [patch] MINRES zeroes every recurrence vector (`previous_direction`,
  `update_previous`, `update_previous_2`) when a solve starts. A second
  solve on one `MinresWorkspace` previously subtracted the first solve's
  update vector and returned a wrong solution while reporting `Converged`.

## Athena adapters 0.5.0

### Breaking

- Use Leto 0.52 for public CPU array views and Hephaestus 0.30 for the
  accelerator bridge. Update the array and device providers together.
  The solver and preconditioner contracts retain the published
  athena-core 0.4.0 package identity.

## 0.4.0

### Breaking

- Use registry Eunomia 0.12.1 in the Krylov scalar contract and Leto 0.51
  in the CPU adapter's public array views. Update applications that
  implement Athena operators to these dependency versions together.
- Use the public constructors or defaults for solver state, workspaces,
  operators, and preconditioners. Their private fields are initialized
  through those APIs.

### Fixed

- Verify standalone registry lockfiles by matching source-less packages to
  declared Athena workspace members. The staged check reads the index,
  and the full check resolves the lockfile outside the Atlas overlay.
- [major] CG reports `Termination::Stagnated`, not `Breakdown`, when `‖b − Ax‖`
  exceeds its converged recurrence residual by more than the threshold, and
  stops there instead of iterating until a dot product underflows; a stall found
  before the budget ends the solve no longer reports `MaxIterations` (ADR 0004).
  Migration: treat `Stagnated` like `Breakdown` and `MaxIterations`. Affected:
  CFDrs `cfd-math` `interpret`, which maps `Stagnated` to an error.
- [patch] Classify exact CG convergence between scheduled residual checks as
  convergence and report current original-system residuals on curvature and
  budget termination. Recompute `b - A x` before accepting convergence so
  recurrence drift cannot produce a false success. Reuse existing vector
  scratch and prepared resources; each verification operator application is
  counted in the report.

### Changed

- [patch] Admit Leto 0.50.0 and widen the `leto` and `leto-ops`
  workspace requirements from `>=0.46.3, <0.49.0` to `>=0.46.3, <0.51.0`.
  The lock moves Leto and Leto-ops (0.48.0 to 0.50.0, source `39d65120` to
  `6483eac3`) and the Hephaestus core and WGPU 0.28.0 source to `742cdb84`,
  the revision whose Leto requirement admits 0.50; no other row changes.
  Leto 0.50 removes the unsafe `VecStorage::uninit`, which Athena does not
  call, and zero-fills five allocating Leto-ops wrappers. No Athena
  signature changes.

- [patch] Advance every first-party lock row onto its repository's current
  default head. The lock is regenerated outside the Atlas dependency overlay,
  so the `source = "git+..."` rows survive and the registry rows are
  unchanged. The Leto rows move to the 0.48 line at `39d65120`, the Themis
  row to 0.11.5 at `99980f09`, and the Moirai rows to 0.12.0 at `48bacb85`.
  Moirai 0.12.0 removes the required `StateWord::get_mut` method, which
  Athena neither implements nor calls, and Athena re-exports no Moirai or
  Eunomia type, so the public Athena surface is unchanged.

## [0.3.3] - 2026-10-22

### Changed

- [patch] Advance the Leto/Hermes/Eunomia pins to the merged
  trait-hierarchy tips. No API or numerical change; the advanced
  Leto is the baseline for the recorded
  `ATHENA-FUSED-UPDATE-20261020` diagnosis.

- [patch] Redundant `RealField + FloatElement` bounds collapse to
  `RealField` across `athena-core` and `athena-leto` (source and tests);
  `RealField: FloatElement` already, so every signature accepts and
  promises exactly what it did. Orphaned `FloatElement` imports removed.

## [0.3.2] - 2026-10-20

### Fixed

- [patch] Recover rank-deficient GMRES reduced least squares with column
  pivoting instead of discarding coefficients in an unpivoted factor.
  Return a basic correction; minimum coefficient/physical solution norm is
  not promised. Preserve the full-rank triangular path and preallocate all
  rank-recovery scratch with the workspace.
- [patch] Report the recomputed residual at terminal GMRES cycle checks;
  rank-deficient factors cannot use the final transformed component alone.
  Keep rounding floors explicit as statistical numerical-rank estimates,
  not deterministic worst-case bounds or certificates of exact rank.

### Changed

- Require Leto/LetoOps >=0.46.3,<0.48 to exclude the 0.46.2 finite-range
  regression. The canonical lock selects merged/published Leto #376 at
  5051cd9; native 0.46.3 registry source and fresh consumers are verified.
- Admit Hephaestus >=0.22.2,<0.26 and test its current 0.25 public default.
  The consumed core/WGPU crate files are byte-identical across 0.24/0.25;
  #506 adds embedding ports outside Athena's dependency surface.
  Preserve Mnemosyne memory0.10.1/arena0.7.1 and synchronized internal0.3.2
  minima. No Rust implementation/test/policy bytes change in this renewal.

## [0.3.1] - 2026-10-19

### Fixed

- Deflated CG now eliminates coarse/complement coupling through the Schur
  operator `A - A U (Uᵀ A U)⁻¹ Uᵀ A`, supports noninvariant bases, preserves
  the incoming initial guess and original RHS threshold, and reports the
  recovered iterate's true residual. Cached `A U` images retain one base
  operator application per deflated application.

- Chebyshev semi-iteration supports equal spectral bounds through its
  singleton-spectrum Richardson limit. Normalised coefficients remain finite
  for narrow intervals; every updated iterate is checked before advancing
  coefficients. Relative tolerance uses the original RHS norm.

### Changed

- [patch] Admit Eunomia>=0.10,<0.12 and Leto/LetoOps>=0.46,<0.48,preserving current-provider support and all Rust
  implementation/test/feature bytes. Current canonical lock and real typed
  current/future consumer probes verify the bridge.

- Advance the locked Atlas provider graph to Eunomia 0.10.0, Mnemosyne 0.10.0
  (arena 0.7.0), Leto/Leto-ops 0.46.0, and Hephaestus 0.22.1, following the
  same pins Apollo's workspace resolves. The Hephaestus 0.22 seam genericized
  `WgpuVectorOps<T>` and retired the `RetainedReductions` implementation, so
  the Athena backend binds the one-shot `dot`/`norm_l2` reductions through
  zero-sized prepared policies (the Leto backend's established form) instead
  of owned retained handles; kernels still compile once in the operations
  bundle. All-feature check, strict Clippy, 136/136 Nextest, doctests,
  Rustdoc, and the ignored allocation suite pass.

## [0.2.0] - 2026-10-05

### Changed

- Refresh the locked Atlas provider graph to Leto `2beb4f17`, Hermes
  `eb1a2f87`, Hephaestus `dc7b72c6`, Eunomia `88c685f2`, and their current
  Mnemosyne, Moirai, and Themis dependencies. The update is dependency-ordered
  so Hermes 0.7 is consumed through the provider graph without a compatibility
  path; all-feature check, strict Clippy, 63/63 Nextest, doctests, Rustdoc,
  audit, and cargo-deny pass.

- **Breaking.** `KrylovBackend` gains the `VectorBlock` associated type and
  the `allocate_block`, `block_view`, and `block_view_mut` methods, so a
  backend owns the residency of a fixed-count vector set instead of
  `athena-core` fixing it as `Vec<Vector>`. `GmresWorkspace` holds its Arnoldi
  basis and preconditioned basis as blocks: the Leto backend places each set
  in one contiguous allocation lent out as offset subviews, while the
  Hephaestus backend keeps independent device buffers, which is what its
  per-buffer allocation and binding model requires. Downstream implementors of
  `KrylovBackend` must add the three methods and bind `VectorBlock`;
  `Vec<Self::Vector>` with indexed borrows reproduces the previous behaviour
  exactly. Consumers that only call the seam are unaffected. See
  [ADR 0003](docs/adr/0003-krylov-vector-block-seam.md).

- Restarted GMRES classifies a completed, unconverged cycle by the progress it
  made, so a stalled solve reports `Termination::Stagnated` at the first
  unproductive cycle instead of consuming its whole budget and reporting
  `Termination::MaxIterations`. A caller matching only on `MaxIterations` to
  detect non-convergence should use `SolveReport::converged()`, which already
  covers every non-converged variant. No signature changes; CG, BiCGSTAB, and
  LSQR keep their existing terminations. See
  [ADR 0004](docs/adr/0004-derived-progress-termination.md).

- `SolveReport` is `#[must_use]`. Discarding it is how a non-converged
  termination gets silently accepted, so ignoring one is now a warning.

### Added

- `Termination::Stagnated` and `Termination::Diverged`, and
  `residual_noise_floor`, the derived absolute accuracy of one recomputed
  residual norm that both criteria are measured against. The floor is
  `sqrt(len) * EPSILON * ||b||`, published with its derivation and its limits
  so a caller writing a custom convergence test can use the same scale rather
  than a tuned tolerance.

- `LetoVectorBlock`, the contiguous host storage backing the Leto
  `VectorBlock`, and an `athena-leto` backend-seam conformance suite that pins
  block contiguity, zero-initialization, non-aliasing between neighbouring
  vectors, and out-of-range rejection.

- `LetoBackendError::BlockExtentOverflow` for a vector block whose
  `count * len` extent exceeds the addressable range.

## [0.1.1] - 2026-08-12

### Added

- Backend-neutral PCG recurrence with GAT-based provider views, reusable
  workspace, validated convergence policy, and allocation-free reports.

- Restarted right-preconditioned GMRES with a const-generic restart width,
  reusable basis workspace, modified Gram--Schmidt Arnoldi construction,
  scaled Givens rotations, and true-residual convergence checks.

- Leto CPU backend, CSR and borrowed dense operators, and Jacobi
  preconditioning for `f32` and `f64`.

- Hephaestus WGPU backend with resident vectors, GPU CSR SpMV and reductions,
  fused PCG kernels, and prepared scale/AXPY kernels for GMRES.

- CPU and WGPU manufactured SPD and nonsymmetric-system examples and
  conformance tests.

- Public construction of non-exhaustive iteration telemetry for external
  convergence orchestrators.

- Prepared Hephaestus dot and L2-norm plans owned by reusable PCG and GMRES
  workspaces, with fixed-allocation validation and provider benchmark evidence.

### Changed

- Move public CG and restarted GMRES orchestration from Leto to Athena after
  CPU and WGPU conformance. Leto remains the host-array, CSR, SpMV, and
  reduction provider.

- Align Leto, Hephaestus, Aequitas, Hermes, and Eunomia revisions so provider
  numeric types retain one Git source identity.
