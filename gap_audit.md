# Solver correctness audit

## Incremental release baseline

Reviewed [athena-krylov 0.5.0](crates/athena/Cargo.toml) at [0ad161c90b07](https://github.com/ryancinsight/athena/tree/0ad161c90b0747c4694f17b665ba9ea0e344e9d8). The exact version appears in the [registry](https://crates.io/crates/athena-krylov/0.5.0).

The next [patch] checkpoint uses [lsqr contract](crates/athena-leto/tests/lsqr_contract.rs). [Target version and acceptance criteria](backlog.md#athena-stable-qualification).

## GMRES performance hold

The rank-deficient GMRES recovery (`c9ddce7`) is pinned by
`crates/athena-leto/tests/gmres_rank_deficient.rs`; the separate Harmonia
performance hold persists.

The canonical dependency renewal selects published Leto/LetoOps 0.46.3 and
current Hephaestus 0.25 without changing the reviewed Rust source. Native
provider acceptance does not clear Athena's affected graph, whole-cohort or
absolute application-performance review. Lifecycle remains held.

<a id="lsqr-normal-residual-order"></a>
## LSQR exits that no test reaches

Hypotheses read from `lsqr/execution.rs`, never probed (athena#218 review F2, F4): `:295` forms `|φ̄|·α·|cosine|` left to right, so `|φ̄|·α` can overflow while the product with a small `|cosine|` is finite and the solve ends `NonFinite` on a finite system, which needs `‖b‖·‖A‖ > f32::MAX` with `‖Aᵀr‖` finite; the damping-radius exit (`:241-245`, return at `:243`) and `:291` can fire only on a rounding edge near `MAX`. No input was constructed or run, so `:243`, `:291` and `:297` have no test.
Re-open when a probe at `‖A‖·‖b‖ ≈ 2^140` at `f32` runs or an LSQR range test next changes. Owning item: none (`ATHENA-LSQR-RANGE-PINS-20261204` pins only `:214` and `:217`).
