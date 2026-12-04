# ADR 0006: Recompute an inaccurate Leto backend norm by Blue scaling

- Status: Accepted
- Date: 2026-12-03
- Class: [patch]

## Context

`KrylovBackend::norm_l2` is documented as a native-precision Euclidean norm.
The Leto backend computed it as `dot(v, v).sqrt()`. A sum of squares leaves
the representable range before the norm does: squares of entries below
`sqrt(MIN_POSITIVE * EPSILON)` flush to zero, and one entry above `sqrt(MAX)`
makes the sum infinite. Every solver takes its seed and iterate norms
through `norm_l2_prepared`, so a finite system with such norms ended
`Breakdown` or `NonFinite`. For MINRES, `diag(2^-92, -2^-92) x = (1, 2)` at
`f32` ended `Breakdown`.

## Decision

Keep the `norm_l2` signature, the zero-sized `LetoPreparedNorm` and the
`dot` kernel. The result is the Euclidean norm when that norm is finite
and the vector is within Blue's length limit (below), `NaN` entries give
`NaN`, and an infinite entry gives infinity.

`norm_l2_prepared` takes `s = dot(v, v)` and trusts `sqrt(s)` when `s` is
finite and `s >= len * MIN_POSITIVE`. Each underflowed square errs by at
most half the smallest subnormal, `2^(emin - p) / 2`; `len` of them stay
below the rounding `2^-p * s` of the sum once `s >= len * 2^(emin - 1)`,
and `2^(emin - 1)` is `MIN_POSITIVE`. The implementation rounds `len` up to
a power of two, so the test is conservative and needs no integer-to-float
conversion. In that range the result is the previous `sqrt(s)` bit for bit.

Otherwise (`s` zero, small, infinite or `NaN`) the norm is recomputed from
the entries by Blue's three-bin scaled sum of squares as Reference-LAPACK
`BLAS/SRC/dnrm2.f90` does (Anderson, *Algorithm 978: Safe Scaling in the
Level 1 BLAS*, ACM TOMS 44(1), 2017; Blue, ACM TOMS 4(1), 1978). Entries
below `2^small` are scaled up by an exact power of two, entries above
`2^big` down, the rest accumulate unscaled. With radix-2 precision `p` and
exponent range `[emin, emax]` of the scalar:

```text
small      = ceil((emin - 1) / 2)       big        = floor((emax - p + 1) / 2)
scale_up   = -floor((emin - p) / 2)     scale_down = -ceil((emax + p - 1) / 2)
```

`p`, `emin` and `emax` are measured from the scalar's own constants
(`EPSILON = 2^(1 - p)`; the finite and nonzero range of exact binary
scaling of one), so one implementation serves every shipped Leto scalar.
`f32` gives `-63, 52, 75, -76` and `f64` gives `-511, 486, 537, -538`.

Length limit: the entries between the two thresholds are squared and summed
unscaled, each up to `2^big`, so `n` of them overflow once `n * 4^big >=
2^emax`, that is `n >= 2^(emax - 2 big)`: `2^24` at `f32` and `2^52` at
`f64` (derived). At `f32`, `2^24` entries of `2^52` have the finite norm
`2^64` and the Leto norm is infinity (a probe run by the reviewer of the
slice that introduced this ADR).

## Rejected alternatives

- **MINRES-local scaling.** Fixes one solver; CG's seed norm and the other
  solvers keep the defect.
- **Scaled sum for every call.** Implemented first. It rounds differently
  from `dot` (the pinned CG `f64` iteration count changed; the cause in
  the `dot` kernel was not read), and
  carrying the measured thresholds in the prepared norm made it non-zero
  sized, breaking the layout test that pins the markers. Re-pinning both
  would change in-range results of every solver for a defect that lives
  outside the range.
- **Scaled sum with `mul_add`.** Fusing changes the rounding of every sum
  by a hardware-dependent amount, and a software fused multiply-add on
  baseline x86-64 has an unmeasured cost.
- **Two passes: maximum, then scaled sum.** Reads the vector twice; the
  three bins need one pass.
- **Accumulate in a wider type.** Cannot serve `f64`, and is a hidden
  widen-and-narrow conversion.
- **A `MIN_POSITIVE`/`MAX` bound on the backend impl.** Breaks generic
  callers of `LetoBackend<T>`; the measured derivation needs only
  `RealField`.

## Consequences

- The norm of every Athena solver on the Leto backend gets the guarantee,
  within the limit above, and in-range results do not change. A solver that
  forms another overflowing quantity still fails (below).
- Each call measures the smallest subnormal exponent of the scalar for the
  floor (one bounded binary search over exact scaling); the recompute path
  measures the largest as well. No benchmark of this cost was run.
- The recompute path has Blue's limit: the medium bin stays finite for
  fewer than `2^(p - 1)` entries (`2^23` at `f32`).
- Not covered: the Hephaestus device norm delegates to `hephaestus-wgpu` and
  keeps the sum of squares. Probe runs at `f32` (`diag(2, 1)`, `b = 2^e (1,
  1)`) end `NonFinite` for CG (`e = 64`, `rho = dot(r, z)`), BiCGSTAB (`e =
  64` and `66`, `rho = dot(shadow, residual)`, by reading). LSQR forms its
  residual from the pivots of scaled rotations, so it converges on the same
  input.

## Overturning evidence

A measured slowdown of a Krylov solve attributable to the per-call floor, or
a Leto `norm_l2` operation with this contract, which moves the implementation
upstream.
