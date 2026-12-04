# 1. Convergence Policy

An iterative solver produces a sequence, not an answer. Deciding which element
of that sequence to hand back is a separate question from computing it, and
this chapter is about that question alone. It comes first because every solver
in Part II shares one stopping rule.

## What you can and cannot measure

What you want to be small is the **error** \\(e_k = x_\star - x_k\\). You cannot
compute it, because \\(x_\star\\) is what you are looking for. What you can
compute is the **residual** \\(r_k = b - A x_k\\), and the two are related by

\\[
e_k = A^{-1} r_k .
\\]

Taking norms and inserting \\(b = A x_\star\\) gives the bound that governs every
convergence test:

\\[
\frac{\\|e_k\\|}{\\|x_\star\\|} \le \kappa(A)\, \frac{\\|r_k\\|}{\\|b\\|},
\qquad \kappa(A) = \\|A\\|\\,\\|A^{-1}\\| .
\\]

A small residual therefore guarantees a small error only to the extent that
\\(A\\) is well conditioned. On a problem with \\(\kappa(A) = 10^8\\), a relative
residual of \\(10^{-10}\\) buys two correct digits, not ten. This is not a defect
of the solver; a residual is a *backward* error statement — \\(x_k\\) solves a
nearby problem exactly — and turning it into a forward error costs a factor of
\\(\kappa\\). Athena reports residuals, and this inequality is how you translate
one into a claim about your solution.

## The threshold

`ConvergencePolicy` combines an absolute and a relative tolerance:

\\[
\text{converged} \iff \\|r_k\\|_2 \le \max(\tau_{\text{abs}},\ \tau_{\text{rel}} \\|b\\|_2).
\\]

Both terms are needed and each covers the other's failure. A purely relative
test is scale invariant, which is what you normally want, but it is unreachable
when \\(b = 0\\): the threshold collapses to zero and no floating-point residual
attains it. A purely absolute test is a statement in the units of your problem,
which makes it meaningful for a physical residual but wrong the moment someone
rescales the system — the same solve in millimetres and metres would stop at
different accuracies. Taking the larger of the two gives a test that tracks the
problem's scale and still terminates on the degenerate case.

The policy is validated at construction: negative or non-finite tolerances, a
zero iteration budget, and a zero check interval are rejected with a specific
`InvalidConvergencePolicy` reason rather than producing a solver that cannot
stop. See [Example: Convergence Policy](examples/convergence_policy.md).

## Estimated and true residuals

Some methods carry a residual estimate that falls out of the recurrence for
free. GMRES is the clearest case: for a full-column-rank reduced factor,
its Givens rotations leave the norm of the minimised residual in a scalar.
A deficient factor can have inconsistent zero rows, so its final transformed
component alone is insufficient. Trusting it is
tempting and wrong. The estimate is the residual of the *recurrence*, which
drifts from the residual of the *system* as rounding accumulates, and the drift
is in the optimistic direction — the estimate keeps falling after the true
residual has levelled off.

Athena therefore recomputes \\(b - A x\\) explicitly before declaring
convergence, in every solver. The estimate is still used, for the inner loop:
recomputing costs an extra operator application and, on a GPU, a
device-to-host synchronisation to read the scalar back, so it is done at
restart boundaries and at prospective convergence rather than every iteration.
The `check_interval` on the policy exposes that trade to the caller.

GMRES observers receive recurrence estimates inside a cycle and the explicitly
checked original residual at terminal cycle checks. A breakdown does not emit
an impossible zero estimate before the checked nonzero residual.

## When the residual stops falling

A threshold and an iteration cap describe two of the ways a solve can end.
There is a third, and it is common enough on hard problems to deserve its own
terminal value: the residual stops improving while remaining above the
threshold. Reporting that as "budget exhausted" would conflate it with a solve
that was converging steadily and merely needed more iterations, and the two
call for opposite responses — raise the cap, versus change the preconditioner
or the method.

Detecting it needs a scale. Two residuals differing by less than the accuracy
with which either was computed have not been shown to differ at all, so the
scale is the accuracy of the residual evaluation itself. Athena publishes it as
`residual_noise_floor`:

\\[
\eta = \sqrt{n}\, \varepsilon\, \\|b\\|_2 .
\\]

Two features of that expression are deliberate.

It is **absolute, and proportional to \\(\\|b\\|\\)** rather than to the current
residual. Forming \\(b - A x\\) in floating point incurs a componentwise error
of order \\(u(|b - A x| + N_A |A| |x|)\\), with \\(N_A\\) the largest number of
nonzeros in a row (Carson and Demmel, *A Residual Replacement Strategy for
Improving the Maximum Attainable Accuracy of s-step Krylov Subspace Methods*,
UCB/EECS-2012-197, eq. (4.9)--(4.10); the same form is in Higham, *Accuracy
and Stability of Numerical Algorithms*, 2nd ed., at a section recalled as §7.1
and not checked against the text). Near convergence \\(\\|r\\| \ll \\|b\\|\\), so a
floor expressed relative to \\(\\|r\\|\\) would understate the uncertainty by
exactly the factor \\(\\|b\\| / \\|r\\|\\).

Using \\(\\|b\\|\\) as the scale assumes \\(\\| |A| |x| \\| \approx \\|b\\|\\),
which holds when \\(A x\\) does not cancel. In general
\\(\\|b\\| = \\|A x\\| \le \\| |A| |x| \\|\\), and \\(\eta\\) understates the
evaluation error by the ratio \\(\\| |A| |x| \\| / \\|b\\|\\). For symmetric
positive definite \\(A\\) the ratio is at most \\(\\| |A| \\|_2 / \lambda_{\min}\\),
because \\(\\| |A| |x| \\| \le \\| |A| \\|_2 \\|x\\|\\) and
\\(\\|A x\\| \ge \lambda_{\min} \\|x\\|\\). For the order-62 stiffness matrix,
whose \\(|A|\\) and \\(A\\) share the largest eigenvalue
\\(2 + 2 \cos(\pi / 63)\\), that bound is the condition number
\\(\kappa \approx 1.61 \times 10^3\\), and the ratio approaches it only as
\\(x\\) aligns with the lowest eigenvector. At
\\(t_i = i / 63\\) the ratio is 22 for \\(x = 1\\), 18 for \\(t\\), 14 for
\\(t^2\\), 15 for \\(\cos \pi t\\), \\(1.46 \times 10^3\\) for \\(t (1 - t)\\),
the solution of the CG stall test's uniform load, and \\(1.61 \times 10^3\\) for
\\(\sin \pi t\\) (evaluated in `f64`). The CG stall test in
the [CG chapter](cg.md) does not use \\(\eta\\) for this reason; it compares the
measured residuals with the caller's threshold.

It uses \\(\sqrt{n}\\), not \\(n\\). The worst-case bound for summing \\(n\\)
terms sequentially is \\(nu\\) (Higham, Lemma 3.1; locator recalled), but that is
attained only when every rounding error carries the same sign, and the
summands inside a Euclidean norm are squares of one sign, which removes the
cancellation the worst case relies on. The statistical \\(\sqrt{n}u\\) of Higham
§3.1 (locator recalled) is used instead. The
practical difference is decisive: at \\(n = 10^8\\) in single precision the
worst-case form gives \\(n\varepsilon \approx 12\\), a "floor" larger than any
residual, which would declare every large single-precision system stagnant
while its residual still carried three correct digits.

This is an estimate of the evaluation error, not a bound on it. An adversarial
rounding pattern can exceed it by up to \\(\sqrt{n}\\), and the derivation
assumes the backend accumulates in the scalar's own precision. A backend that
accumulates pairwise is bounded more tightly, so the floor stays conservative
for it.

## The terminal conditions

`Termination` is the complete list of ways a solve ends. `converged()` is true
for exactly the first three.

| Value | Meaning |
| --- | --- |
| `InitialResidual` | the initial guess already met the threshold |
| `Converged` | a recomputed residual met the threshold |
| `NormalEquations` | LSQR found the least-squares optimum of an inconsistent system |
| `MaxIterations` | the budget ran out before a recomputed residual met the threshold |
| `Stagnated` | a restart cycle reduced the residual by at most \\(\eta\\), or CG's true residual stalled above the threshold after its recurrence residual met it |
| `Diverged` | the residual exceeded its initial value by more than \\(\eta\\) |
| `Breakdown` | a recurrence denominator was numerically zero |
| `NonPositiveCurvature` | CG met a direction violating its SPD contract |
| `NonFinite` | a residual or recurrence coefficient became non-finite, or a solution entry was non-finite at a converged exit, which every solver checks before it reports `InitialResidual`, `Converged` or `NormalEquations` |

None of these is an error in the `Result` sense. Which condition a legitimate
solve reached is domain information the caller branches on, so it is returned in
the `SolveReport` value; `SolveError` is reserved for a dimension mismatch or a
backend failure, which mean the call itself could not be carried out. The report
is `#[must_use]`, because discarding it is the one way a non-converged
termination gets accepted silently.

Branch on `converged()` rather than on a specific variant when the question is
"did this work". New terminal conditions get added — `Stagnated` and `Diverged`
are recent — and `converged()` classifies them correctly without a change at the
call site.

## References

- Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM,
  2002, for summation error and residual bounds for computed solutions; the
  locators §3.1 and §7.1 used above are recalled, not checked against the text.
- Barrett et al., *Templates for the Solution of Linear Systems*, §4.2, on
  stopping criteria and the condition-number factor between residual and error.
  <https://www.netlib.org/templates/templates.html>
- ADR 0004, `docs/adr/0004-derived-progress-termination.md`, for the stagnation
  and divergence decision and the alternatives rejected.
