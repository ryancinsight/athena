use super::{
    Complex64, ComplexLassoWorkspace, ComplexRectangularOperator, ComplexWorkspaceError,
    LassoError, LassoMethod, LassoOptions, LassoReport, LassoState, Termination, ZERO, checked,
    complex_shrink,
};
use crate::complex::{
    execution::{norm, normalized},
    finite,
    workspace::filled,
};
use eunomia::NumericElement;

fn gradient_at(
    op: &impl ComplexRectangularOperator,
    rhs: &[Complex64],
    point: &[Complex64],
    image: &mut [Complex64],
    gradient: &mut [Complex64],
) -> Result<f64, LassoError> {
    op.apply(point, image)?;
    for (ax, b) in image.iter_mut().zip(rhs) {
        *ax -= *b;
    }
    let residual = checked(norm(image))?;
    op.apply_adjoint(image, gradient)?;
    if !gradient.iter().copied().all(finite) {
        return Err(LassoError::Numerical);
    }
    Ok(residual)
}

fn measure(
    point: &[Complex64],
    gradient: &[Complex64],
    residual: f64,
    lambda: f64,
    iterations: usize,
    lipschitz: f64,
) -> Result<LassoState, LassoError> {
    let mut nonzeros = 0;
    let mut kkt = 0.0_f64;
    let mut penalty = 0.0;
    for (&x, &g) in point.iter().zip(gradient) {
        let radius = checked(x.norm())?;
        let violation = if radius == 0.0 {
            (checked(g.norm())? - lambda).max(0.0)
        } else {
            nonzeros += 1;
            penalty += lambda * radius;
            // A subnormal norm can lose nearly all of its precision.
            // Recover the direction from a pair of order-one components.
            let phase = if radius.is_subnormal() {
                let scaled = normalized(x, x.re.abs().max(x.im.abs()));
                normalized(scaled, scaled.norm())
            } else {
                normalized(x, radius)
            };
            checked((g + phase.scale(lambda)).norm())?
        };
        kkt = kkt.max(violation);
    }
    let objective = checked(0.5 * residual * residual + penalty)?;
    Ok(LassoState {
        iterations,
        objective,
        residual,
        nonzeros,
        kkt,
        lipschitz,
    })
}

impl ComplexLassoWorkspace {
    /// Reserve all solve storage.
    ///
    /// # Errors
    /// Rejects zero dimensions and allocation failures.
    pub fn new(rows: usize, columns: usize) -> Result<Self, ComplexWorkspaceError> {
        if rows == 0 || columns == 0 {
            return Err(ComplexWorkspaceError::InvalidShape);
        }
        Ok(Self {
            base: filled(columns, ZERO)?,
            gradient: filled(columns, ZERO)?,
            trial: filled(columns, ZERO)?,
            delta: filled(columns, ZERO)?,
            image: filled(rows, ZERO)?,
        })
    }

    /// Heap payload reserved by the solver, excluding operator and caller buffers.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        [
            &self.base,
            &self.gradient,
            &self.trial,
            &self.delta,
            &self.image,
        ]
        .iter()
        .map(|v| v.capacity())
        .sum::<usize>()
            * size_of::<Complex64>()
    }

    // For a quadratic the majorization test reduces exactly to this norm
    // comparison. Applying A to the step avoids subtracting two large costs.
    fn search(
        &mut self,
        op: &impl ComplexRectangularOperator,
        lambda: f64,
        mut curvature: f64,
    ) -> Result<(f64, usize), LassoError> {
        for rejected in 0..=64 {
            let radius = checked(lambda / curvature)?;
            for (((x, d), &y), &g) in self
                .trial
                .iter_mut()
                .zip(&mut self.delta)
                .zip(&self.base)
                .zip(&self.gradient)
            {
                *x = complex_shrink(y - normalized(g, curvature), radius)?;
                *d = *x - y;
            }
            let length = checked(norm(&self.delta))?;
            op.apply(&self.delta, &mut self.image)?;
            if checked(norm(&self.image))?
                <= checked(<f64 as NumericElement>::sqrt(curvature) * length)?
            {
                return Ok((curvature, rejected));
            }
            curvature = checked(2.0 * curvature)?;
        }
        Err(LassoError::LineSearch)
    }

    fn validate(
        &mut self,
        op: &impl ComplexRectangularOperator,
        rhs: &[Complex64],
        solution: &[Complex64],
        options: LassoOptions,
    ) -> Result<f64, LassoError> {
        if op.rows() != self.image.len()
            || op.columns() != self.base.len()
            || rhs.len() != op.rows()
            || solution.len() != op.columns()
        {
            return Err(ComplexWorkspaceError::InvalidShape.into());
        }
        if !options.lambda.is_finite()
            || options.lambda < 0.0
            || !options.initial_lipschitz.is_finite()
            || options.initial_lipschitz <= 0.0
        {
            return Err(LassoError::InvalidParameter);
        }
        if !rhs.iter().chain(solution.iter()).copied().all(finite) {
            return Err(LassoError::Numerical);
        }
        op.apply_adjoint(rhs, &mut self.gradient)?;
        let mut scale = 0.0_f64;
        for g in &self.gradient {
            scale = scale.max(checked(g.norm())?);
        }
        checked(options.policy.threshold(scale))
    }

    /// Minimize from the supplied warm start. Pass a closure to stream the
    /// initial and all committed objective values, or `|_| {}` to discard them.
    /// Convergence requires the KKT test on the actual returned coefficients.
    /// Backtracking permits at most 64 doublings per step.
    ///
    /// # Errors
    /// Rejects invalid shapes, parameters, numerical failures, operator errors
    /// and failed line searches. The last accepted solution is preserved.
    pub fn solve(
        &mut self,
        op: &impl ComplexRectangularOperator,
        rhs: &[Complex64],
        solution: &mut [Complex64],
        options: LassoOptions,
        mut observe: impl FnMut(LassoState),
    ) -> Result<LassoReport, LassoError> {
        let LassoOptions {
            method,
            lambda,
            initial_lipschitz,
            policy,
        } = options;
        let threshold = self.validate(op, rhs, solution, options)?;
        self.base.copy_from_slice(solution);
        let initial = gradient_at(op, rhs, solution, &mut self.image, &mut self.gradient)?;
        let mut state = measure(
            solution,
            &self.gradient,
            initial,
            lambda,
            0,
            initial_lipschitz,
        )?;
        let mut backtracks = 0;
        let mut momentum = 1.0;
        let mut extrapolated = false;
        observe(state);
        let termination = loop {
            let last = state.iterations == policy.max_iterations();
            if (last || state.iterations.is_multiple_of(policy.check_interval()))
                && state.kkt <= threshold
            {
                break if state.iterations == 0 {
                    Termination::InitialResidual
                } else {
                    Termination::Converged
                };
            }
            if last {
                break Termination::MaxIterations;
            }
            if extrapolated {
                if !self.base.iter().copied().all(finite) {
                    return Err(LassoError::Numerical);
                }
                gradient_at(op, rhs, &self.base, &mut self.image, &mut self.gradient)?;
            }
            let (curvature, rejected) = self.search(op, lambda, state.lipschitz)?;
            backtracks += rejected;
            let residual = gradient_at(op, rhs, &self.trial, &mut self.image, &mut self.gradient)?;
            let next = measure(
                &self.trial,
                &self.gradient,
                residual,
                lambda,
                state.iterations + 1,
                curvature,
            )?;
            if self.trial == solution && self.base == solution && next.kkt > threshold {
                state.lipschitz = curvature;
                break Termination::Stagnated;
            }
            // Restart on an objective increase, keeping the accepted step
            // but discarding momentum before the next extrapolation.
            let beta = if method == LassoMethod::Fista && next.objective <= state.objective {
                let t =
                    0.5 * (1.0 + <f64 as NumericElement>::sqrt(1.0 + 4.0 * momentum * momentum));
                let beta = (momentum - 1.0) / t;
                momentum = t;
                beta
            } else {
                momentum = 1.0;
                0.0
            };
            extrapolated = beta != 0.0;
            for ((y, &new), &old) in self.base.iter_mut().zip(&self.trial).zip(solution.iter()) {
                *y = if beta == 0.0 {
                    new
                } else {
                    new + (new - old).scale(beta)
                };
            }
            solution.copy_from_slice(&self.trial);
            state = next;
            observe(state);
        };
        Ok(LassoReport {
            termination,
            state,
            threshold,
            backtracks,
        })
    }
}
