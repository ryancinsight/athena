//! Circular radiation-pattern consumer for kwavers #1979 and #1980.
//! Analytic fixture with three active spherical harmonics, independent of
//! the unpublished December 21 study inputs. No focused-array policy change.
use athena_core::{
    AbsoluteTolerance, Complex64 as C, ComplexLassoWorkspace, ConvergencePolicy, LassoMethod,
    LassoOptions, RelativeTolerance, Termination,
};
use athena_leto::BorrowedComplexRectangularOperator;
use std::f64::consts::TAU;

const ZERO: C = C::new(0.0, 0.0);

fn phasor(angle: f64) -> C {
    C::new(angle.cos(), angle.sin())
}

// Fixed unnormalised harmonics for this test only. The three +1 columns
// have degrees 1, 3, 5. Include competing charges 0, -1 and +2.
fn modes(z: f64, azimuth: f64) -> [C; 6] {
    let u = z * z;
    let positive = phasor(azimuth).scale((1.0 - u).sqrt());
    [
        positive,
        positive.scale(5.0 * u - 1.0),
        positive.scale(21.0 * u * u - 14.0 * u + 1.0),
        C::new(1.0, 0.0),
        positive.conj(),
        positive * positive,
    ]
}

fn radiation_purity(coeff: &[C; 6]) -> f64 {
    // Evaluate the synthesized drive on the equator of a 32-element
    // ring. Independently propagate each drive to 128 far-field angles
    // at transverse wavenumber times radius = 1.7.
    let drives: Vec<_> = (0..32)
        .map(|i| {
            let theta = TAU * f64::from(i) / 32.0;
            let drive = modes(0.0, theta)
                .into_iter()
                .zip(coeff)
                .fold(ZERO, |s, (a, &x)| s + a * x);
            (theta, drive)
        })
        .collect();
    let mut projected = ZERO;
    let mut power = 0.0;
    for i in 0..128 {
        let phi = TAU * f64::from(i) / 128.0;
        let field = drives.iter().fold(ZERO, |s, &(theta, drive)| {
            s + drive * phasor(-1.7 * (phi - theta).cos())
        });
        projected += field * phasor(-phi);
        power += field.norm_sqr();
    }
    assert!(power / 128.0 > 1.0);
    projected.norm_sqr() / (128.0 * power)
}

#[test]
fn circular_charge_one_synthesis() {
    let mut matrix = Vec::new();
    let mut rhs = Vec::new();
    for i in -4..=4 {
        let z = f64::from(i) / 5.0;
        for j in 0..16 {
            let phi = TAU * f64::from(j) / 16.0;
            matrix.extend(modes(z, phi));
            // Independent polynomial target, not A times a coefficient vector.
            let u = z * z;
            rhs.push(phasor(phi).scale((1.0 - u).sqrt() * (1.0 + 0.2 * u + 0.5 * u * u)));
        }
    }
    let op = BorrowedComplexRectangularOperator::new(rhs.len(), 6, &matrix).expect("shape");
    let mut work = ComplexLassoWorkspace::new(rhs.len(), 6).expect("workspace");
    for method in [LassoMethod::Ista, LassoMethod::Fista] {
        let mut x = [ZERO; 6];
        let opts = LassoOptions {
            method,
            lambda: 0.001,
            initial_lipschitz: 64.0,
            policy: ConvergencePolicy::new(
                AbsoluteTolerance::from_residual_units(1e-10),
                RelativeTolerance::from_ratio(0.0),
                1000,
            )
            .expect("policy"),
        };
        let result = work.solve(&op, &rhs, &mut x, opts, |_| {}).expect("solve");
        assert_eq!(result.termination, Termination::Converged);
        assert_eq!(result.state.nonzeros, 3);
        assert_eq!(x[3..], [ZERO; 3]);
        // Match the constant, quadratic and quartic coefficients by hand,
        // allowing for the shrinkage bias.
        let fifth = 0.5 / 21.0;
        let third = (0.2 + 14.0 * fifth) / 5.0;
        for (&value, expected) in x.iter().zip([1.0 + third - fifth, third, fifth]) {
            assert!((value - C::new(expected, 0.0)).norm() < 5e-5);
        }
        let purity = radiation_purity(&x);
        assert!((purity - 1.0).abs() < 1e-12);
        println!("circular m=+1 {method:?} purity={purity:.12} {result:?}");
    }
}
