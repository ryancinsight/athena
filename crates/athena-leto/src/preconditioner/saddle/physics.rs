//! Typed physical parameters of a saddle-point preconditioner.
//!
//! The compatibility values are one metre squared per second and a unit
//! pressure-mass scale. Both coefficients are one, so the historical Schur
//! diagonal is unchanged.

use aequitas::systems::si::quantities::{Dimensionless, KinematicViscosity};
use eunomia::{NumericElement, RealField};

/// Viscosity and pressure-mass scale for a Schur approximation `S ≈ ν · s · M_p`.
///
/// `M_p` is the lumped pressure block already stored in the assembled matrix.
/// `ν` and `s` are converted to their coherent SI coefficients once, at
/// construction, and multiply that block. The matrices themselves stay raw
/// solver entries.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaddlePhysics<T> {
    /// Kinematic viscosity `ν`.
    ///
    /// TODO(aequitas#231): [`KinematicViscosity`] is still an untagged alias of
    /// thermal diffusivity, so a diffusivity is accepted here until aequitas
    /// tags the two apart.
    pub kinematic_viscosity: KinematicViscosity<T>,
    /// Dimensionless multiplier on the lumped pressure mass.
    pub pressure_mass_scale: Dimensionless<T>,
}

impl<T: NumericElement> SaddlePhysics<T> {
    /// `ν = 1 m²/s` and pressure-mass scale `1`.
    ///
    /// The Schur diagonal matches the historical, unscaled assembly.
    #[must_use]
    pub const fn compatibility() -> Self {
        Self {
            kinematic_viscosity: KinematicViscosity::from_base(<T as NumericElement>::ONE),
            pressure_mass_scale: Dimensionless::from_base(<T as NumericElement>::ONE),
        }
    }
}

impl<T: RealField> SaddlePhysics<T> {
    /// Coherent-SI product `ν · s` applied to a lumped pressure diagonal.
    #[must_use]
    pub fn schur_multiplier(self) -> T {
        self.kinematic_viscosity.into_base() * self.pressure_mass_scale.into_base()
    }
}

/// Number of velocity components in a component-major saddle system.
///
/// A bare `usize` next to the velocity and pressure counts can be swapped
/// with either of them. This newtype cannot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VelocityComponentCount(usize);

impl VelocityComponentCount {
    /// A positive component count.
    ///
    /// Zero is rejected by the component-block constructor, which would
    /// otherwise divide by it.
    #[must_use]
    pub const fn new(components: usize) -> Self {
        Self(components)
    }

    /// The historical three-dimensional Taylor–Hood count.
    #[must_use]
    pub const fn three_dimensional() -> Self {
        Self(3)
    }

    /// The component count.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0
    }
}
