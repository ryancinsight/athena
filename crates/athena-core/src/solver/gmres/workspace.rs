use alloc::vec;
use alloc::vec::Vec;
use eunomia::NumericElement;

use crate::KrylovBackend;

/// Reusable restarted-GMRES vector and scalar workspace.
///
/// Construction performs every host and backend allocation and prepares the
/// reductions bound to the workspace vectors. A workspace can serve repeated
/// solves with the same vector length and restart width without allocating or
/// rebuilding accelerator dispatch resources.
///
/// The two Arnoldi vector sets are [`KrylovBackend::VectorBlock`]s rather than
/// `Vec<B::Vector>`, matching the scalar arrays beside them, which are already
/// flat [`Vec<B::Scalar>`] slices addressed by an index function.
/// Keeping the basis and the preconditioned basis in separate blocks is what
/// lets the recurrence hold one of each at once: blocks lend a single vector
/// at a time, so the disjointness the Arnoldi step needs is a field-level type fact.
pub struct GmresWorkspace<B: KrylovBackend, const RESTART: usize> {
    pub(super) residual: B::Vector,
    pub(super) work: B::Vector,
    pub(super) basis: B::VectorBlock,
    /// Absent from a workspace for unpreconditioned solves, whose
    /// preconditioned directions are the Arnoldi basis itself.
    pub(super) preconditioned_basis: Option<B::VectorBlock>,
    pub(super) residual_norm: B::PreparedNorm,
    pub(super) work_norm: B::PreparedNorm,
    pub(super) work_basis_dot: Vec<B::PreparedDot>,
    pub(super) hessenberg: Vec<B::Scalar>,
    pub(super) cosine: Vec<B::Scalar>,
    pub(super) sine: Vec<B::Scalar>,
    pub(super) transformed_residual: Vec<B::Scalar>,
    pub(super) coefficients: Vec<B::Scalar>,
    pub(super) permutation: Vec<usize>,
    len: usize,
}

impl<B: KrylovBackend, const RESTART: usize> GmresWorkspace<B, RESTART> {
    const VALID_RESTART: () = assert!(
        RESTART > 0 && RESTART < usize::MAX,
        "GMRES restart width must be in 1..usize::MAX"
    );

    /// Allocate a workspace for `len` unknowns.
    ///
    /// # Errors
    ///
    /// Returns the first backend allocation or reduction-preparation failure.
    ///
    /// # Panics
    ///
    /// Panics during monomorphization when `RESTART` is zero, or when its
    /// scalar workspace size cannot fit in `usize`.
    pub fn new(backend: &B, len: usize) -> Result<Self, B::Error> {
        let mut workspace = Self::new_unpreconditioned(backend, len)?;
        workspace.preconditioned_basis = Some(backend.allocate_block(RESTART, len)?);
        Ok(workspace)
    }

    /// Allocate a workspace for unpreconditioned solves of `len` unknowns.
    ///
    /// It holds `RESTART + 3` vectors where [`new`](Self::new) holds
    /// `2·RESTART + 3`. It serves only preconditioners whose
    /// [`Preconditioner::is_identity`](crate::Preconditioner::is_identity) is
    /// true, such as [`Identity`](crate::Identity). A solve with any other
    /// returns [`SolveError::DimensionMismatch`](crate::SolveError).
    ///
    /// # Errors
    ///
    /// As [`new`](Self::new).
    ///
    /// # Panics
    ///
    /// As [`new`](Self::new).
    pub fn new_unpreconditioned(backend: &B, len: usize) -> Result<Self, B::Error> {
        let () = Self::VALID_RESTART;
        let basis_len = RESTART
            .checked_add(1)
            .expect("invariant: restart width excludes usize::MAX");
        let hessenberg_len = basis_len
            .checked_mul(RESTART)
            .expect("invariant: GMRES scalar workspace size fits usize");

        let basis = backend.allocate_block(basis_len, len)?;
        let residual = backend.allocate(len)?;
        let work = backend.allocate(len)?;
        let residual_norm = backend.prepare_norm_l2(backend.view(&residual))?;
        let work_norm = backend.prepare_norm_l2(backend.view(&work))?;
        let mut work_basis_dot = Vec::with_capacity(basis_len);
        for index in 0..basis_len {
            work_basis_dot
                .push(backend.prepare_dot(backend.view(&work), backend.block_view(&basis, index))?);
        }

        Ok(Self {
            residual,
            work,
            basis,
            preconditioned_basis: None,
            residual_norm,
            work_norm,
            work_basis_dot,
            hessenberg: vec![B::Scalar::ZERO; hessenberg_len],
            cosine: vec![B::Scalar::ZERO; RESTART],
            sine: vec![B::Scalar::ZERO; RESTART],
            transformed_residual: vec![B::Scalar::ZERO; basis_len],
            coefficients: vec![B::Scalar::ZERO; RESTART],
            permutation: vec![0; RESTART],
            len,
        })
    }

    /// Workspace vector length.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Compile-time restart width.
    #[must_use]
    pub const fn restart_width(&self) -> usize {
        RESTART
    }

    /// Return whether this is a zero-length vector workspace.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub(super) fn reset_cycle(&mut self) {
        self.hessenberg.fill(B::Scalar::ZERO);
        self.cosine.fill(B::Scalar::ZERO);
        self.sine.fill(B::Scalar::ZERO);
        self.transformed_residual.fill(B::Scalar::ZERO);
        self.coefficients.fill(B::Scalar::ZERO);
    }

    pub(super) const fn hessenberg_index(row: usize, column: usize) -> usize {
        column * (RESTART + 1) + row
    }
}
