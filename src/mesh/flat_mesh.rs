//! The mesher adapter.
//!
//! `FlatMesh` is already the layout this crate wants -- its own module doc says
//! it exists because "a discontinuous-Galerkin solver wants contiguous
//! per-element storage" -- so the adapter is a forwarding call, not a
//! conversion. It is kept as a separate module anyway, so that the dependency
//! direction is visible in one place and the solver core stays reachable without
//! going through the mesher.
//!
//! What the adapter cannot supply is boundary markers: `FlatMesh` carries none,
//! and neither does the triangulation it comes from. Boundary faces are
//! therefore classified geometrically, by
//! [`BoundaryMap::classify`](crate::mesh::boundary::BoundaryMap::classify).

use crate::mesh::dg_mesh::{DgMesh, MeshError};

use nlsn_delaunay::planar::mesh::FlatMesh;

impl DgMesh {
    /// Builds a solver mesh from the mesher's export.
    pub fn from_flat_mesh(mesh: &FlatMesh) -> Result<Self, MeshError> {
        DgMesh::from_arrays(&mesh.vertices, &mesh.triangles)
    }
}
