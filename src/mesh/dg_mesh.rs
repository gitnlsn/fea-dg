//! The solver's view of a triangular mesh.
//!
//! Ingest is deliberately through plain arrays -- `[x0, y0, x1, y1, ...]` and
//! `[i0, j0, k0, ...]`, the shape `FlatMesh` already exports -- so the solver
//! core does not depend on the mesher and every unit test can state its mesh
//! literally. The mesher adapter in [`super::flat_mesh`] is a thin wrapper over
//! this.
//!
//! Two things are established here that the rest of the crate then assumes.
//!
//! **Counter-clockwise winding.** `FlatMesh` preserves whatever winding the
//! triangulation kernel happened to hold, and roughly half of it is clockwise.
//! A clockwise element has a negative Jacobian determinant, which would flip the
//! sign of every volume integral and point every outward normal inward. Elements
//! are reordered on ingest rather than sign-corrected downstream, because a
//! single normalisation is checkable and a scattered `abs()` is not.
//!
//! **Affine geometry, computed once.** For straight-sided triangles the map
//! `x = v0 + r (v1 - v0) + s (v2 - v0)` is affine, so its Jacobian is constant
//! over the element. Storing `grad r` and `grad s` -- the rows of the inverse
//! Jacobian -- turns a physical gradient into
//! `grad_x phi = dphi/dr * grad r + dphi/ds * grad s`, two multiply-adds with no
//! per-point geometry at all.

use crate::mesh::faces::{build as build_faces, Face, NonManifoldEdge, LOCAL_EDGES};

use nlsn_delaunay::elements::vertex::Vertex;
use nlsn_delaunay::properties::orientation::{
    orientation_tol, Orientation, DEGENERATE_ELEMENT_EPS,
};

/// Per-element affine geometry, constant over the element.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElementGeometry {
    /// Determinant of the reference-to-physical Jacobian, equal to twice the
    /// element's area. Always positive, because winding is normalised.
    pub det_jacobian: f64,
    /// `grad_x r`, the first row of the inverse Jacobian.
    pub grad_r: [f64; 2],
    /// `grad_x s`, the second row of the inverse Jacobian.
    pub grad_s: [f64; 2],
    /// Centroid, in physical coordinates.
    pub centroid: [f64; 2],
    /// Inradius, `area / semiperimeter`. Used as the element size in the LDG
    /// penalty. The inradius is preferred to a diameter because it shrinks with
    /// the *thinnest* direction of a sliver, which is the direction that actually
    /// governs the penalty needed for stability.
    pub inradius: f64,
}

impl ElementGeometry {
    /// Physical gradient from reference derivatives.
    #[inline]
    pub fn physical_gradient(&self, d_dr: f64, d_ds: f64) -> [f64; 2] {
        [
            d_dr * self.grad_r[0] + d_ds * self.grad_s[0],
            d_dr * self.grad_r[1] + d_ds * self.grad_s[1],
        ]
    }
}

/// A triangular mesh with the topology and geometry a DG operator needs.
#[derive(Debug, Clone)]
pub struct DgMesh {
    coords: Vec<[f64; 2]>,
    elements: Vec<[u32; 3]>,
    geometry: Vec<ElementGeometry>,
    faces: Vec<Face>,
    boundary_faces: Vec<usize>,
}

impl DgMesh {
    /// Builds a mesh from interleaved coordinates and triangle connectivity.
    ///
    /// `coords` is `[x0, y0, x1, y1, ...]` and `connectivity` is
    /// `[i0, j0, k0, i1, j1, k1, ...]`, exactly `FlatMesh`'s layout.
    pub fn from_arrays(coords: &[f64], connectivity: &[u32]) -> Result<Self, MeshError> {
        if coords.len() % 2 != 0 {
            return Err(MeshError::OddCoordinateCount(coords.len()));
        }
        if connectivity.len() % 3 != 0 {
            return Err(MeshError::ConnectivityNotTriples(connectivity.len()));
        }
        if connectivity.is_empty() {
            return Err(MeshError::Empty);
        }

        let coords: Vec<[f64; 2]> = coords.chunks_exact(2).map(|pair| [pair[0], pair[1]]).collect();

        let mut elements: Vec<[u32; 3]> = Vec::with_capacity(connectivity.len() / 3);
        for (element, corners) in connectivity.chunks_exact(3).enumerate() {
            for &corner in corners {
                if corner as usize >= coords.len() {
                    return Err(MeshError::VertexOutOfRange {
                        element,
                        vertex: corner,
                        vertex_count: coords.len(),
                    });
                }
            }
            elements.push([corners[0], corners[1], corners[2]]);
        }

        let mut geometry = Vec::with_capacity(elements.len());
        for (index, corners) in elements.iter_mut().enumerate() {
            // The same tolerant, scale-invariant predicate the mesher uses to
            // decide an element is unusable, so the two crates cannot disagree
            // about which elements exist. It is backed by exact arithmetic, and
            // being a bound on the sine of the apex angle it means the same thing
            // whatever coordinates the drawing is in.
            let vertices: Vec<Vertex> = corners
                .iter()
                .map(|&corner| {
                    let [x, y] = coords[corner as usize];
                    Vertex::new(x, y)
                })
                .collect();

            match orientation_tol(
                &vertices[0],
                &vertices[1],
                &vertices[2],
                DEGENERATE_ELEMENT_EPS,
            ) {
                Orientation::Colinear => {
                    return Err(MeshError::DegenerateElement {
                        element: index,
                        corners: *corners,
                    })
                }
                // Swapping two corners flips the winding without moving any
                // vertex, so the element covers exactly the same region.
                Orientation::Clockwise => corners.swap(1, 2),
                Orientation::Counterclockwise => {}
            }

            geometry.push(geometry_of(&coords, corners));
        }

        let faces = build_faces(&coords, &elements)?;
        let boundary_faces = faces
            .iter()
            .enumerate()
            .filter(|(_, face)| face.is_boundary())
            .map(|(index, _)| index)
            .collect();

        Ok(DgMesh {
            coords,
            elements,
            geometry,
            faces,
            boundary_faces,
        })
    }

    pub fn n_elements(&self) -> usize {
        self.elements.len()
    }

    pub fn n_vertices(&self) -> usize {
        self.coords.len()
    }

    pub fn coords(&self) -> &[[f64; 2]] {
        &self.coords
    }

    /// Element connectivity, normalised to counter-clockwise winding.
    pub fn elements(&self) -> &[[u32; 3]] {
        &self.elements
    }

    pub fn geometry(&self, element: usize) -> &ElementGeometry {
        &self.geometry[element]
    }

    pub fn faces(&self) -> &[Face] {
        &self.faces
    }

    /// Indices into [`faces`](Self::faces) of the faces with only one element.
    pub fn boundary_faces(&self) -> &[usize] {
        &self.boundary_faces
    }

    /// Total area, as the sum of element areas.
    ///
    /// A conservation check for callers and the natural scale against which to
    /// judge an integral computed over the mesh.
    pub fn area(&self) -> f64 {
        self.geometry.iter().map(|g| g.det_jacobian / 2.0).sum()
    }

    /// Largest element diameter, the `h` a convergence rate is measured against.
    ///
    /// The longest edge rather than the inradius: convergence theory states its
    /// rates in terms of the diameter, and on unstructured meshes the two differ
    /// by an element-shape factor that would bias a fitted rate.
    pub fn max_diameter(&self) -> f64 {
        (0..self.n_elements())
            .map(|element| self.element_diameter(element))
            .fold(0.0, f64::max)
    }

    /// Longest edge of one element.
    pub fn element_diameter(&self, element: usize) -> f64 {
        let corners = self.elements[element];
        LOCAL_EDGES
            .iter()
            .map(|&(from, to)| {
                let a = self.coords[corners[from] as usize];
                let b = self.coords[corners[to] as usize];
                ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
            })
            .fold(0.0, f64::max)
    }

    /// Midpoint of a face, in physical coordinates.
    ///
    /// Taken from the left element, which every face has. The right element
    /// would give the same point up to rounding, and using one side
    /// consistently keeps boundary classification reproducible.
    pub fn face_midpoint(&self, face: usize) -> [f64; 2] {
        let face = &self.faces[face];
        let (from, to) = LOCAL_EDGES[face.left_edge as usize];
        let corners = self.elements[face.left as usize];
        let a = self.coords[corners[from] as usize];
        let b = self.coords[corners[to] as usize];
        [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]
    }

    /// Reference coordinates to physical coordinates, for one element.
    #[inline]
    pub fn map_to_physical(&self, element: usize, reference: [f64; 2]) -> [f64; 2] {
        let corners = self.elements[element];
        let v0 = self.coords[corners[0] as usize];
        let v1 = self.coords[corners[1] as usize];
        let v2 = self.coords[corners[2] as usize];
        let [r, s] = reference;
        [
            v0[0] + r * (v1[0] - v0[0]) + s * (v2[0] - v0[0]),
            v0[1] + r * (v1[1] - v0[1]) + s * (v2[1] - v0[1]),
        ]
    }
}

fn geometry_of(coords: &[[f64; 2]], corners: &[u32; 3]) -> ElementGeometry {
    let v0 = coords[corners[0] as usize];
    let v1 = coords[corners[1] as usize];
    let v2 = coords[corners[2] as usize];

    let (ax, ay) = (v1[0] - v0[0], v1[1] - v0[1]);
    let (bx, by) = (v2[0] - v0[0], v2[1] - v0[1]);
    let det = ax * by - bx * ay;

    // Inverse of [[ax, bx], [ay, by]], whose rows are grad r and grad s.
    let grad_r = [by / det, -bx / det];
    let grad_s = [-ay / det, ax / det];

    let perimeter = [(v0, v1), (v1, v2), (v2, v0)]
        .iter()
        .map(|(p, q)| ((q[0] - p[0]).powi(2) + (q[1] - p[1]).powi(2)).sqrt())
        .sum::<f64>();

    ElementGeometry {
        det_jacobian: det,
        grad_r,
        grad_s,
        centroid: [
            (v0[0] + v1[0] + v2[0]) / 3.0,
            (v0[1] + v1[1] + v2[1]) / 3.0,
        ],
        // area / semiperimeter, with area = det / 2.
        inradius: det / perimeter,
    }
}

/// Why a set of arrays could not become a mesh.
///
/// Hand-written rather than derived from `thiserror`: the workspace carries no
/// error-handling dependency, and its library half must keep building for
/// `wasm32-unknown-unknown` on a dependency set of two crates.
#[derive(Debug, Clone, PartialEq)]
pub enum MeshError {
    /// Coordinates are interleaved pairs, so an odd count cannot be split.
    OddCoordinateCount(usize),
    /// Connectivity is triangle triples.
    ConnectivityNotTriples(usize),
    /// A mesh with no elements has nothing to solve on.
    Empty,
    /// A corner index does not name a vertex.
    VertexOutOfRange {
        element: usize,
        vertex: u32,
        vertex_count: usize,
    },
    /// A triangle too thin to be an element: no meaningful gradient, and a
    /// singular element matrix downstream.
    DegenerateElement { element: usize, corners: [u32; 3] },
    /// More than two elements share an edge.
    NonManifold(NonManifoldEdge),
}

impl From<NonManifoldEdge> for MeshError {
    fn from(edge: NonManifoldEdge) -> Self {
        MeshError::NonManifold(edge)
    }
}

impl std::fmt::Display for MeshError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MeshError::OddCoordinateCount(count) => write!(
                formatter,
                "coordinates come in (x, y) pairs, but {count} values were given"
            ),
            MeshError::ConnectivityNotTriples(count) => write!(
                formatter,
                "triangle connectivity comes in triples, but {count} indices were given"
            ),
            MeshError::Empty => write!(formatter, "the mesh has no elements"),
            MeshError::VertexOutOfRange {
                element,
                vertex,
                vertex_count,
            } => write!(
                formatter,
                "element {element} names vertex {vertex}, but the mesh has {vertex_count}"
            ),
            MeshError::DegenerateElement { element, corners } => write!(
                formatter,
                "element {element} ({}, {}, {}) is too thin to be an element",
                corners[0], corners[1], corners[2]
            ),
            MeshError::NonManifold(edge) => write!(formatter, "{edge}"),
        }
    }
}

impl std::error::Error for MeshError {}

/// A uniform triangulation of a rectangle, for tests that need a mesh whose
/// every property is known in advance.
///
/// Each cell of an `nx` by `ny` grid is split along one diagonal, giving
/// `2 * nx * ny` elements and `4 * (nx + ny) / 2` boundary edges. Half the
/// elements come out clockwise on purpose, so that every test built on this
/// exercises the winding normalisation rather than assuming it away.
#[cfg(test)]
pub(crate) fn structured_rectangle(
    corner: [f64; 2],
    extent: [f64; 2],
    nx: usize,
    ny: usize,
) -> DgMesh {
    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1) * 2);
    for j in 0..=ny {
        for i in 0..=nx {
            coords.push(corner[0] + extent[0] * i as f64 / nx as f64);
            coords.push(corner[1] + extent[1] * j as f64 / ny as f64);
        }
    }

    let index = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut connectivity = Vec::with_capacity(nx * ny * 6);
    for j in 0..ny {
        for i in 0..nx {
            // The second triangle is listed clockwise deliberately; see above.
            connectivity.extend_from_slice(&[index(i, j), index(i + 1, j), index(i + 1, j + 1)]);
            connectivity.extend_from_slice(&[index(i, j), index(i, j + 1), index(i + 1, j + 1)]);
        }
    }

    DgMesh::from_arrays(&coords, &connectivity).expect("structured rectangle is a valid mesh")
}

#[cfg(test)]
mod affine_geometry {
    use super::*;

    /// The reference triangle mapped to itself must produce the identity, which
    /// pins the sign and scale of every geometric quantity at once.
    #[test]
    fn the_reference_triangle_maps_to_itself_with_identity_geometry() {
        let mesh = DgMesh::from_arrays(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &[0, 1, 2]).unwrap();
        let geometry = mesh.geometry(0);

        assert!((geometry.det_jacobian - 1.0).abs() < 1e-15);
        assert!((geometry.grad_r[0] - 1.0).abs() < 1e-15 && geometry.grad_r[1].abs() < 1e-15);
        assert!(geometry.grad_s[0].abs() < 1e-15 && (geometry.grad_s[1] - 1.0).abs() < 1e-15);
        assert!((geometry.centroid[0] - 1.0 / 3.0).abs() < 1e-15);
        assert!((geometry.centroid[1] - 1.0 / 3.0).abs() < 1e-15);
    }

    /// `grad r` and `grad s` are the rows of the inverse Jacobian, so pairing
    /// them against the columns -- the two edge vectors -- must give the
    /// identity. This is the definition, tested directly rather than through a
    /// consequence.
    #[test]
    fn the_stored_gradients_invert_the_edge_vectors() {
        let mesh = structured_rectangle([-0.7, 1.3], [2.4, 0.9], 3, 4);
        for element in 0..mesh.n_elements() {
            let corners = mesh.elements()[element];
            let v0 = mesh.coords()[corners[0] as usize];
            let v1 = mesh.coords()[corners[1] as usize];
            let v2 = mesh.coords()[corners[2] as usize];
            let first = [v1[0] - v0[0], v1[1] - v0[1]];
            let second = [v2[0] - v0[0], v2[1] - v0[1]];
            let geometry = mesh.geometry(element);

            let dot = |a: [f64; 2], b: [f64; 2]| a[0] * b[0] + a[1] * b[1];
            assert!((dot(geometry.grad_r, first) - 1.0).abs() < 1e-12);
            assert!(dot(geometry.grad_r, second).abs() < 1e-12);
            assert!(dot(geometry.grad_s, first).abs() < 1e-12);
            assert!((dot(geometry.grad_s, second) - 1.0).abs() < 1e-12);
        }
    }

    /// Half the elements of the structured mesh are supplied clockwise, so this
    /// asserts the normalisation actually ran rather than that the input was
    /// already well formed.
    #[test]
    fn clockwise_input_is_normalised_and_covers_the_same_region() {
        let clockwise = DgMesh::from_arrays(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0], &[0, 1, 2]).unwrap();
        assert!(clockwise.geometry(0).det_jacobian > 0.0);
        assert!((clockwise.area() - 0.5).abs() < 1e-15);

        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        assert!(mesh
            .geometry
            .iter()
            .all(|geometry| geometry.det_jacobian > 0.0));
        assert!(
            (mesh.area() - 1.0).abs() < 1e-14,
            "element areas sum to {}, not the rectangle's area",
            mesh.area()
        );
    }

    #[test]
    fn the_affine_map_sends_reference_corners_to_element_corners() {
        let mesh = structured_rectangle([0.3, -0.2], [1.1, 2.0], 2, 3);
        for element in 0..mesh.n_elements() {
            let corners = mesh.elements()[element];
            for (reference, corner) in [([0.0, 0.0], 0), ([1.0, 0.0], 1), ([0.0, 1.0], 2)] {
                let mapped = mesh.map_to_physical(element, reference);
                let expected = mesh.coords()[corners[corner] as usize];
                assert!((mapped[0] - expected[0]).abs() < 1e-14);
                assert!((mapped[1] - expected[1]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn the_inradius_matches_area_over_semiperimeter() {
        let mesh = DgMesh::from_arrays(&[0.0, 0.0, 3.0, 0.0, 0.0, 4.0], &[0, 1, 2]).unwrap();
        // The 3-4-5 right triangle: area 6, semiperimeter 6, inradius 1.
        assert!((mesh.geometry(0).inradius - 1.0).abs() < 1e-14);
    }
}

#[cfg(test)]
mod rejected_input {
    use super::*;

    #[test]
    fn an_odd_number_of_coordinates_is_rejected() {
        let error = DgMesh::from_arrays(&[0.0, 0.0, 1.0], &[0, 1, 2]).unwrap_err();
        assert_eq!(error, MeshError::OddCoordinateCount(3));
    }

    #[test]
    fn connectivity_that_is_not_triples_is_rejected() {
        let error = DgMesh::from_arrays(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &[0, 1]).unwrap_err();
        assert_eq!(error, MeshError::ConnectivityNotTriples(2));
    }

    #[test]
    fn a_corner_index_past_the_vertex_list_is_rejected() {
        let error = DgMesh::from_arrays(&[0.0, 0.0, 1.0, 0.0, 0.0, 1.0], &[0, 1, 7]).unwrap_err();
        assert_eq!(
            error,
            MeshError::VertexOutOfRange {
                element: 0,
                vertex: 7,
                vertex_count: 3,
            }
        );
    }

    /// A sliver is rejected on the same scale-invariant tolerance the mesher
    /// uses to refuse to emit one, so a mesh that survives export cannot then be
    /// rejected here for a reason the mesher did not apply.
    #[test]
    fn a_collinear_element_is_rejected() {
        let error =
            DgMesh::from_arrays(&[0.0, 0.0, 1.0, 0.0, 2.0, 1e-14], &[0, 1, 2]).unwrap_err();
        assert!(matches!(error, MeshError::DegenerateElement { element: 0, .. }));
    }

    #[test]
    fn an_empty_mesh_is_rejected() {
        assert_eq!(
            DgMesh::from_arrays(&[0.0, 0.0], &[]).unwrap_err(),
            MeshError::Empty
        );
    }

    #[test]
    fn an_edge_shared_by_three_elements_is_rejected() {
        // Three triangles fanning off the same base edge (0, 1).
        let coords = [0.0, 0.0, 1.0, 0.0, 0.5, 1.0, 0.5, -1.0, 1.5, 0.5];
        let connectivity = [0, 1, 2, 1, 0, 3, 0, 1, 4];
        let error = DgMesh::from_arrays(&coords, &connectivity).unwrap_err();
        assert!(matches!(
            error,
            MeshError::NonManifold(NonManifoldEdge {
                vertices: (0, 1),
                count: 3
            })
        ));
    }
}

#[cfg(test)]
mod face_topology {
    use super::*;
    use crate::reference::element::ReferenceElement;

    /// Every interior edge belongs to exactly two elements and every boundary
    /// edge to one, so `3 * elements = 2 * interior + boundary`. Checking the
    /// count this way catches a face list that dropped or duplicated entries
    /// without needing to know the mesh's shape.
    #[test]
    fn face_counts_satisfy_the_edge_count_identity() {
        for (nx, ny) in [(1, 1), (2, 2), (3, 5), (4, 4)] {
            let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], nx, ny);
            let boundary = mesh.boundary_faces().len();
            let interior = mesh.faces().len() - boundary;

            assert_eq!(3 * mesh.n_elements(), 2 * interior + boundary);
            // A rectangle split this way has two boundary edges per cell along
            // each side of the grid.
            assert_eq!(boundary, 2 * (nx + ny));
        }
    }

    #[test]
    fn normals_are_unit_length_and_point_away_from_the_left_element() {
        let mesh = structured_rectangle([-1.0, 0.5], [2.0, 1.5], 3, 3);
        for face in mesh.faces() {
            let normal = face.normal;
            let norm = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
            assert!((norm - 1.0).abs() < 1e-14, "normal is not a unit vector");

            // Walking from the edge's midpoint along the normal must move away
            // from the left element's centroid.
            let (from, to) = LOCAL_EDGES[face.left_edge as usize];
            let corners = mesh.elements()[face.left as usize];
            let a = mesh.coords()[corners[from] as usize];
            let b = mesh.coords()[corners[to] as usize];
            let midpoint = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let centroid = mesh.geometry(face.left as usize).centroid;
            let outward = (midpoint[0] - centroid[0]) * normal[0]
                + (midpoint[1] - centroid[1]) * normal[1];
            assert!(outward > 0.0, "normal points into the left element");
        }
    }

    /// The pairing the residual depends on: quadrature point `q` on the left and
    /// its partner on the right must be the same physical point. Asserted rather
    /// than assumed, because getting this wrong produces a scheme that still
    /// converges -- to the wrong answer -- on symmetric meshes.
    #[test]
    fn paired_quadrature_points_coincide_in_physical_space() {
        let element = ReferenceElement::new(3);
        let mesh = structured_rectangle([0.2, -0.4], [1.7, 2.1], 4, 3);

        for face in mesh.faces() {
            let Some(right) = face.right else { continue };
            assert!(
                face.right_reversed,
                "a counter-clockwise mesh must traverse each shared edge in opposite directions"
            );

            for point in 0..element.n_face_points() {
                let left_reference = element.face_points(face.left_edge as usize)[point];
                let partner = face.paired_point(point, element.n_face_points());
                let right_reference = element.face_points(face.right_edge as usize)[partner];

                let left_physical = mesh.map_to_physical(face.left as usize, left_reference);
                let right_physical = mesh.map_to_physical(right as usize, right_reference);

                assert!(
                    (left_physical[0] - right_physical[0]).abs() < 1e-13
                        && (left_physical[1] - right_physical[1]).abs() < 1e-13,
                    "face point {point}: {left_physical:?} on the left, {right_physical:?} on the right"
                );
            }
        }
    }

    /// Face lengths must reconstruct each element's perimeter, which is a
    /// different statement from "each length is right" -- it also checks that
    /// every local edge appears in the face list exactly once.
    #[test]
    fn face_lengths_sum_to_each_elements_perimeter() {
        let mesh = structured_rectangle([0.0, 0.0], [1.3, 0.7], 3, 2);
        let mut perimeters = vec![0.0; mesh.n_elements()];

        for face in mesh.faces() {
            perimeters[face.left as usize] += face.length;
            if let Some(right) = face.right {
                perimeters[right as usize] += face.length;
            }
        }

        for element in 0..mesh.n_elements() {
            let corners = mesh.elements()[element];
            let expected: f64 = LOCAL_EDGES
                .iter()
                .map(|&(from, to)| {
                    let a = mesh.coords()[corners[from] as usize];
                    let b = mesh.coords()[corners[to] as usize];
                    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
                })
                .sum();
            assert!(
                (perimeters[element] - expected).abs() < 1e-13,
                "element {element}: faces total {} against a perimeter of {expected}",
                perimeters[element]
            );
        }
    }

    /// Face ordering must not depend on hash iteration, which is the mesher's
    /// stated rule and the reason its own segment recovery once allocated
    /// without bound. Rebuilding the same mesh must give byte-identical faces.
    #[test]
    fn face_ordering_is_reproducible_across_builds() {
        for _ in 0..8 {
            let first = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
            let second = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
            assert_eq!(first.faces(), second.faces());
            assert_eq!(first.boundary_faces(), second.boundary_faces());
        }
    }
}
