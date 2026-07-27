//! Faces: the pairing of elements across their shared edges.
//!
//! A DG operator does most of its work on faces, so the topology it needs is
//! built once and stored explicitly rather than rediscovered per iteration. Each
//! face knows the element on each side, which local edge it is for each of them,
//! its outward normal, and its length.
//!
//! Two decisions here are load-bearing.
//!
//! **Determinism.** Faces are collected in a `BTreeMap` keyed on the sorted
//! vertex pair, not a `HashMap`. The mesher's own rule is that no decision path
//! may depend on hash iteration order -- it is what makes repeated runs
//! comparable, and it was the cause of a real unbounded-allocation bug there. The
//! same rule applies to a solver: face ordering fixes the order of floating-point
//! accumulation into the residual, so a hashed order would make results
//! irreproducible at the last few digits for no reason.
//!
//! **Which side is "left".** The element with the lower index. This is arbitrary
//! but it must be *stable*, because the LDG alternating flux takes `u` from one
//! side and `J` from the other; a switch that wandered between runs would change
//! the discretisation itself, not just the rounding.

use std::collections::BTreeMap;

/// Vertex indices of each local edge, in the convention
/// `e0 = (v0, v1)`, `e1 = (v1, v2)`, `e2 = (v2, v0)`.
///
/// This matches `Triangle::inner_edges` in the mesher, so both crates name the
/// same edge by the same index.
pub const LOCAL_EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

/// One face of the mesh: an interior edge shared by two elements, or a boundary
/// edge belonging to one.
#[derive(Debug, Clone, PartialEq)]
pub struct Face {
    /// The element the normal points away from.
    pub left: u32,
    /// Which local edge of `left` this is.
    pub left_edge: u8,
    /// The element on the other side, absent on a boundary face.
    pub right: Option<u32>,
    /// Which local edge of `right` this is. Meaningless when `right` is `None`.
    pub right_edge: u8,
    /// Whether the right element walks the shared edge in the opposite direction
    /// to the left one.
    ///
    /// On a consistently counter-clockwise mesh this is always true, and it is
    /// what lets quadrature point `q` on the left be paired with `n - 1 - q` on
    /// the right. It is computed from the vertex indices rather than assumed, so
    /// that a mesh violating the assumption produces a wrong-but-detectable
    /// pairing instead of silently reading the wrong points.
    pub right_reversed: bool,
    /// Unit normal, pointing out of `left`.
    pub normal: [f64; 2],
    /// Physical length of the edge.
    pub length: f64,
}

impl Face {
    pub fn is_boundary(&self) -> bool {
        self.right.is_none()
    }

    /// Index of the quadrature point on the right element that sits at the same
    /// physical position as point `point` on the left.
    ///
    /// # Panics
    /// If called on a boundary face, which has no right side.
    pub fn paired_point(&self, point: usize, points_per_face: usize) -> usize {
        debug_assert!(!self.is_boundary(), "a boundary face has no paired point");
        if self.right_reversed {
            points_per_face - 1 - point
        } else {
            point
        }
    }
}

/// Builds the face list from element connectivity and vertex coordinates.
///
/// `elements` must already be normalised to counter-clockwise winding; the
/// outward normal is derived from that assumption.
///
/// Returns the faces in `BTreeMap` key order -- sorted by the smaller vertex
/// index, then the larger -- which is deterministic and independent of the order
/// elements were visited.
pub fn build(
    coords: &[[f64; 2]],
    elements: &[[u32; 3]],
) -> Result<Vec<Face>, NonManifoldEdge> {
    // Value is the (element, local edge) pairs sharing this vertex pair. A
    // well-formed 2D mesh has one or two; anything else is non-manifold.
    let mut incident: BTreeMap<(u32, u32), Vec<(u32, u8)>> = BTreeMap::new();

    for (element, corners) in elements.iter().enumerate() {
        for (local, &(from, to)) in LOCAL_EDGES.iter().enumerate() {
            let (a, b) = (corners[from], corners[to]);
            let key = if a < b { (a, b) } else { (b, a) };
            incident
                .entry(key)
                .or_default()
                .push((element as u32, local as u8));
        }
    }

    let mut faces = Vec::with_capacity(incident.len());

    for (&(first, second), sharing) in &incident {
        match sharing.len() {
            1 | 2 => {}
            count => {
                return Err(NonManifoldEdge {
                    vertices: (first, second),
                    count,
                })
            }
        }

        // Lower element index is the left side. `sharing` is built by walking
        // elements in order, so it is already sorted, but sorting is not relied
        // upon implicitly.
        let (left, left_edge) = *sharing.iter().min().expect("at least one incident element");
        let opposite = sharing.iter().find(|&&entry| entry != (left, left_edge));

        let (from, to) = LOCAL_EDGES[left_edge as usize];
        let start = coords[elements[left as usize][from] as usize];
        let end = coords[elements[left as usize][to] as usize];
        let along = [end[0] - start[0], end[1] - start[1]];
        let length = (along[0] * along[0] + along[1] * along[1]).sqrt();

        // On a counter-clockwise element the interior lies to the left of the
        // edge's direction of travel, so rotating the direction clockwise by a
        // quarter turn points outward.
        let normal = [along[1] / length, -along[0] / length];

        let (right, right_edge, right_reversed) = match opposite {
            None => (None, 0, false),
            Some(&(element, edge)) => {
                let (other_from, _) = LOCAL_EDGES[edge as usize];
                let other_start = elements[element as usize][other_from];
                // Reversed exactly when the right element starts where the left
                // one finishes.
                let reversed = other_start == elements[left as usize][to];
                (Some(element), edge, reversed)
            }
        };

        faces.push(Face {
            left,
            left_edge,
            right,
            right_edge,
            right_reversed,
            normal,
            length,
        });
    }

    Ok(faces)
}

/// More than two elements claim the same edge, so the mesh is not a manifold and
/// no face pairing exists.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonManifoldEdge {
    /// The offending vertex pair, smaller index first.
    pub vertices: (u32, u32),
    /// How many elements claimed it.
    pub count: usize,
}

impl std::fmt::Display for NonManifoldEdge {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "edge ({}, {}) is shared by {} elements; a 2D mesh allows at most 2",
            self.vertices.0, self.vertices.1, self.count
        )
    }
}

impl std::error::Error for NonManifoldEdge {}
