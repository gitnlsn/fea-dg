//! Precomputed reference-element tables.
//!
//! Because elements are straight-sided, the map from the reference triangle to
//! any physical element is affine, and the basis functions in physical space are
//! *the same reference functions composed with that map*. So every element in
//! the mesh sees identical basis values and identical reference gradients at its
//! quadrature points. Only the geometric Jacobian differs, and that is one
//! 2x2 matrix per element.
//!
//! This module evaluates the basis once and stores the result. The residual then
//! costs table lookups and multiplies, with no polynomial evaluation in the
//! inner loop at all -- which matters because a matrix-free conjugate gradient
//! applies the operator once per iteration, tens to hundreds of times per solve.
//!
//! Tables are stored flat and row-major, `[point][mode]`, because that is the
//! order the residual walks them: fixing a quadrature point and sweeping every
//! mode.

use crate::reference::dubiner::Dubiner;
use crate::reference::quadrature::{edges, triangle, EdgeRule, TriangleRule};

/// Basis values and gradients sampled at a fixed set of quadrature points on the
/// reference triangle and its three edges.
#[derive(Debug, Clone)]
pub struct ReferenceElement {
    degree: usize,
    n_modes: usize,
    volume: TriangleRule,
    faces: EdgeRule,
    /// `[point][mode]`, flattened.
    volume_basis: Vec<f64>,
    volume_grad_r: Vec<f64>,
    volume_grad_s: Vec<f64>,
    /// `face_basis[edge]` is `[point][mode]`, flattened.
    face_basis: [Vec<f64>; 3],
    /// `[corner][mode]`, flattened. The basis at the three corners of the
    /// reference triangle.
    vertex_basis: Vec<f64>,
}

/// The corners of the reference triangle, in the order the mesh lists an
/// element's vertices. `LOCAL_EDGES` runs `(0,1)`, `(1,2)`, `(2,0)` over these.
pub const REFERENCE_CORNERS: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];

impl ReferenceElement {
    /// Tables for a degree-`p` basis, with quadrature exact to `2p + 2`.
    ///
    /// The operator's own integrands reach degree `2p`: a face term pairs two
    /// degree-`p` traces, and a volume term pairs a degree-`p` flux with a
    /// degree-`p-1` gradient. Two extra degrees are carried because the *source*
    /// term is not a polynomial in general -- it is whatever the caller supplies,
    /// a sine in the benchmark -- and under-integrating it would show up as a
    /// floor on the convergence rate that looks exactly like a scheme bug.
    pub fn new(degree: usize) -> Self {
        Self::with_quadrature_degree(degree, 2 * degree + 2)
    }

    /// Tables with an explicit quadrature exactness degree.
    ///
    /// Exposed so a test can vary the rule while holding the basis fixed, which
    /// is how one distinguishes an under-integration artefact from a genuine
    /// discretisation error.
    ///
    /// # Panics
    /// If `quadrature_degree < 2 * degree`, which cannot integrate the mass
    /// matrix exactly and would silently break the orthonormality the solver
    /// assumes.
    pub fn with_quadrature_degree(degree: usize, quadrature_degree: usize) -> Self {
        assert!(
            quadrature_degree >= 2 * degree,
            "quadrature of degree {quadrature_degree} cannot integrate a degree-{degree} \
             mass matrix exactly; at least {} is required",
            2 * degree
        );

        let basis = Dubiner::new(degree);
        let n_modes = basis.len();
        let volume = triangle(quadrature_degree);
        let faces = edges(quadrature_degree);

        let mut volume_basis = vec![0.0; volume.len() * n_modes];
        let mut volume_grad_r = vec![0.0; volume.len() * n_modes];
        let mut volume_grad_s = vec![0.0; volume.len() * n_modes];

        // `gradient` writes two slices at once, and they live in different
        // buffers here, so they are staged through scratch rather than borrowed
        // simultaneously out of the flat tables.
        let mut scratch_dr = vec![0.0; n_modes];
        let mut scratch_ds = vec![0.0; n_modes];

        for (point, &[r, s]) in volume.points.iter().enumerate() {
            let span = point * n_modes..(point + 1) * n_modes;
            basis.evaluate(r, s, &mut volume_basis[span.clone()]);
            basis.gradient(r, s, &mut scratch_dr, &mut scratch_ds);
            volume_grad_r[span.clone()].copy_from_slice(&scratch_dr);
            volume_grad_s[span].copy_from_slice(&scratch_ds);
        }

        let face_basis = std::array::from_fn(|edge| {
            let mut table = vec![0.0; faces.len() * n_modes];
            for (point, &[r, s]) in faces.points[edge].iter().enumerate() {
                basis.evaluate(r, s, &mut table[point * n_modes..(point + 1) * n_modes]);
            }
            table
        });

        // The corners are not quadrature points and no integral needs them, but
        // a limiter does: it asks whether the reconstruction stays inside its
        // neighbours' range, and on a linear polynomial over a triangle the
        // extremes are at the corners. Tabulated here rather than evaluated per
        // element per stage because `Dubiner::evaluate` allocates.
        let mut vertex_basis = vec![0.0; 3 * n_modes];
        for (corner, &[r, s]) in REFERENCE_CORNERS.iter().enumerate() {
            basis.evaluate(r, s, &mut vertex_basis[corner * n_modes..(corner + 1) * n_modes]);
        }

        ReferenceElement {
            degree,
            n_modes,
            volume,
            faces,
            volume_basis,
            volume_grad_r,
            volume_grad_s,
            face_basis,
            vertex_basis,
        }
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    /// Modes in the basis: `(p+1)(p+2)/2`.
    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    /// Quadrature points inside the reference triangle.
    pub fn n_volume_points(&self) -> usize {
        self.volume.len()
    }

    /// Quadrature points along each edge.
    pub fn n_face_points(&self) -> usize {
        self.faces.len()
    }

    /// Volume weights on the reference triangle; they sum to `1/2`. A physical
    /// integral multiplies these by `detJ`.
    pub fn volume_weights(&self) -> &[f64] {
        &self.volume.weights
    }

    /// Reference positions of the volume points, needed when a source term or an
    /// exact solution has to be sampled in physical space.
    pub fn volume_points(&self) -> &[[f64; 2]] {
        &self.volume.points
    }

    /// Edge weights on `[-1, 1]`; they sum to `2`. A physical edge integral
    /// multiplies these by `length / 2`.
    pub fn face_weights(&self) -> &[f64] {
        &self.faces.weights
    }

    /// Reference positions of the points on one local edge.
    pub fn face_points(&self, edge: usize) -> &[[f64; 2]] {
        &self.faces.points[edge]
    }

    /// Every basis function at volume point `point`.
    pub fn volume_basis(&self, point: usize) -> &[f64] {
        &self.volume_basis[point * self.n_modes..(point + 1) * self.n_modes]
    }

    /// Every `dphi/dr` at volume point `point`.
    pub fn volume_grad_r(&self, point: usize) -> &[f64] {
        &self.volume_grad_r[point * self.n_modes..(point + 1) * self.n_modes]
    }

    /// Every `dphi/ds` at volume point `point`.
    pub fn volume_grad_s(&self, point: usize) -> &[f64] {
        &self.volume_grad_s[point * self.n_modes..(point + 1) * self.n_modes]
    }

    /// Every basis function at point `point` of local edge `edge`.
    /// The basis at one corner of the reference triangle.
    ///
    /// Corner `c` is the element's own vertex `c`, so the value there is
    /// `sum_m c_m * vertex_basis(c)[m]`. Used by the limiter, which needs the
    /// extremes of a linear reconstruction and finds them at the corners.
    pub fn vertex_basis(&self, corner: usize) -> &[f64] {
        &self.vertex_basis[corner * self.n_modes..(corner + 1) * self.n_modes]
    }

    pub fn face_basis(&self, edge: usize, point: usize) -> &[f64] {
        &self.face_basis[edge][point * self.n_modes..(point + 1) * self.n_modes]
    }
}

#[cfg(test)]
mod tables {
    use super::*;

    /// The tables must reproduce the property the solver depends on, using the
    /// stored weights rather than a freshly built rule -- this is what catches a
    /// quadrature degree that is adequate for the basis but was stored
    /// inconsistently with it.
    #[test]
    fn the_stored_volume_rule_still_gives_an_identity_mass_matrix() {
        for degree in 0..=5 {
            let element = ReferenceElement::new(degree);
            let n = element.n_modes();
            let mut mass = vec![0.0; n * n];

            for point in 0..element.n_volume_points() {
                let values = element.volume_basis(point);
                let weight = element.volume_weights()[point];
                for m in 0..n {
                    for k in 0..n {
                        mass[m * n + k] += weight * values[m] * values[k];
                    }
                }
            }

            for m in 0..n {
                for k in 0..n {
                    let expected = if m == k { 1.0 } else { 0.0 };
                    assert!(
                        (mass[m * n + k] - expected).abs() < 1e-12,
                        "p = {degree}: M[{m}][{k}] = {}",
                        mass[m * n + k]
                    );
                }
            }
        }
    }

    #[test]
    fn tables_agree_with_evaluating_the_basis_directly() {
        for degree in 0..=4 {
            let element = ReferenceElement::new(degree);
            let basis = Dubiner::new(degree);
            let n = element.n_modes();
            let (mut values, mut dr, mut ds) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);

            for point in 0..element.n_volume_points() {
                let [r, s] = element.volume_points()[point];
                basis.evaluate(r, s, &mut values);
                basis.gradient(r, s, &mut dr, &mut ds);
                for mode in 0..n {
                    assert!((element.volume_basis(point)[mode] - values[mode]).abs() < 1e-15);
                    assert!((element.volume_grad_r(point)[mode] - dr[mode]).abs() < 1e-15);
                    assert!((element.volume_grad_s(point)[mode] - ds[mode]).abs() < 1e-15);
                }
            }

            for edge in 0..3 {
                for point in 0..element.n_face_points() {
                    let [r, s] = element.face_points(edge)[point];
                    basis.evaluate(r, s, &mut values);
                    for mode in 0..n {
                        assert!((element.face_basis(edge, point)[mode] - values[mode]).abs() < 1e-15);
                    }
                }
            }
        }
    }

    /// Integrating the constant mode along each reference edge. The reference
    /// edges have lengths 1, sqrt(2), 1, and `phi_0 = sqrt(2)`, so the integrals
    /// are `sqrt(2)`, `2`, `sqrt(2)`. This pins the `length / 2` convention that
    /// the mesh will rely on.
    #[test]
    fn face_tables_integrate_the_constant_mode_to_the_edge_length() {
        let element = ReferenceElement::new(3);
        let lengths = [1.0, std::f64::consts::SQRT_2, 1.0];

        for edge in 0..3 {
            let integral: f64 = (0..element.n_face_points())
                .map(|point| element.face_weights()[point] * element.face_basis(edge, point)[0])
                .sum::<f64>()
                * lengths[edge]
                / 2.0;
            let expected = lengths[edge] * std::f64::consts::SQRT_2;
            assert!(
                (integral - expected).abs() < 1e-14,
                "edge {edge}: {integral} vs {expected}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "cannot integrate")]
    fn a_quadrature_too_coarse_for_the_mass_matrix_is_rejected() {
        ReferenceElement::with_quadrature_degree(3, 5);
    }
}
