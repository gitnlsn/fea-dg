//! Modal coefficient storage, projection, and error norms.
//!
//! A solution is `n_elements * n_modes * N` coefficients laid out element-major,
//! then mode, then variable. The residual walks it one element at a time and
//! touches every mode and variable of that element together, so this ordering
//! keeps each element's whole state in one contiguous run.
//!
//! Projection is exact rather than approximate. Because the reference basis is
//! orthonormal and the elements affine, the mass matrix is `detJ * I`, so the L2
//! projection of `f` onto element `K` is
//!
//! ```text
//! c_m = (1 / detJ) * int_K f phi_m dx = sum_q w_q f(x_q) phi_m(q)
//! ```
//!
//! -- the `detJ` cancels against the one in the integral, leaving a plain
//! quadrature sum with no system to solve. If `f` is itself a polynomial of
//! degree at most `p`, this recovers it to machine precision.

use crate::mesh::dg_mesh::DgMesh;
use crate::reference::element::ReferenceElement;

/// Modal coefficients of a discrete field with `N` variables.
#[derive(Debug, Clone, PartialEq)]
pub struct Solution<const N: usize> {
    n_elements: usize,
    n_modes: usize,
    coefficients: Vec<f64>,
}

impl<const N: usize> Solution<N> {
    pub fn zeros(n_elements: usize, n_modes: usize) -> Self {
        Solution {
            n_elements,
            n_modes,
            coefficients: vec![0.0; n_elements * n_modes * N],
        }
    }

    /// Wraps an existing coefficient vector.
    ///
    /// # Panics
    /// If the length does not match `n_elements * n_modes * N`.
    pub fn from_coefficients(n_elements: usize, n_modes: usize, coefficients: Vec<f64>) -> Self {
        assert_eq!(
            coefficients.len(),
            n_elements * n_modes * N,
            "coefficient vector does not match the stated mesh and basis"
        );
        Solution {
            n_elements,
            n_modes,
            coefficients,
        }
    }

    pub fn n_elements(&self) -> usize {
        self.n_elements
    }

    pub fn n_modes(&self) -> usize {
        self.n_modes
    }

    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }

    pub fn coefficients_mut(&mut self) -> &mut [f64] {
        &mut self.coefficients
    }

    pub fn into_coefficients(self) -> Vec<f64> {
        self.coefficients
    }

    /// The `n_modes * N` coefficients of one element.
    pub fn element(&self, element: usize) -> &[f64] {
        let stride = self.n_modes * N;
        &self.coefficients[element * stride..(element + 1) * stride]
    }

    /// The L2 projection of `f` onto the discrete space.
    pub fn project<F>(mesh: &DgMesh, reference: &ReferenceElement, function: F) -> Self
    where
        F: Fn([f64; 2]) -> [f64; N],
    {
        let n_modes = reference.n_modes();
        let mut solution = Solution::zeros(mesh.n_elements(), n_modes);

        for element in 0..mesh.n_elements() {
            let stride = n_modes * N;
            let target = &mut solution.coefficients[element * stride..(element + 1) * stride];

            for point in 0..reference.n_volume_points() {
                let weight = reference.volume_weights()[point];
                let basis = reference.volume_basis(point);
                let value = function(mesh.map_to_physical(element, reference.volume_points()[point]));

                for mode in 0..n_modes {
                    let scale = weight * basis[mode];
                    for variable in 0..N {
                        target[mode * N + variable] += scale * value[variable];
                    }
                }
            }
        }

        solution
    }

    /// The field's value at a point, given the basis already evaluated there.
    #[inline]
    pub fn evaluate_with(&self, element: usize, basis: &[f64]) -> [f64; N] {
        let coefficients = self.element(element);
        let mut value = [0.0; N];
        for mode in 0..self.n_modes {
            let weight = basis[mode];
            for (variable, component) in value.iter_mut().enumerate() {
                *component += weight * coefficients[mode * N + variable];
            }
        }
        value
    }

    /// The field's value at a reference point of one element.
    pub fn evaluate_at_volume_point(&self, element: usize, reference: &ReferenceElement, point: usize) -> [f64; N] {
        self.evaluate_with(element, reference.volume_basis(point))
    }

    /// `int_Omega u dx`, per variable.
    pub fn integral(&self, mesh: &DgMesh, reference: &ReferenceElement) -> [f64; N] {
        let mut total = [0.0; N];
        for element in 0..mesh.n_elements() {
            let det = mesh.geometry(element).det_jacobian;
            for point in 0..reference.n_volume_points() {
                let scale = det * reference.volume_weights()[point];
                let value = self.evaluate_at_volume_point(element, reference, point);
                for variable in 0..N {
                    total[variable] += scale * value[variable];
                }
            }
        }
        total
    }

    /// `sqrt(int_Omega |u - exact|^2 dx)`, summed over every variable.
    ///
    /// Integrated with whatever rule `reference` carries. A benchmark should
    /// pass a reference element built at a higher quadrature degree than the
    /// solve used, so that the quadrature error in the norm sits well below the
    /// discretisation error being measured -- otherwise the rate flattens for a
    /// reason that has nothing to do with the scheme.
    pub fn l2_error<F>(&self, mesh: &DgMesh, reference: &ReferenceElement, exact: F) -> f64
    where
        F: Fn([f64; 2]) -> [f64; N],
    {
        let mut total = 0.0;
        for element in 0..mesh.n_elements() {
            let det = mesh.geometry(element).det_jacobian;
            for point in 0..reference.n_volume_points() {
                let scale = det * reference.volume_weights()[point];
                let value = self.evaluate_at_volume_point(element, reference, point);
                let truth = exact(mesh.map_to_physical(element, reference.volume_points()[point]));
                for variable in 0..N {
                    let difference = value[variable] - truth[variable];
                    total += scale * difference * difference;
                }
            }
        }
        total.sqrt()
    }

    /// The broken H1 seminorm of the error: the elementwise gradient error, with
    /// no contribution from jumps between elements.
    ///
    /// "Broken" because a discontinuous field has no global gradient. This is the
    /// norm DG convergence theory states its `O(h^p)` rate in.
    pub fn broken_h1_error<F>(&self, mesh: &DgMesh, reference: &ReferenceElement, exact_gradient: F) -> f64
    where
        F: Fn([f64; 2]) -> [[f64; 2]; N],
    {
        let mut total = 0.0;
        for element in 0..mesh.n_elements() {
            let geometry = mesh.geometry(element);
            for point in 0..reference.n_volume_points() {
                let scale = geometry.det_jacobian * reference.volume_weights()[point];
                let gradient = self.gradient_at_volume_point(element, mesh, reference, point);
                let truth = exact_gradient(mesh.map_to_physical(element, reference.volume_points()[point]));
                for variable in 0..N {
                    for dimension in 0..2 {
                        let difference = gradient[variable][dimension] - truth[variable][dimension];
                        total += scale * difference * difference;
                    }
                }
            }
        }
        total.sqrt()
    }

    /// The elementwise physical gradient of the discrete field at a volume
    /// quadrature point.
    ///
    /// This is the *differentiated polynomial*, not the LDG auxiliary variable.
    /// The two agree to the order of the scheme but are not the same object: the
    /// auxiliary one carries interface lifting terms, and an error norm should
    /// measure the field the solver produced, not a reconstruction of it.
    pub fn gradient_at_volume_point(
        &self,
        element: usize,
        mesh: &DgMesh,
        reference: &ReferenceElement,
        point: usize,
    ) -> [[f64; 2]; N] {
        let geometry = mesh.geometry(element);
        let grad_r = reference.volume_grad_r(point);
        let grad_s = reference.volume_grad_s(point);
        let coefficients = self.element(element);

        let mut gradient = [[0.0; 2]; N];
        for mode in 0..self.n_modes {
            let physical = geometry.physical_gradient(grad_r[mode], grad_s[mode]);
            for (variable, component) in gradient.iter_mut().enumerate() {
                let coefficient = coefficients[mode * N + variable];
                component[0] += coefficient * physical[0];
                component[1] += coefficient * physical[1];
            }
        }
        gradient
    }
}

#[cfg(test)]
mod projection {
    use super::*;
    use crate::mesh::dg_mesh::structured_rectangle;

    /// A polynomial of degree at most `p` lies in the degree-`p` space, so
    /// projecting it must reproduce it exactly rather than approximately. This
    /// is the sharpest statement available about the projection, and it fails
    /// immediately if the mass matrix is not the identity the crate assumes.
    #[test]
    fn projecting_a_polynomial_in_the_space_reproduces_it_exactly() {
        for degree in 1..=4 {
            let reference = ReferenceElement::new(degree);
            let mesh = structured_rectangle([-0.4, 0.6], [1.7, 1.1], 3, 2);

            // A polynomial of exactly the space's degree, with no symmetry that
            // a wrong basis could accidentally satisfy.
            let polynomial = |[x, y]: [f64; 2]| {
                let mut value = 0.7;
                for order in 1..=degree as i32 {
                    value += 1.3 * x.powi(order) - 0.9 * y.powi(order) + 0.4 * x * y.powi(order - 1);
                }
                [value]
            };

            let solution = Solution::<1>::project(&mesh, &reference, polynomial);
            let error = solution.l2_error(&mesh, &reference, polynomial);
            assert!(
                error < 1e-12,
                "p = {degree}: projection of an in-space polynomial has L2 error {error}"
            );
        }
    }

    /// The projection of a constant must be that constant everywhere, and its
    /// integral the constant times the area -- an independent check on the
    /// weights, the geometry, and the `detJ` cancellation together.
    #[test]
    fn the_integral_of_a_projected_constant_is_the_constant_times_the_area() {
        let reference = ReferenceElement::new(2);
        let mesh = structured_rectangle([0.0, 0.0], [2.0, 3.0], 4, 3);
        let solution = Solution::<1>::project(&mesh, &reference, |_| [4.5]);

        let integral = solution.integral(&mesh, &reference);
        assert!((mesh.area() - 6.0).abs() < 1e-13);
        assert!(
            (integral[0] - 4.5 * 6.0).abs() < 1e-12,
            "integral is {}, expected 27",
            integral[0]
        );
    }

    #[test]
    fn projection_error_falls_at_the_expected_rate_for_a_function_outside_the_space() {
        let degree = 2;
        let reference = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);
        let smooth = |[x, y]: [f64; 2]| [(3.0 * x).sin() * (2.0 * y).cos()];

        let mut previous: Option<(f64, f64)> = None;
        for cells in [4usize, 8, 16] {
            let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], cells, cells);
            let solution = Solution::<1>::project(&mesh, &reference, smooth);
            let error = solution.l2_error(&mesh, &reference, smooth);
            let h = mesh.max_diameter();

            if let Some((previous_h, previous_error)) = previous {
                let rate = (previous_error / error).ln() / (previous_h / h).ln();
                assert!(
                    rate > degree as f64 + 0.8,
                    "projection converged at rate {rate}, expected about {}",
                    degree + 1
                );
            }
            previous = Some((h, error));
        }
    }

    /// Multiple variables must not bleed into one another. A layout bug in the
    /// strides would be invisible with a single variable.
    #[test]
    fn variables_are_projected_independently() {
        let reference = ReferenceElement::new(2);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
        let solution =
            Solution::<3>::project(&mesh, &reference, |[x, y]| [x, y, x * y - 2.0]);

        let error = solution.l2_error(&mesh, &reference, |[x, y]| [x, y, x * y - 2.0]);
        assert!(error < 1e-13, "L2 error {error}");

        let integral = solution.integral(&mesh, &reference);
        assert!((integral[0] - 0.5).abs() < 1e-13);
        assert!((integral[1] - 0.5).abs() < 1e-13);
        assert!((integral[2] - (0.25 - 2.0)).abs() < 1e-13);
    }
}

#[cfg(test)]
mod gradients {
    use super::*;
    use crate::mesh::dg_mesh::structured_rectangle;

    /// The elementwise gradient of a projected polynomial must be the
    /// polynomial's own gradient, exactly. This exercises the whole chain --
    /// reference gradients, the inverse Jacobian, and the modal sum -- against an
    /// answer known in closed form.
    ///
    /// Swept over every monomial the space contains rather than one convenient
    /// polynomial, so no basis direction goes untested: a single test polynomial
    /// can be reproduced exactly while an individual mode is still wrong.
    #[test]
    fn the_elementwise_gradient_of_a_projected_monomial_is_exact() {
        for degree in 1..=4 {
            let reference = ReferenceElement::new(degree);
            let mesh = structured_rectangle([0.2, -0.5], [1.3, 2.2], 3, 3);

            for m in 0..=degree as i32 {
                for k in 0..=(degree as i32 - m) {
                    let field = move |[x, y]: [f64; 2]| [x.powi(m) * y.powi(k)];
                    let gradient = move |[x, y]: [f64; 2]| {
                        [[
                            if m == 0 { 0.0 } else { m as f64 * x.powi(m - 1) * y.powi(k) },
                            if k == 0 { 0.0 } else { k as f64 * x.powi(m) * y.powi(k - 1) },
                        ]]
                    };

                    let solution = Solution::<1>::project(&mesh, &reference, field);
                    let error = solution.broken_h1_error(&mesh, &reference, gradient);
                    assert!(
                        error < 1e-11,
                        "p = {degree}: gradient of x^{m} y^{k} has H1 error {error}"
                    );
                }
            }
        }
    }
}
