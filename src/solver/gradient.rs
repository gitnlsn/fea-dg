//! The LDG auxiliary solve: recovering `q = grad u` in the discrete space.
//!
//! The whole point of LDG is that `q` is not obtained by differentiating the
//! polynomial. It is obtained by solving the *same weak form* the conservation
//! equation uses, applied to the trivial flux `u`:
//!
//! ```text
//! int_K q . tau  =  - int_K u div tau  +  oint_dK uhat tau . n
//! ```
//!
//! which, componentwise against the basis, is
//!
//! ```text
//! detJ * qhat[m][v][d]  =  - int_K u_v dphi_m/dx_d  +  oint_dK uhat_v n_d phi_m
//! ```
//!
//! The mass matrix is `detJ * I`, so recovering `q` costs one scalar divide --
//! no system, no factorisation. That is the reason this scheme needs no linear
//! algebra library despite carrying an auxiliary variable.
//!
//! Differentiating the polynomial elementwise would have been cheaper and is
//! wrong: it ignores the jumps between elements entirely, so the resulting
//! operator is inconsistent for diffusion and its solution does not converge.
//! The interface term `oint uhat n phi` is what carries information across an
//! element boundary, and it is the only place it can enter.
//!
//! ## The alternating flux
//!
//! `uhat` is taken wholly from one side of each face -- never averaged. The
//! partner choice, taking `Jhat` wholly from the *other* side, is what makes the
//! pair stable and keeps the stencil compact. Which side is "one side" is fixed
//! by [`Face::left`](crate::mesh::faces::Face::left), the lower element index:
//! arbitrary, but deterministic, and it must be, because a switch that varied
//! between runs would change the discretisation rather than merely its rounding.

use crate::mesh::boundary::{BoundaryCondition, BoundaryMap};
use crate::mesh::dg_mesh::DgMesh;
use crate::reference::element::ReferenceElement;

/// Index of variable `variable`, dimension `dimension`, mode `mode` of element
/// `element` in a gradient coefficient vector.
#[inline]
pub fn gradient_index<const N: usize>(
    n_modes: usize,
    element: usize,
    mode: usize,
    variable: usize,
    dimension: usize,
) -> usize {
    (((element * n_modes) + mode) * N + variable) * 2 + dimension
}

/// Index of variable `variable`, mode `mode` of element `element` in a solution
/// coefficient vector.
#[inline]
pub fn solution_index<const N: usize>(
    n_modes: usize,
    element: usize,
    mode: usize,
    variable: usize,
) -> usize {
    ((element * n_modes) + mode) * N + variable
}

/// Length of a gradient coefficient vector.
pub fn gradient_length<const N: usize>(n_elements: usize, n_modes: usize) -> usize {
    n_elements * n_modes * N * 2
}

/// Evaluates a field at a point from its coefficients and the basis there.
#[inline]
pub fn trace<const N: usize>(
    coefficients: &[f64],
    n_modes: usize,
    element: usize,
    basis: &[f64],
) -> [f64; N] {
    let mut value = [0.0; N];
    for mode in 0..n_modes {
        let weight = basis[mode];
        let base = solution_index::<N>(n_modes, element, mode, 0);
        for (variable, component) in value.iter_mut().enumerate() {
            *component += weight * coefficients[base + variable];
        }
    }
    value
}

/// Evaluates a gradient field at a point from its coefficients and the basis.
#[inline]
pub fn gradient_trace<const N: usize>(
    coefficients: &[f64],
    n_modes: usize,
    element: usize,
    basis: &[f64],
) -> [[f64; 2]; N] {
    let mut value = [[0.0; 2]; N];
    for mode in 0..n_modes {
        let weight = basis[mode];
        let base = gradient_index::<N>(n_modes, element, mode, 0, 0);
        for (variable, component) in value.iter_mut().enumerate() {
            component[0] += weight * coefficients[base + variable * 2];
            component[1] += weight * coefficients[base + variable * 2 + 1];
        }
    }
    value
}

/// Recovers `q = grad u` into `out`.
///
/// `include_data` selects whether inhomogeneous Dirichlet data contributes. The
/// operator is applied twice with different answers -- once with data, to build
/// the right-hand side, and once without, to give conjugate gradient a linear
/// operator -- and the split has to happen here as well as in the main pass,
/// because Dirichlet data enters `uhat` before it ever reaches a flux.
///
/// # Panics
/// If `out` is not `gradient_length::<N>(n_elements, n_modes)` long.
#[allow(clippy::too_many_arguments)]
pub fn recover<const N: usize>(
    mesh: &DgMesh,
    reference: &ReferenceElement,
    solution: &[f64],
    boundary_map: &BoundaryMap,
    conditions: &[&dyn BoundaryCondition<N>],
    include_data: bool,
    time: f64,
    out: &mut [f64],
) {
    let n_modes = reference.n_modes();
    assert_eq!(
        out.len(),
        gradient_length::<N>(mesh.n_elements(), n_modes),
        "gradient buffer does not match the mesh and basis"
    );
    out.fill(0.0);

    // Volume term: -int_K u dphi_m/dx_d.
    for element in 0..mesh.n_elements() {
        let geometry = mesh.geometry(element);
        for point in 0..reference.n_volume_points() {
            let weight = reference.volume_weights()[point] * geometry.det_jacobian;
            let basis = reference.volume_basis(point);
            let value = trace::<N>(solution, n_modes, element, basis);
            let grad_r = reference.volume_grad_r(point);
            let grad_s = reference.volume_grad_s(point);

            for mode in 0..n_modes {
                let physical = geometry.physical_gradient(grad_r[mode], grad_s[mode]);
                let base = gradient_index::<N>(n_modes, element, mode, 0, 0);
                for variable in 0..N {
                    let scale = -weight * value[variable];
                    out[base + variable * 2] += scale * physical[0];
                    out[base + variable * 2 + 1] += scale * physical[1];
                }
            }
        }
    }

    // Interface term: +oint_dK uhat n_d phi_m, scattered to both sides at once.
    let mut boundary_index = 0;
    for face in mesh.faces() {
        let scale_base = face.length / 2.0;
        let left = face.left as usize;
        let is_boundary = face.is_boundary();

        for point in 0..reference.n_face_points() {
            let weight = reference.face_weights()[point] * scale_base;
            let basis_left = reference.face_basis(face.left_edge as usize, point);
            let interior = trace::<N>(solution, n_modes, left, basis_left);

            let (upwind, basis_right, right) = if let Some(right) = face.right {
                let partner = face.paired_point(point, reference.n_face_points());
                let basis_right = reference.face_basis(face.right_edge as usize, partner);
                // Alternating: uhat comes wholly from the left side.
                (interior, Some(basis_right), Some(right as usize))
            } else {
                let condition = conditions[boundary_map.tag(boundary_index) as usize];
                let (alpha, beta) = condition.coefficients();
                let prescribed = if include_data {
                    let position = mesh.map_to_physical(
                        left,
                        reference.face_points(face.left_edge as usize)[point],
                    );
                    condition.value(position, face.normal, time)
                } else {
                    [0.0; N]
                };

                let mut upwind = interior;
                for variable in 0..N {
                    // Dirichlet is the only condition that prescribes u itself;
                    // Neumann and Robin constrain the flux, leaving the trace to
                    // come from inside the element.
                    if beta[variable] == 0.0 {
                        upwind[variable] = prescribed[variable] / alpha[variable];
                    }
                }
                (upwind, None, None)
            };

            for mode in 0..n_modes {
                let left_weight = weight * basis_left[mode];
                let base = gradient_index::<N>(n_modes, left, mode, 0, 0);
                for variable in 0..N {
                    let flux = left_weight * upwind[variable];
                    out[base + variable * 2] += flux * face.normal[0];
                    out[base + variable * 2 + 1] += flux * face.normal[1];
                }
            }

            if let (Some(right), Some(basis_right)) = (right, basis_right) {
                for mode in 0..n_modes {
                    // The right element's outward normal is the negation of the
                    // stored one, which is what turns this into a subtraction.
                    let right_weight = weight * basis_right[mode];
                    let base = gradient_index::<N>(n_modes, right, mode, 0, 0);
                    for variable in 0..N {
                        let flux = right_weight * upwind[variable];
                        out[base + variable * 2] -= flux * face.normal[0];
                        out[base + variable * 2 + 1] -= flux * face.normal[1];
                    }
                }
            }
        }

        if is_boundary {
            boundary_index += 1;
        }
    }

    // The mass matrix is detJ * I, so the solve is one divide per coefficient.
    for element in 0..mesh.n_elements() {
        let inverse = 1.0 / mesh.geometry(element).det_jacobian;
        let stride = n_modes * N * 2;
        for entry in &mut out[element * stride..(element + 1) * stride] {
            *entry *= inverse;
        }
    }
}

#[cfg(test)]
mod ldg_gradient {
    use super::*;
    use crate::mesh::boundary::Dirichlet;
    use crate::mesh::dg_mesh::structured_rectangle;
    use crate::solver::solution::Solution;

    /// For a polynomial of degree at most `p`, the LDG auxiliary variable must
    /// equal the true gradient exactly -- the interface terms and the volume
    /// term cancel to leave differentiation.
    ///
    /// This is the strongest statement available about half the operator, and it
    /// isolates it: a sign error in the interface term shows up here, before the
    /// full solve exists to hide it behind a plausible-looking answer.
    /// Swept over every monomial the space contains: a single test polynomial
    /// can come out right while an individual basis direction is still wrong.
    #[test]
    fn the_auxiliary_variable_reproduces_the_gradient_of_an_in_space_polynomial() {
        for degree in 1..=4 {
            let reference = ReferenceElement::new(degree);
            let mesh = structured_rectangle([-0.3, 0.4], [1.6, 1.2], 3, 3);
            let n_modes = reference.n_modes();

            for m in 0..=degree as i32 {
                for k in 0..=(degree as i32 - m) {
                    let field = move |[x, y]: [f64; 2]| [x.powi(m) * y.powi(k)];
                    let exact = move |[x, y]: [f64; 2]| {
                        [[
                            if m == 0 { 0.0 } else { m as f64 * x.powi(m - 1) * y.powi(k) },
                            if k == 0 { 0.0 } else { k as f64 * x.powi(m) * y.powi(k - 1) },
                        ]]
                    };

                    let solution = Solution::<1>::project(&mesh, &reference, field);
                    // Exact Dirichlet data everywhere: the recovery is only the
                    // true gradient if the boundary trace is the true trace.
                    let condition = Dirichlet(move |x, _: [f64; 2], _: f64| field(x));
                    let conditions: [&dyn BoundaryCondition<1>; 1] = [&condition];
                    let map = BoundaryMap::uniform(&mesh, 0);

                    let mut gradient =
                        vec![0.0; gradient_length::<1>(mesh.n_elements(), n_modes)];
                    recover::<1>(
                        &mesh,
                        &reference,
                        solution.coefficients(),
                        &map,
                        &conditions,
                        true,
                        0.0,
                        &mut gradient,
                    );

                    let mut worst: f64 = 0.0;
                    for element in 0..mesh.n_elements() {
                        for point in 0..reference.n_volume_points() {
                            let basis = reference.volume_basis(point);
                            let recovered = gradient_trace::<1>(&gradient, n_modes, element, basis);
                            let truth = exact(
                                mesh.map_to_physical(element, reference.volume_points()[point]),
                            );
                            worst = worst.max((recovered[0][0] - truth[0][0]).abs());
                            worst = worst.max((recovered[0][1] - truth[0][1]).abs());
                        }
                    }

                    assert!(
                        worst < 1e-11,
                        "p = {degree}: recovered gradient of x^{m} y^{k} is off by {worst}"
                    );
                }
            }
        }
    }

    /// A constant field has zero gradient, and every term must cancel to give it
    /// -- volume against interface, on every element including boundary ones.
    #[test]
    fn a_constant_field_recovers_a_zero_gradient() {
        let reference = ReferenceElement::new(3);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 2);
        let n_modes = reference.n_modes();

        let solution = Solution::<1>::project(&mesh, &reference, |_| [2.75]);
        let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [2.75]);
        let conditions: [&dyn BoundaryCondition<1>; 1] = [&condition];

        let mut gradient = vec![0.0; gradient_length::<1>(mesh.n_elements(), n_modes)];
        recover::<1>(
            &mesh,
            &reference,
            solution.coefficients(),
            &BoundaryMap::uniform(&mesh, 0),
            &conditions,
            true,
            0.0,
            &mut gradient,
        );

        let worst = gradient.iter().fold(0.0f64, |worst, value| worst.max(value.abs()));
        assert!(worst < 1e-12, "constant field gave a gradient of {worst}");
    }
}
