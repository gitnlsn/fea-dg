//! The discrete spatial operator.
//!
//! For every element `K` and test mode `phi_m`, the weak form after integration
//! by parts is
//!
//! ```text
//! int_K J . grad phi_m  -  oint_dK (Jhat . n) phi_m  +  int_K s phi_m  =  0
//! ```
//!
//! at steady state. Both integrals are linear in the solution and affine in the
//! boundary data, which is what lets the same routine produce two different
//! things:
//!
//! * `A(u)`, with all boundary data zeroed -- a genuine linear operator, which is
//!   what conjugate gradient requires;
//! * `b`, from the data and the source alone.
//!
//! Splitting this way rather than folding data into the operator is what keeps
//! `A` symmetric in the presence of inhomogeneous Dirichlet conditions. An
//! operator that carried its own data would be affine, not linear, and CG would
//! silently converge to the wrong thing.
//!
//! ## The flux, and why it is not an average
//!
//! The diffusive part of `Jhat` is taken wholly from the side [`recover`] did
//! *not* take `uhat` from, plus a jump penalty:
//!
//! ```text
//! Jhat_diff . n  =  J_diff_right . n  +  eta (u_left - u_right)
//! ```
//!
//! Alternating the two -- rather than averaging both -- is what makes LDG stable
//! with a compact stencil. Averaging both would give a scheme that is consistent
//! but not coercive, and its solution would not converge.
//!
//! ## The advective flux, and why it *is* an average
//!
//! The advective part gets the opposite treatment: a centred average plus a jump
//! term scaled by the wave speed, which is the local Lax-Friedrichs (Rusanov)
//! flux.
//!
//! ```text
//! Jhat_adv . n  =  (J_adv_left + J_adv_right) . n / 2  +  lambda (u_left - u_right) / 2
//! ```
//!
//! The centred part alone is the unstable scheme -- it is the discrete analogue
//! of a central difference on a transport equation, and it grows without bound.
//! The jump term is what makes it upwind: at `lambda = |d(J.n)/du|` the two
//! combine into taking the flux wholly from whichever side the characteristics
//! come from, algebraically and with no branch. That is why
//! [`Equation::max_wave_speed`] must be that derivative exactly rather than a
//! safe bound over it; anything larger is a scheme that still converges, at a
//! rate a convergence test will not notice, to a slightly smeared answer -- and
//! at a boundary where a value was prescribed, to the wrong answer entirely.
//!
//! The two halves take opposite treatments because they are opposite operators.
//! Diffusion has no direction, so a stable scheme has to *choose* one and
//! alternate; advection has nothing but a direction, so a stable scheme has to
//! follow it.
//!
//! The penalty's sign is the one detail here worth stating explicitly, because
//! both signs look equally plausible written down and only one is stable. Since
//! `A = -spatial`, the energy picks up `+eta (u_left - u_right)^2` from the term
//! above -- positive, so it is the *plus* that penalises a jump. Writing a minus
//! yields an operator that is still perfectly symmetric and is negative
//! definite, which conjugate gradient does not survive.
//!
//! ## Sizing the penalty
//!
//! `eta_f = C k (p+1)^2 / h_f`, with `h_f` the smaller of the adjacent elements'
//! area-to-face-length ratio. The `(p+1)^2` is the standard inverse-inequality
//! scaling: the trace of a degree-`p` polynomial can exceed its interior size by
//! a factor growing like `p^2`, so a penalty that did not grow with `p` would
//! stop dominating the flux. Dividing by an element-derived length rather than by
//! the face length itself is what makes the penalty behave on stretched elements,
//! where the two differ substantially.

use crate::equation::equation::Equation;
use crate::mesh::boundary::{BoundaryCondition, BoundaryMap};
use crate::mesh::dg_mesh::DgMesh;
use crate::reference::element::ReferenceElement;
use crate::solver::gradient::{
    gradient_length, gradient_trace, recover, solution_index, trace,
};

/// Default multiplier on the interface penalty.
///
/// LDG with alternating fluxes is stable without any penalty, unlike interior
/// penalty methods, so this is a conditioning choice rather than a stability
/// one: a modest jump penalty tightens the spectrum conjugate gradient has to
/// work through. It is deliberately small because an oversized penalty degrades
/// the constant in the error without changing the rate, which is the kind of
/// regression a convergence test does not catch.
pub const DEFAULT_PENALTY: f64 = 1.0;

/// The LDG spatial operator for one equation on one mesh.
///
/// Holds the work buffers so that applying the operator -- which conjugate
/// gradient does once per iteration -- allocates nothing.
pub struct LdgOperator<'a, const N: usize, E: Equation<N>> {
    mesh: &'a DgMesh,
    reference: &'a ReferenceElement,
    equation: &'a E,
    boundary_map: &'a BoundaryMap,
    conditions: Vec<&'a dyn BoundaryCondition<N>>,
    /// Interface penalty per face, precomputed.
    penalty: Vec<f64>,
    /// The faces of each element, as `(face index, local edge)`. Built once so
    /// that assembling a local block does not have to scan the whole face list.
    element_faces: Vec<Vec<(u32, u8)>>,
    /// Auxiliary variable `q`, rebuilt on every application.
    gradient: Vec<f64>,
    time: f64,
}

impl<'a, const N: usize, E: Equation<N>> LdgOperator<'a, N, E> {
    /// # Panics
    /// If any tag in `boundary_map` has no matching entry in `conditions`.
    pub fn new(
        mesh: &'a DgMesh,
        reference: &'a ReferenceElement,
        equation: &'a E,
        boundary_map: &'a BoundaryMap,
        conditions: Vec<&'a dyn BoundaryCondition<N>>,
    ) -> Self {
        Self::with_penalty(mesh, reference, equation, boundary_map, conditions, DEFAULT_PENALTY)
    }

    /// # Panics
    /// If any tag in `boundary_map` has no matching entry in `conditions`, or if
    /// `penalty_constant` is negative.
    pub fn with_penalty(
        mesh: &'a DgMesh,
        reference: &'a ReferenceElement,
        equation: &'a E,
        boundary_map: &'a BoundaryMap,
        conditions: Vec<&'a dyn BoundaryCondition<N>>,
        penalty_constant: f64,
    ) -> Self {
        assert!(
            penalty_constant >= 0.0,
            "the penalty constant must not be negative, got {penalty_constant}"
        );
        if let Some(highest) = boundary_map.highest_tag() {
            assert!(
                (highest as usize) < conditions.len(),
                "boundary tag {highest} has no condition; {} were supplied",
                conditions.len()
            );
        }

        let degree = reference.degree() as f64;
        let diffusivity = equation.diffusivity();
        let penalty = mesh
            .faces()
            .iter()
            .map(|face| {
                let mut smallest = element_scale(mesh, face.left as usize, face.length);
                if let Some(right) = face.right {
                    smallest = smallest.min(element_scale(mesh, right as usize, face.length));
                }
                penalty_constant * diffusivity * (degree + 1.0).powi(2) / smallest
            })
            .collect();

        let mut element_faces = vec![Vec::with_capacity(3); mesh.n_elements()];
        for (index, face) in mesh.faces().iter().enumerate() {
            element_faces[face.left as usize].push((index as u32, face.left_edge));
            if let Some(right) = face.right {
                element_faces[right as usize].push((index as u32, face.right_edge));
            }
        }

        let gradient = vec![0.0; gradient_length::<N>(mesh.n_elements(), reference.n_modes())];

        LdgOperator {
            mesh,
            reference,
            equation,
            boundary_map,
            conditions,
            penalty,
            element_faces,
            gradient,
            time: 0.0,
        }
    }

    /// Number of coefficients in a solution vector for this operator.
    pub fn len(&self) -> usize {
        self.mesh.n_elements() * self.reference.n_modes() * N
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn mesh(&self) -> &DgMesh {
        self.mesh
    }

    pub fn reference(&self) -> &ReferenceElement {
        self.reference
    }

    pub fn equation(&self) -> &E {
        self.equation
    }

    /// The time at which boundary data and sources are sampled. Only meaningful
    /// once a transient path exists; steady solves leave it at zero.
    pub fn set_time(&mut self, time: f64) {
        self.time = time;
    }

    /// `A(u)`: the linear operator, with all boundary data zeroed.
    pub fn apply(&mut self, solution: &[f64], out: &mut [f64]) {
        self.spatial(solution, false, out);
        // The steady equation is `spatial(u) + source = 0`, so the operator CG
        // sees is the negated spatial form. Negating here rather than flipping
        // every sign inside `spatial` keeps one routine serving both roles.
        for value in out.iter_mut() {
            *value = -*value;
        }
    }

    /// `du/dt`: the whole right-hand side of the semi-discrete system, with the
    /// mass matrix already inverted.
    ///
    /// This is the third of the three things [`spatial`](Self::spatial) can
    /// produce, and the only one a time step wants. Where [`apply`](Self::apply)
    /// and [`right_hand_side`](Self::right_hand_side) split the affine form into
    /// a linear operator and a constant so that conjugate gradient has something
    /// symmetric to work on, a time step wants them back together -- and would
    /// be wrong to reassemble them as `-apply + right_hand_side`, because that
    /// split only exists for a flux that is linear in the solution. Evaluating
    /// the affine form directly is the same answer for advection and the only
    /// correct one for Euler.
    ///
    /// The mass matrix is `detJ * I`, so inverting it is one divide per
    /// coefficient. Allocates nothing: this runs once per Runge-Kutta stage,
    /// three times per step, across as many steps as the CFL condition demands.
    pub fn rate(&mut self, solution: &[f64], out: &mut [f64]) {
        self.spatial(solution, true, out);
        self.add_source(out);

        let stride = self.reference.n_modes() * N;
        for element in 0..self.mesh.n_elements() {
            let inverse = 1.0 / self.mesh.geometry(element).det_jacobian;
            for value in &mut out[element * stride..(element + 1) * stride] {
                *value *= inverse;
            }
        }
    }

    /// `b`: the boundary data and source contributions.
    pub fn right_hand_side(&mut self, out: &mut [f64]) {
        let zeros = vec![0.0; self.len()];
        self.spatial(&zeros, true, out);
        self.add_source(out);
    }

    /// Whether the operator has the constant function in its null space.
    ///
    /// True exactly when every boundary condition in use prescribes only a flux
    /// -- pure Neumann. Then shifting the solution by a constant changes
    /// nothing, so the operator is singular and CG needs that direction removed.
    /// Any Dirichlet or Robin segment anywhere pins the level and makes it
    /// definite.
    pub fn is_singular(&self) -> bool {
        let mut used: Vec<u16> = self.boundary_map.tags().to_vec();
        used.sort_unstable();
        used.dedup();
        !used.is_empty()
            && used.iter().all(|&tag| {
                let (alpha, _) = self.conditions[tag as usize].coefficients();
                alpha.iter().all(|&value| value == 0.0)
            })
    }

    /// Whether the operator sends `candidate` to (numerically) zero.
    ///
    /// [`is_singular`](Self::is_singular) reads the condition table, which is
    /// enough for a scalar problem -- one variable, so a tag either pins the
    /// level or does not. It is **not** enough once conditions are per-variable:
    /// a solid held by rollers on its left and right edges has a non-zero
    /// `alpha` on every tag, so the table says the problem is well posed, while
    /// vertical translation is entirely unconstrained. Conjugate gradient then
    /// runs to its iteration cap and returns a best iterate whose only symptom
    /// is `converged: false`.
    ///
    /// This asks the operator instead. It costs one application per candidate --
    /// three, against the thousands a solve takes -- and needs no bookkeeping
    /// about which component is held on which face, so it is right for rollers,
    /// partial constraints and anything added later.
    ///
    /// The verdict is a *ratio*, against what the operator does to a generic
    /// vector of the same size. An absolute threshold would be a different test
    /// at every stiffness, since the operator norm scales with the material.
    ///
    /// # Panics
    /// If `candidate` is not [`len`](Self::len) long.
    pub fn annihilates(&mut self, candidate: &[f64]) -> bool {
        assert_eq!(candidate.len(), self.len(), "candidate has the wrong length");

        let mut applied = vec![0.0; self.len()];
        self.apply(candidate, &mut applied);
        let response = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));

        // A deterministic probe, so the verdict reproduces exactly.
        let mut probe = vec![0.0; self.len()];
        let mut state = 0x9e3779b97f4a7c15u64;
        for value in &mut probe {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *value = ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
        }
        self.apply(&probe, &mut applied);
        let scale = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));

        response <= 1e-8 * scale
    }

    /// An element's own block of the operator, `n_modes` square, row-major.
    ///
    /// This is the element's stiffness plus its face penalties -- an
    /// *approximation* to the true diagonal block, which also carries terms
    /// routed through neighbouring elements by the auxiliary variable. It exists
    /// only to precondition, where being symmetric, positive definite and
    /// roughly right is the whole requirement.
    ///
    /// Positive definite by construction: a polynomial in the null space of the
    /// stiffness term is constant, and a constant in the null space of the
    /// boundary term is zero.
    pub fn local_block(&self, element: usize, out: &mut [f64]) {
        let n_modes = self.reference.n_modes();
        assert_eq!(out.len(), n_modes * n_modes, "block must be n_modes square");
        out.fill(0.0);

        let geometry = self.mesh.geometry(element);
        let diffusivity = self.equation.diffusivity().max(f64::MIN_POSITIVE);

        for point in 0..self.reference.n_volume_points() {
            let weight = self.reference.volume_weights()[point] * geometry.det_jacobian * diffusivity;
            let grad_r = self.reference.volume_grad_r(point);
            let grad_s = self.reference.volume_grad_s(point);
            for row in 0..n_modes {
                let first = geometry.physical_gradient(grad_r[row], grad_s[row]);
                for column in 0..n_modes {
                    let second = geometry.physical_gradient(grad_r[column], grad_s[column]);
                    out[row * n_modes + column] +=
                        weight * (first[0] * second[0] + first[1] * second[1]);
                }
            }
        }

        for &(face_index, local_edge) in &self.element_faces[element] {
            let face = &self.mesh.faces()[face_index as usize];
            let penalty = self.penalty[face_index as usize];
            for point in 0..self.reference.n_face_points() {
                let weight =
                    self.reference.face_weights()[point] * face.length / 2.0 * penalty;
                let basis = self.reference.face_basis(local_edge as usize, point);
                for row in 0..n_modes {
                    for column in 0..n_modes {
                        out[row * n_modes + column] += weight * basis[row] * basis[column];
                    }
                }
            }
        }
    }

    /// The most recently recovered auxiliary variable `q`.
    ///
    /// Valid only immediately after an [`apply`](Self::apply) or
    /// [`right_hand_side`](Self::right_hand_side); it is a work buffer, not
    /// state. Exposed because the flux -- the physically meaningful output of a
    /// diffusion solve -- is a function of `q`, and recomputing it outside would
    /// duplicate this module.
    pub fn gradient(&self) -> &[f64] {
        &self.gradient
    }

    /// Recovers `q = grad u` for a *converged* solution, and returns it.
    ///
    /// [`gradient`](Self::gradient) is not this. That accessor exposes a work
    /// buffer, and after a steady solve the last thing it saw was a conjugate
    /// gradient search direction with the boundary data suppressed -- wrong in
    /// two ways at once, and wrong in a way that looks like slightly-off stress
    /// near the supports rather than like a bug.
    ///
    /// This runs the auxiliary solve once more against the answer, with the data
    /// included, which is the `q` the equation's flux is a function of. It is the
    /// physically meaningful output of a diffusive solve -- the heat flux, the
    /// strain -- and there is nowhere else it can correctly come from.
    ///
    /// # Panics
    /// If `solution` is not [`len`](Self::len) long.
    pub fn recover_gradient(&mut self, solution: &[f64]) -> &[f64] {
        assert_eq!(solution.len(), self.len(), "solution has the wrong length");
        recover::<N>(
            self.mesh,
            self.reference,
            solution,
            self.boundary_map,
            &self.conditions,
            true,
            self.time,
            &mut self.gradient,
        );
        &self.gradient
    }

    /// Recovers `q`, then assembles `int J . grad phi - oint Jhat . n phi`.
    fn spatial(&mut self, solution: &[f64], include_data: bool, out: &mut [f64]) {
        assert_eq!(solution.len(), self.len(), "solution vector has the wrong length");
        assert_eq!(out.len(), self.len(), "output vector has the wrong length");

        let n_modes = self.reference.n_modes();

        if self.equation.needs_gradient() {
            recover::<N>(
                self.mesh,
                self.reference,
                solution,
                self.boundary_map,
                &self.conditions,
                include_data,
                self.time,
                &mut self.gradient,
            );
        } else {
            self.gradient.fill(0.0);
        }

        out.fill(0.0);
        self.volume_term(solution, n_modes, out);
        self.face_term(solution, n_modes, include_data, out);
    }

    /// `+ int_K J . grad phi_m`.
    fn volume_term(&self, solution: &[f64], n_modes: usize, out: &mut [f64]) {
        for element in 0..self.mesh.n_elements() {
            let geometry = self.mesh.geometry(element);
            for point in 0..self.reference.n_volume_points() {
                let weight = self.reference.volume_weights()[point] * geometry.det_jacobian;
                let basis = self.reference.volume_basis(point);
                let value = trace::<N>(solution, n_modes, element, basis);
                let auxiliary = gradient_trace::<N>(&self.gradient, n_modes, element, basis);
                let position = self
                    .mesh
                    .map_to_physical(element, self.reference.volume_points()[point]);
                let flux = self.equation.flux(&value, &auxiliary, position);

                let grad_r = self.reference.volume_grad_r(point);
                let grad_s = self.reference.volume_grad_s(point);
                for mode in 0..n_modes {
                    let physical = geometry.physical_gradient(grad_r[mode], grad_s[mode]);
                    let base = solution_index::<N>(n_modes, element, mode, 0);
                    for variable in 0..N {
                        out[base + variable] += weight
                            * (flux[variable][0] * physical[0] + flux[variable][1] * physical[1]);
                    }
                }
            }
        }
    }

    /// `- oint_dK (Jhat . n) phi_m`, scattered to both sides of each face.
    fn face_term(&self, solution: &[f64], n_modes: usize, include_data: bool, out: &mut [f64]) {
        let mut boundary_index = 0;

        for (face_index, face) in self.mesh.faces().iter().enumerate() {
            let left = face.left as usize;
            let penalty = self.penalty[face_index];
            let scale_base = face.length / 2.0;

            for point in 0..self.reference.n_face_points() {
                let weight = self.reference.face_weights()[point] * scale_base;
                let basis_left = self.reference.face_basis(face.left_edge as usize, point);
                let position = self.mesh.map_to_physical(
                    left,
                    self.reference.face_points(face.left_edge as usize)[point],
                );

                let interior = trace::<N>(solution, n_modes, left, basis_left);
                let interior_q = gradient_trace::<N>(&self.gradient, n_modes, left, basis_left);

                let (numerical, basis_right, right) = match face.right {
                    Some(right) => {
                        let right = right as usize;
                        let partner = face.paired_point(point, self.reference.n_face_points());
                        let basis_right = self.reference.face_basis(face.right_edge as usize, partner);
                        let exterior = trace::<N>(solution, n_modes, right, basis_right);
                        let exterior_q =
                            gradient_trace::<N>(&self.gradient, n_modes, right, basis_right);
                        let exterior_flux =
                            self.equation.diffusive_flux(&exterior, &exterior_q, position);

                        // Alternating: `uhat` came from the left, so `Jhat`
                        // comes from the right.
                        let mut numerical = [0.0; N];
                        for variable in 0..N {
                            numerical[variable] = exterior_flux[variable][0] * face.normal[0]
                                + exterior_flux[variable][1] * face.normal[1]
                                + penalty * (interior[variable] - exterior[variable]);
                        }
                        self.add_advective_flux(
                            &interior,
                            &exterior,
                            position,
                            face.normal,
                            &mut numerical,
                        );
                        (numerical, Some(basis_right), Some(right))
                    }
                    None => {
                        let condition =
                            self.conditions[self.boundary_map.tag(boundary_index) as usize];
                        let (alpha, beta) = condition.coefficients();
                        let prescribed = if include_data {
                            condition.value(position, face.normal, self.time)
                        } else {
                            [0.0; N]
                        };
                        let interior_flux =
                            self.equation.diffusive_flux(&interior, &interior_q, position);

                        let mut numerical = [0.0; N];
                        for variable in 0..N {
                            numerical[variable] = if beta[variable] == 0.0 {
                                // Dirichlet: the flux comes from inside, and the
                                // penalty pulls the trace onto the prescribed
                                // value. This is the only boundary term that
                                // needs a penalty -- the others prescribe the
                                // flux outright.
                                let target = prescribed[variable] / alpha[variable];
                                interior_flux[variable][0] * face.normal[0]
                                    + interior_flux[variable][1] * face.normal[1]
                                    + penalty * (interior[variable] - target)
                            } else {
                                // Neumann and Robin state the *diffusive* flux
                                // directly: alpha u + beta (J_diff . n) = g. The
                                // advective flux is not free to be prescribed
                                // and is added below.
                                (prescribed[variable] - alpha[variable] * interior[variable])
                                    / beta[variable]
                            };
                        }
                        // The ghost carries the whole hyperbolic content of the
                        // condition; the numerical flux does the rest.
                        let exterior = condition.exterior(&interior, &prescribed, face.normal);
                        self.add_advective_flux(
                            &interior,
                            &exterior,
                            position,
                            face.normal,
                            &mut numerical,
                        );
                        (numerical, None, None)
                    }
                };

                for mode in 0..n_modes {
                    let scale = weight * basis_left[mode];
                    let base = solution_index::<N>(n_modes, left, mode, 0);
                    for variable in 0..N {
                        out[base + variable] -= scale * numerical[variable];
                    }
                }

                if let (Some(right), Some(basis_right)) = (right, basis_right) {
                    for mode in 0..n_modes {
                        // The right element's outward normal is the negation of
                        // the stored one, flipping the sign of its face term.
                        let scale = weight * basis_right[mode];
                        let base = solution_index::<N>(n_modes, right, mode, 0);
                        for variable in 0..N {
                            out[base + variable] += scale * numerical[variable];
                        }
                    }
                }
            }

            if face.is_boundary() {
                boundary_index += 1;
            }
        }
    }

    /// Adds the local Lax-Friedrichs advective flux to a numerical flux already
    /// carrying its diffusive part.
    ///
    /// Added rather than assigned, and called after the diffusive terms are in
    /// place, so that an equation with no advective part accumulates a literal
    /// zero onto an unchanged expression. That keeps the Poisson path not merely
    /// equivalent but identical, down to the order the floating-point additions
    /// happen in.
    #[inline]
    fn add_advective_flux(
        &self,
        interior: &[f64; N],
        exterior: &[f64; N],
        position: [f64; 2],
        normal: [f64; 2],
        numerical: &mut [f64; N],
    ) {
        let inside = self.equation.advective_flux(interior, position);
        let outside = self.equation.advective_flux(exterior, position);
        // The larger of the two states' speeds. A single upwind direction does
        // not exist for a nonlinear flux -- the characteristics on the two sides
        // can point at each other, which is what a shock is -- so the jump term
        // is sized by whichever side moves fastest.
        let speed = self
            .equation
            .max_wave_speed(interior, normal, position)
            .max(self.equation.max_wave_speed(exterior, normal, position));

        for variable in 0..N {
            let centred = 0.5
                * ((inside[variable][0] + outside[variable][0]) * normal[0]
                    + (inside[variable][1] + outside[variable][1]) * normal[1]);
            let jump = 0.5 * speed * (interior[variable] - exterior[variable]);
            numerical[variable] += centred + jump;
        }
    }

    /// `+ int_K s phi_m`.
    fn add_source(&self, out: &mut [f64]) {
        let n_modes = self.reference.n_modes();
        for element in 0..self.mesh.n_elements() {
            let det = self.mesh.geometry(element).det_jacobian;
            for point in 0..self.reference.n_volume_points() {
                let weight = self.reference.volume_weights()[point] * det;
                let basis = self.reference.volume_basis(point);
                let position = self
                    .mesh
                    .map_to_physical(element, self.reference.volume_points()[point]);
                let source = self.equation.source(position, self.time);

                for mode in 0..n_modes {
                    let scale = weight * basis[mode];
                    let base = solution_index::<N>(n_modes, element, mode, 0);
                    for variable in 0..N {
                        out[base + variable] += scale * source[variable];
                    }
                }
            }
        }
    }
}

/// The length scale a face sees from one of its elements: area over face length.
///
/// Preferred to the element diameter because it is the quantity the trace
/// inequality actually involves, and on a stretched element the two differ by the
/// aspect ratio -- which is exactly when a mis-sized penalty starts to matter.
fn element_scale(mesh: &DgMesh, element: usize, face_length: f64) -> f64 {
    mesh.geometry(element).det_jacobian / 2.0 / face_length
}

#[cfg(test)]
mod numerical_flux {
    use super::*;
    use crate::equation::advection::Transport;
    use crate::equation::poisson::Poisson;
    use crate::mesh::boundary::Dirichlet;
    use crate::mesh::dg_mesh::structured_rectangle;
    use crate::reference::element::ReferenceElement;

    /// Runs `body` with an operator over a trivial mesh. The mesh is irrelevant
    /// to everything tested here -- `add_advective_flux` reads only the equation
    /// -- but the operator cannot be built without one.
    fn with_operator<E, F>(equation: &E, body: F)
    where
        E: Equation<1>,
        F: FnOnce(&LdgOperator<'_, 1, E>),
    {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 1, 1);
        let reference = ReferenceElement::new(1);
        let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
        let map = BoundaryMap::uniform(&mesh, 0);
        let operator = LdgOperator::new(&mesh, &reference, equation, &map, conditions);
        body(&operator);
    }

    /// The claim the whole boundary treatment rests on: for a scalar flux `a u`
    /// with the wave speed taken as `|a . n|` exactly, the Lax-Friedrichs flux
    /// against a ghost state *is* upwinding. It takes the interior trace where
    /// the flow leaves and the ghost where it enters, algebraically, with no
    /// branch anywhere in the code.
    ///
    /// Swept right around the circle so both signs of `a . n` are covered many
    /// times over, and through the two normals square to the flow where `a . n`
    /// changes sign.
    #[test]
    fn the_local_lax_friedrichs_flux_reduces_to_upwinding_against_a_ghost_state() {
        let velocity = [3.0, 4.0];
        let equation = Transport::new(velocity);
        let (interior, ghost) = (2.5, -1.25);

        with_operator(&equation, |operator| {
            for step in 0..64 {
                let angle = std::f64::consts::TAU * step as f64 / 64.0;
                let normal = [angle.cos(), angle.sin()];
                let projected = velocity[0] * normal[0] + velocity[1] * normal[1];

                let mut numerical = [0.0];
                operator.add_advective_flux(
                    &[interior],
                    &[ghost],
                    [0.0, 0.0],
                    normal,
                    &mut numerical,
                );

                // Outflow takes the interior, inflow takes the ghost.
                let upwind = if projected >= 0.0 { interior } else { ghost };
                let expected = projected * upwind;
                assert!(
                    (numerical[0] - expected).abs() < 1e-13,
                    "at angle {angle}: a . n = {projected}, flux {} but upwinding gives {expected}",
                    numerical[0]
                );
            }
        });
    }

    /// The other half of the same claim, and the one that makes an outflow wall
    /// usable: when the ghost is the interior trace, the boundary contributes
    /// exactly the interior flux and the jump term vanishes, whichever way the
    /// flow points. A Neumann or Robin face gets this ghost by default, so such
    /// a face never reflects.
    #[test]
    fn a_ghost_state_equal_to_the_interior_makes_the_boundary_transparent() {
        let velocity = [-1.5, 0.75];
        let equation = Transport::new(velocity);
        let interior = 3.75;

        with_operator(&equation, |operator| {
            for step in 0..32 {
                let angle = std::f64::consts::TAU * step as f64 / 32.0;
                let normal = [angle.cos(), angle.sin()];
                let projected = velocity[0] * normal[0] + velocity[1] * normal[1];

                let mut numerical = [0.0];
                operator.add_advective_flux(
                    &[interior],
                    &[interior],
                    [0.0, 0.0],
                    normal,
                    &mut numerical,
                );
                assert!(
                    (numerical[0] - projected * interior).abs() < 1e-14,
                    "a transparent face at angle {angle} contributed {}",
                    numerical[0]
                );
            }
        });
    }

    /// An inflated wave speed still gives a stable, convergent scheme, so no
    /// convergence test would catch it -- but on a face carrying prescribed data
    /// it is a different boundary condition. This pins the size of the error so
    /// the reason for the exactness requirement is written down as arithmetic
    /// rather than only as prose.
    #[test]
    fn an_inflated_wave_speed_drags_an_outflow_trace_toward_its_prescribed_data() {
        struct Inflated(f64);
        impl Equation<1> for Inflated {
            fn advective_flux(&self, u: &[f64; 1], _x: [f64; 2]) -> [[f64; 2]; 1] {
                [[u[0], 0.0]]
            }
            fn max_wave_speed(&self, _u: &[f64; 1], _n: [f64; 2], _x: [f64; 2]) -> f64 {
                self.0
            }
            fn diffusivity(&self) -> f64 {
                0.0
            }
        }

        let normal = [1.0, 0.0];
        let (interior, ghost) = (1.0, 0.0);

        // Exact: a . n = 1, outflow, so the data is ignored entirely.
        with_operator(&Inflated(1.0), |operator| {
            let mut numerical = [0.0];
            operator.add_advective_flux(&[interior], &[ghost], [0.0, 0.0], normal, &mut numerical);
            assert!((numerical[0] - interior).abs() < 1e-15);
        });

        // Inflated by one: the excess is (lambda - |a.n|)(u - ghost)/2.
        with_operator(&Inflated(2.0), |operator| {
            let mut numerical = [0.0];
            operator.add_advective_flux(&[interior], &[ghost], [0.0, 0.0], normal, &mut numerical);
            assert!((numerical[0] - (interior + 0.5)).abs() < 1e-15);
        });
    }

    /// A purely diffusive equation must accumulate a literal zero, so the
    /// Poisson path is not merely equivalent to what it was but identical.
    /// Exact equality, not a tolerance: a tolerance would let a small spurious
    /// term through, and a small spurious term in the flux is exactly what would
    /// move a convergence constant without moving a rate.
    #[test]
    fn a_zero_wave_speed_reproduces_the_diffusive_flux_exactly() {
        let equation = Poisson::with_conductivity(2.5, |_| 0.0);
        with_operator(&equation, |operator| {
            let mut numerical = [7.25];
            operator.add_advective_flux(&[3.0], &[-4.0], [0.5, 0.5], [0.6, -0.8], &mut numerical);
            assert_eq!(numerical, [7.25]);
        });
    }
}
