//! Linear elasticity, as an instance of the generic flux.
//!
//! ```text
//! -div sigma(u) = b,    sigma = lambda tr(eps) I + 2 mu eps,    eps = sym(grad u)
//! ```
//!
//! is `du/dt + div J = s` with `J = -sigma` and `s = b`, so the solid needs no
//! special case in the framework -- only a flux that returns the negated stress.
//! The structure is exactly Poisson's `J = -k grad u`, with the scalar
//! conductivity replaced by the fourth-order elasticity tensor.
//!
//! The two conserved variables are the displacement components, so the LDG
//! auxiliary variable arrives as `q[0] = grad u_x` and `q[1] = grad u_y` -- the
//! full displacement gradient, which is all Hooke's law needs. This is the first
//! equation in the crate whose flux *couples* its variables: `sigma_xx` reads
//! `du_y/dy` and `sigma_xy` reads both. Three things depend on that being
//! harmless, and each is worth stating.
//!
//! ## Why conjugate gradient still applies
//!
//! The LDG symmetry argument uses exactly one property of the flux: that the
//! pointwise map from gradient to flux is self-adjoint. For elasticity,
//!
//! ```text
//! <sigma(G), H> = lambda (tr G)(tr H) + mu (G:H + G^T:H)
//! <G, sigma(H)> = lambda (tr G)(tr H) + mu (G:H + G:H^T)
//! ```
//!
//! and `G^T:H = G:H^T`, so the two agree. Everything downstream -- the volume
//! term, the alternating face flux, the jump penalty -- is then symmetric for
//! the same reason it is for Poisson, and the coupling never enters the
//! argument. `tests/elasticity_axioms.rs` asserts this on the assembled
//! operator rather than leaving it as an argument on paper.
//!
//! Definiteness follows from the same substitution:
//!
//! ```text
//! A(u, u) = int (lambda (tr eps_h)^2 + 2 mu |eps_h|^2) + eta sum |[u]|^2
//! ```
//!
//! which vanishes only for a global rigid motion -- so the operator is positive
//! definite exactly when some part of the boundary constrains displacement, and
//! singular with a three-dimensional null space when none does.
//!
//! ## Why the penalty may not be switched off
//!
//! For the scalar Laplacian the alternating LDG flux is coercive at zero
//! penalty, because `grad_h u + R([u]) = 0` forces `u` constant. The elastic
//! statement is `sym(grad_h u + R([u])) = 0`, which does **not** force the
//! argument to vanish: piecewise-rigid fields satisfy it. So a zero penalty
//! leaves a null space that has nothing to do with the boundary conditions, and
//! a caller must not be allowed to ask for one. That is a property of `sym`, not
//! of this implementation, and no choice of formulation here removes it.
//!
//! ## Plane stress and plane strain
//!
//! The two idealisations differ in one number: plane stress is plane strain with
//! `lambda -> 2 lambda mu / (lambda + 2 mu)`. [`LinearElasticity`] stores the
//! substituted value, so nothing downstream branches. It also keeps the plane
//! state and Poisson's ratio, which the substituted `lambda` has thrown away and
//! which the out-of-plane stress -- and so the von Mises stress -- cannot be
//! computed without.

use crate::equation::equation::Equation;
use crate::mesh::boundary::{BoundaryCondition, Robin};

/// Which two-dimensional idealisation of a three-dimensional solid applies.
///
/// Plane strain is a slice of a body long in `z` (a dam, a tunnel lining); plane
/// stress is a sheet thin in `z` (a bracket, a gusset plate). The distinction is
/// not a modelling detail that washes out: at `nu = 0.3` the two disagree about
/// the von Mises stress modestly, and as `nu` approaches a half they disagree by
/// a large factor, because a plane-strain state near incompressibility is almost
/// purely deviatoric and a plane-stress one is not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaneState {
    /// `eps_zz = 0`. A slice of a body that cannot stretch along `z`.
    Strain,
    /// `sigma_zz = 0`. A sheet free to contract through its thickness.
    Stress,
}

/// `-div sigma(u) = b`, with the body force supplied as a closure.
///
/// The body force is a closure for the same reason [`Poisson`]'s source is: the
/// manufactured solutions the convergence tests use state it analytically, and
/// sampling it at quadrature points avoids the projection error that storing it
/// modally would fold into the very rate being measured.
///
/// [`Poisson`]: crate::equation::poisson::Poisson
#[derive(Debug, Clone, Copy)]
pub struct LinearElasticity<B> {
    /// First Lame parameter, **already carrying the plane-stress substitution**.
    /// Read it as the effective in-plane value, not as the material's.
    pub lambda: f64,
    /// Shear modulus, which is the same number in both idealisations.
    pub mu: f64,
    /// Which idealisation `lambda` was built for.
    pub plane: PlaneState,
    /// Poisson's ratio, kept because [`stress_zz`](Self::stress_zz) needs it and
    /// the effective `lambda` cannot supply it.
    pub poisson_ratio: f64,
    /// `b(x)`.
    pub body_force: B,
}

impl<B> LinearElasticity<B>
where
    B: Fn([f64; 2]) -> [f64; 2],
{
    /// From the constants a material is actually quoted in.
    ///
    /// # Panics
    /// If `youngs_modulus` is not strictly positive, or `poisson_ratio` lies
    /// outside `(-1, 0.5)`. Both ends are degenerate rather than merely extreme:
    /// at `nu = 0.5` the material is incompressible and `lambda` is infinite, and
    /// at `nu = -1` the bulk modulus vanishes.
    pub fn from_youngs(
        youngs_modulus: f64,
        poisson_ratio: f64,
        plane: PlaneState,
        body_force: B,
    ) -> Self {
        assert!(
            youngs_modulus > 0.0,
            "Young's modulus must be positive, got {youngs_modulus}"
        );
        assert!(
            poisson_ratio > -1.0 && poisson_ratio < 0.5,
            "Poisson's ratio must lie in (-1, 0.5), got {poisson_ratio}"
        );
        let mu = youngs_modulus / (2.0 * (1.0 + poisson_ratio));
        let lambda = match plane {
            PlaneState::Strain => {
                youngs_modulus * poisson_ratio
                    / ((1.0 + poisson_ratio) * (1.0 - 2.0 * poisson_ratio))
            }
            // 2 lambda mu / (lambda + 2 mu), written in the form that needs no
            // intermediate lambda and so cannot lose it to cancellation.
            PlaneState::Stress => {
                youngs_modulus * poisson_ratio / (1.0 - poisson_ratio * poisson_ratio)
            }
        };
        LinearElasticity {
            lambda,
            mu,
            plane,
            poisson_ratio,
            body_force,
        }
    }

    /// `(eps_xx, eps_yy, eps_xy)` from the recovered displacement gradient.
    ///
    /// `eps_xy` is the tensor shear strain, half the engineering shear
    /// `gamma_xy`. Every consumer in this crate wants the tensor one; a display
    /// layer that wants the engineering one doubles it, and should say so.
    #[inline]
    pub fn strain(q: &[[f64; 2]; 2]) -> [f64; 3] {
        [q[0][0], q[1][1], 0.5 * (q[0][1] + q[1][0])]
    }

    /// `(sigma_xx, sigma_yy, sigma_xy)` from the recovered displacement gradient.
    ///
    /// Taken from the gradient rather than from the strain so the skew part
    /// cancels here, in one place, instead of being dropped by a caller who may
    /// forget: `sigma_xy = mu (du_x/dy + du_y/dx)` reads both entries and is
    /// symmetric by construction.
    #[inline]
    pub fn stress(&self, q: &[[f64; 2]; 2]) -> [f64; 3] {
        let dilatation = self.lambda * (q[0][0] + q[1][1]);
        [
            dilatation + 2.0 * self.mu * q[0][0],
            dilatation + 2.0 * self.mu * q[1][1],
            self.mu * (q[0][1] + q[1][0]),
        ]
    }

    /// The out-of-plane stress, which the two idealisations disagree about.
    ///
    /// The single place the plane state is consulted after construction. Every
    /// three-dimensional invariant -- von Mises, Tresca, the hydrostatic
    /// pressure -- needs this component, and computing one of them from the two
    /// in-plane stresses alone silently assumes plane stress.
    #[inline]
    pub fn stress_zz(&self, stress: &[f64; 3]) -> f64 {
        match self.plane {
            PlaneState::Stress => 0.0,
            PlaneState::Strain => self.poisson_ratio * (stress[0] + stress[1]),
        }
    }
}

impl<B> Equation<2> for LinearElasticity<B>
where
    B: Fn([f64; 2]) -> [f64; 2],
{
    /// `J = -sigma`.
    ///
    /// The sign is the same one Poisson carries and is worth following through
    /// once: the solver imposes `div J = s`, so `div J = s` reads
    /// `-(div sigma) = s`, and Cauchy equilibrium `div sigma + b = 0` makes
    /// `s = b` exactly. The body force therefore enters the source with **no**
    /// sign flip, which is the one place a plausible-looking extra minus would
    /// survive every symmetry and definiteness test and only show up as a
    /// structure deflecting the wrong way.
    fn diffusive_flux(&self, _u: &[f64; 2], q: &[[f64; 2]; 2], _x: [f64; 2]) -> [[f64; 2]; 2] {
        let [sxx, syy, sxy] = self.stress(q);
        [[-sxx, -sxy], [-sxy, -syy]]
    }

    fn source(&self, x: [f64; 2], _t: f64) -> [f64; 2] {
        (self.body_force)(x)
    }

    /// The P-wave modulus `lambda + 2 mu`: the largest eigenvalue of the
    /// elasticity tensor acting on gradients, and so the scale the interface
    /// penalty must dominate to keep the operator definite.
    ///
    /// It is larger than the shear modulus by `lambda / mu`, which diverges as
    /// the material approaches incompressibility, so a nearly-incompressible
    /// solve over-penalises shear jumps by that factor. The consequence is a
    /// worse error constant, not a worse convergence rate, and the fix is a
    /// smaller penalty constant rather than a smaller number here -- this value
    /// also sizes the preconditioner's local blocks, and desynchronising the two
    /// breaks the preconditioner silently.
    fn diffusivity(&self) -> f64 {
        self.lambda + 2.0 * self.mu
    }
}

/// A prescribed surface traction `t`, stated in the units a load is quoted in.
///
/// **The sign is the trap.** The boundary relation constrains `J . n`, and
/// `J = -sigma`, so `J . n = -t`: prescribing a traction means prescribing its
/// negation. Both signs read equally plausible written down and only one is the
/// load that was asked for -- a downward pressure `p` on a face whose outward
/// normal is `+y` has `t = (0, -p)` and so `J . n = (0, +p)`. The negation lives
/// here, once, so no caller performs it. This exists for the same reason
/// [`Robin::absorbing`] does.
///
/// A free surface is this with a zero traction, and reads better written that
/// way than as a [`Neumann`](crate::mesh::boundary::Neumann) whose zero has to
/// be recognised as a traction.
#[derive(Debug, Clone, Copy)]
pub struct Traction<F>(pub F);

/// A traction-free surface: the default state of any boundary nobody loaded.
pub fn free_surface() -> Traction<impl Fn([f64; 2], [f64; 2], f64) -> [f64; 2]> {
    Traction(|_, _, _| [0.0, 0.0])
}

impl<F> BoundaryCondition<2> for Traction<F>
where
    F: Fn([f64; 2], [f64; 2], f64) -> [f64; 2],
{
    fn coefficients(&self) -> ([f64; 2], [f64; 2]) {
        ([0.0; 2], [1.0; 2])
    }

    fn value(&self, x: [f64; 2], normal: [f64; 2], t: f64) -> [f64; 2] {
        let traction = (self.0)(x, normal, t);
        [-traction[0], -traction[1]]
    }
}

/// A roller on an axis-aligned edge: held in one Cartesian direction, free to
/// slide and traction-free in the other.
///
/// `held` names the constrained direction -- `0` holds `u_x` and frees the `y`
/// traction, which is the roller on a *vertical* edge; `1` is the roller on a
/// horizontal one. It is a per-variable mixed condition, which the boundary
/// relation already expresses because `alpha` and `beta` are per-variable
/// arrays: `alpha = e_held`, `beta = 1 - e_held`.
///
/// **Only correct on an edge square to the axes.** On a slanted edge the
/// physical constraint is `u . n = 0`, which mixes the components and which no
/// choice of diagonal coefficients can state. Using this there constrains the
/// wrong direction and does so quietly -- the solve converges and the picture
/// looks plausible.
///
/// # Panics
/// If `held` is not 0 or 1.
pub fn roller(held: usize) -> Robin<impl Fn([f64; 2], [f64; 2], f64) -> [f64; 2], 2> {
    assert!(held < 2, "a roller holds direction 0 or 1, got {held}");
    let mut alpha = [0.0; 2];
    let mut beta = [1.0; 2];
    alpha[held] = 1.0;
    beta[held] = 0.0;
    Robin::new(alpha, beta, |_, _, _| [0.0, 0.0])
}

#[cfg(test)]
mod constitutive {
    use super::*;

    /// The pointwise self-adjointness the whole symmetry argument rests on. It
    /// is a property of the material tensor alone, so it is worth pinning here,
    /// separately from the assembled operator, where a failure would be a much
    /// longer walk back.
    #[test]
    fn the_stress_map_is_self_adjoint() {
        let material = LinearElasticity::from_youngs(210.0, 0.3, PlaneState::Strain, |_| [0.0; 2]);
        let g = [[0.31, -0.72], [0.14, 0.58]];
        let h = [[-0.22, 0.41], [0.67, -0.19]];

        let contract = |sigma: [f64; 3], field: [[f64; 2]; 2]| {
            // sigma is stored as (xx, yy, xy) and the off-diagonal appears twice
            // in the double contraction.
            sigma[0] * field[0][0]
                + sigma[1] * field[1][1]
                + sigma[2] * (field[0][1] + field[1][0])
        };

        let left = contract(material.stress(&g), h);
        let right = contract(material.stress(&h), g);
        assert!((left - right).abs() < 1e-12, "{left} != {right}");
    }

    /// A rigid rotation is a skew gradient, and stores no energy. This is the
    /// statement that the null space of the *material* is the rigid motions,
    /// which is where the operator's three-dimensional null space comes from.
    #[test]
    fn a_skew_gradient_produces_no_stress() {
        let material = LinearElasticity::from_youngs(1.0, 0.25, PlaneState::Stress, |_| [0.0; 2]);
        let stress = material.stress(&[[0.0, 0.9], [-0.9, 0.0]]);
        assert_eq!(stress, [0.0, 0.0, 0.0]);
    }

    #[test]
    fn the_strain_is_the_symmetric_gradient_with_a_tensor_shear() {
        let strain = LinearElasticity::<fn([f64; 2]) -> [f64; 2]>::strain(&[[2.0, 1.0], [3.0, 5.0]]);
        assert_eq!(strain, [2.0, 5.0, 2.0]);
    }

    /// Uniaxial tension in plane stress is the one case where the answer is
    /// known without the constitutive algebra: pulling a free sheet along `x`
    /// with `sigma_xx = E` gives unit strain along `x` and `-nu` across.
    #[test]
    fn plane_stress_reproduces_uniaxial_tension() {
        let youngs = 70.0;
        let nu = 0.33;
        let material = LinearElasticity::from_youngs(youngs, nu, PlaneState::Stress, |_| [0.0; 2]);
        let stress = material.stress(&[[1.0, 0.0], [0.0, -nu]]);
        assert!((stress[0] - youngs).abs() < 1e-10, "{stress:?}");
        assert!(stress[1].abs() < 1e-10, "{stress:?}");
        assert_eq!(stress[2], 0.0);
        assert_eq!(material.stress_zz(&stress), 0.0);
    }

    /// The same strain state read as plane strain is a *different* stress state,
    /// and carries an out-of-plane component. Asserting both in one test is what
    /// catches a plane-stress substitution that is accepted and then dropped.
    #[test]
    fn plane_strain_carries_an_out_of_plane_stress() {
        let material = LinearElasticity::from_youngs(200.0, 0.3, PlaneState::Strain, |_| [0.0; 2]);
        let stress = material.stress(&[[1e-3, 0.0], [0.0, 0.0]]);
        let expected = material.poisson_ratio * (stress[0] + stress[1]);
        assert!((material.stress_zz(&stress) - expected).abs() < 1e-12);
        // Equivalently lambda * tr(eps), which is the definition eps_zz = 0 gives.
        assert!((material.stress_zz(&stress) - material.lambda * 1e-3).abs() < 1e-12);
    }

    #[test]
    fn plane_stress_softens_the_first_lame_parameter() {
        let strain = LinearElasticity::from_youngs(1.0, 0.3, PlaneState::Strain, |_| [0.0; 2]);
        let stress = LinearElasticity::from_youngs(1.0, 0.3, PlaneState::Stress, |_| [0.0; 2]);
        assert_eq!(strain.mu, stress.mu, "the shear modulus is the same in both");
        assert!(stress.lambda < strain.lambda);
        // The substitution, stated the other way round.
        let substituted =
            2.0 * strain.lambda * strain.mu / (strain.lambda + 2.0 * strain.mu);
        assert!((stress.lambda - substituted).abs() < 1e-12);
    }

    #[test]
    fn the_flux_is_the_negated_stress() {
        let material = LinearElasticity::from_youngs(3.0, 0.2, PlaneState::Stress, |_| [0.0; 2]);
        let q = [[0.4, -0.1], [0.7, 0.2]];
        let [sxx, syy, sxy] = material.stress(&q);
        assert_eq!(
            material.diffusive_flux(&[0.0; 2], &q, [0.0, 0.0]),
            [[-sxx, -sxy], [-sxy, -syy]]
        );
    }

    /// A static equation leaves the advective half at its default, so the total
    /// flux the volume term integrates is exactly the diffusive one, and no
    /// jump term is added to a problem that never asked for dissipation.
    #[test]
    fn the_static_equation_carries_no_advective_part() {
        let material = LinearElasticity::from_youngs(1.0, 0.3, PlaneState::Strain, |_| [0.0; 2]);
        let q = [[0.3, 0.2], [-0.5, 0.1]];
        assert_eq!(material.advective_flux(&[0.0; 2], [0.0, 0.0]), [[0.0; 2]; 2]);
        assert_eq!(
            material.flux(&[0.0; 2], &q, [0.0, 0.0]),
            material.diffusive_flux(&[0.0; 2], &q, [0.0, 0.0])
        );
        assert_eq!(
            material.max_wave_speed(&[0.0; 2], [0.6, -0.8], [0.0, 0.0]),
            0.0
        );
    }

    #[test]
    fn the_body_force_reaches_the_source_unchanged() {
        let material =
            LinearElasticity::from_youngs(1.0, 0.3, PlaneState::Strain, |[x, y]| [x * 10.0, -y]);
        assert_eq!(material.source([2.0, 3.0], 0.0), [20.0, -3.0]);
    }

    #[test]
    fn the_penalty_scale_is_the_p_wave_modulus() {
        let material = LinearElasticity::from_youngs(5.0, 0.25, PlaneState::Strain, |_| [0.0; 2]);
        assert_eq!(material.diffusivity(), material.lambda + 2.0 * material.mu);
    }

    #[test]
    #[should_panic(expected = "Young's modulus must be positive")]
    fn a_non_positive_modulus_is_rejected() {
        LinearElasticity::from_youngs(0.0, 0.3, PlaneState::Strain, |_| [0.0; 2]);
    }

    #[test]
    #[should_panic(expected = "Poisson's ratio must lie in")]
    fn an_incompressible_ratio_is_rejected() {
        LinearElasticity::from_youngs(1.0, 0.5, PlaneState::Strain, |_| [0.0; 2]);
    }
}

#[cfg(test)]
mod conditions {
    use super::*;

    /// The negation, asserted at the boundary rather than inferred from a solve.
    /// A traction test that only checks the solution would fail identically for
    /// a sign error and for a factor-of-two error in the penalty.
    #[test]
    fn a_traction_is_prescribed_as_its_negation() {
        let load = Traction(|_, _, _| [3.0, -7.0]);
        assert_eq!(load.value([0.0, 0.0], [0.0, 1.0], 0.0), [-3.0, 7.0]);
        assert_eq!(load.coefficients(), ([0.0, 0.0], [1.0, 1.0]));
    }

    #[test]
    fn a_free_surface_prescribes_nothing() {
        let free = free_surface();
        assert_eq!(free.value([0.3, 0.4], [1.0, 0.0], 0.0), [0.0, 0.0]);
    }

    #[test]
    fn a_roller_holds_one_direction_and_frees_the_other() {
        let vertical_edge = roller(0);
        assert_eq!(vertical_edge.coefficients(), ([1.0, 0.0], [0.0, 1.0]));
        let horizontal_edge = roller(1);
        assert_eq!(horizontal_edge.coefficients(), ([0.0, 1.0], [1.0, 0.0]));
    }

    /// The held component takes the prescribed zero and the free one keeps its
    /// interior trace. Irrelevant to the static solve, which has no advective
    /// flux, but it is the path a dynamic solid would take through the same
    /// condition, and getting it wrong there would be invisible here.
    #[test]
    fn a_roller_ghosts_only_the_held_component() {
        let held_x = roller(0);
        let ghost = held_x.exterior(&[0.5, -0.25], &[0.0, 0.0], [1.0, 0.0]);
        assert_eq!(ghost, [0.0, -0.25]);
    }

    #[test]
    #[should_panic(expected = "a roller holds direction 0 or 1")]
    fn a_roller_out_of_the_plane_is_rejected() {
        roller(2);
    }
}
