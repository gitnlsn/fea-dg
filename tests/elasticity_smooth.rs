//! Order of accuracy on smooth elasticity problems.
//!
//! Theory gives `O(h^{p+1})` in L2 and `O(h^p)` in the broken H1 seminorm, the
//! same as for Poisson -- the elliptic estimates depend on coercivity and
//! continuity of the bilinear form, and the elastic form has both, with
//! constants that degrade as `lambda/mu` grows but an order that does not.
//!
//! Two manufactured solutions are used, deliberately.
//!
//! The first is **divergence-free**, so `sigma = 2 mu eps` and `lambda` never
//! appears. Its body force is `2 mu pi^2 u` in closed form, and it is identical
//! in plane stress and plane strain. That makes it the right first test: it
//! measures the shear coupling with no ambiguity about which `lambda` is in
//! play, so a failure is a failure of the operator rather than of the material
//! bookkeeping.
//!
//! The second is **compressible**, and is run in *both* idealisations with their
//! own effective `lambda` and correspondingly different body force. One
//! idealisation alone proves nothing about whether the plane-stress substitution
//! was applied -- or applied and then quietly dropped downstream. Two runs that
//! each converge to their own exact solution is what pins it.
//!
//! Meshes come from the mesher rather than a structured tiling, for the reason
//! `poisson_smooth.rs` gives: several error terms are antisymmetric on a regular
//! tiling and cancel there.

mod benchmarks;

use benchmarks::{fitted_rate, refinement_sequence, table, unit_square, Level};

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::{solve_steady, LinearElasticity, PlaneState, SteadyOptions};

use std::f64::consts::PI;

const COARSEST_AREA: f64 = 0.02;
const LEVELS: usize = 3;
const YOUNGS: f64 = 1.0;

/// The Lame pair, from the textbook formulae.
///
/// Computed here rather than read off a constructed [`LinearElasticity`]. That
/// looks like duplication and is the point: the manufactured body force must be
/// derived from the material *independently*, or a wrong constant inside the
/// equation would be cancelled by the same wrong constant in the load, and every
/// rate below would come out optimal for a material nobody asked for.
fn lame(nu: f64, plane: PlaneState) -> (f64, f64) {
    let mu = YOUNGS / (2.0 * (1.0 + nu));
    let lambda = match plane {
        PlaneState::Strain => YOUNGS * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
        PlaneState::Stress => YOUNGS * nu / (1.0 - nu * nu),
    };
    (lambda, mu)
}

// ---------------------------------------------------------------------------
// A divergence-free field. div u = 0, so sigma = 2 mu sym(grad u) and
// b = -div sigma = -mu lap u = 2 mu pi^2 u.
// ---------------------------------------------------------------------------

fn solenoidal([x, y]: [f64; 2]) -> [f64; 2] {
    [
        (PI * x).sin() * (PI * y).cos(),
        -(PI * x).cos() * (PI * y).sin(),
    ]
}

fn solenoidal_gradient([x, y]: [f64; 2]) -> [[f64; 2]; 2] {
    [
        [
            PI * (PI * x).cos() * (PI * y).cos(),
            -PI * (PI * x).sin() * (PI * y).sin(),
        ],
        [
            PI * (PI * x).sin() * (PI * y).sin(),
            -PI * (PI * x).cos() * (PI * y).cos(),
        ],
    ]
}

// ---------------------------------------------------------------------------
// A compressible field. b_i = -[(lambda + mu) d_i(div u) + mu lap u_i].
// ---------------------------------------------------------------------------

fn compressible([x, y]: [f64; 2]) -> [f64; 2] {
    [
        (PI * x).sin() * (PI * y).sin(),
        (2.0 * PI * x).sin() * (2.0 * PI * y).sin(),
    ]
}

fn compressible_gradient([x, y]: [f64; 2]) -> [[f64; 2]; 2] {
    [
        [
            PI * (PI * x).cos() * (PI * y).sin(),
            PI * (PI * x).sin() * (PI * y).cos(),
        ],
        [
            2.0 * PI * (2.0 * PI * x).cos() * (2.0 * PI * y).sin(),
            2.0 * PI * (2.0 * PI * x).sin() * (2.0 * PI * y).cos(),
        ],
    ]
}

fn compressible_body_force(lambda: f64, mu: f64) -> impl Fn([f64; 2]) -> [f64; 2] + Copy {
    move |[x, y]: [f64; 2]| {
        // div u = pi cos(pi x) sin(pi y) + 2 pi sin(2 pi x) cos(2 pi y)
        let d_div_dx = -PI * PI * (PI * x).sin() * (PI * y).sin()
            + 4.0 * PI * PI * (2.0 * PI * x).cos() * (2.0 * PI * y).cos();
        let d_div_dy = PI * PI * (PI * x).cos() * (PI * y).cos()
            - 4.0 * PI * PI * (2.0 * PI * x).sin() * (2.0 * PI * y).sin();
        let laplacian = [
            -2.0 * PI * PI * (PI * x).sin() * (PI * y).sin(),
            -8.0 * PI * PI * (2.0 * PI * x).sin() * (2.0 * PI * y).sin(),
        ];
        [
            -((lambda + mu) * d_div_dx + mu * laplacian[0]),
            -((lambda + mu) * d_div_dy + mu * laplacian[1]),
        ]
    }
}

/// Runs the refinement sequence and returns the fitted L2 and H1 rates.
fn rates(
    degree: usize,
    nu: f64,
    plane: PlaneState,
    exact: impl Fn([f64; 2]) -> [f64; 2] + Copy,
    exact_gradient: impl Fn([f64; 2]) -> [[f64; 2]; 2] + Copy,
    body_force: impl Fn([f64; 2]) -> [f64; 2] + Copy,
    label: &str,
) -> (f64, f64) {
    let meshes = refinement_sequence(&unit_square(), COARSEST_AREA, LEVELS);
    let reference = ReferenceElement::new(degree);
    // The error norm is integrated far more accurately than the solve, so that
    // quadrature error in the measurement cannot be mistaken for a floor in the
    // rate being measured.
    let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

    let mut levels = Vec::new();
    for mesh in &meshes {
        let equation = LinearElasticity::from_youngs(YOUNGS, nu, plane, body_force);
        let boundary = Dirichlet(move |x: [f64; 2], _: [f64; 2], _: f64| exact(x));
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
        let map = BoundaryMap::uniform(mesh, 0);

        let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(
            report.converged,
            "{label}, p = {degree} on {} elements did not converge: {report:?}",
            mesh.n_elements()
        );

        levels.push(Level {
            elements: mesh.n_elements(),
            h: mesh.max_diameter(),
            l2: solution.l2_error(mesh, &fine, exact),
            h1: solution.broken_h1_error(mesh, &fine, exact_gradient),
            iterations: report.iterations,
            relative_residual: report.residual_norm / report.initial_norm,
        });
    }

    let l2_rate = fitted_rate(&levels, |level| level.l2);
    let h1_rate = fitted_rate(&levels, |level| level.h1);

    // Printed so `cargo test -- --nocapture` produces the convergence table
    // itself, not merely the verdict on it.
    println!(
        "{label}   p = {degree}   fitted L2 rate {l2_rate:.2}, H1 rate {h1_rate:.2}{}",
        table(&levels)
    );

    (l2_rate, h1_rate)
}

#[test]
fn a_divergence_free_field_converges_at_the_optimal_order() {
    for degree in 1..=3 {
        // The idealisation is irrelevant here -- lambda multiplies tr(eps),
        // which vanishes -- so plane strain stands in for both.
        let (_, mu) = lame(0.3, PlaneState::Strain);
        let body_force = move |x: [f64; 2]| {
            let u = solenoidal(x);
            [2.0 * mu * PI * PI * u[0], 2.0 * mu * PI * PI * u[1]]
        };

        let (l2_rate, h1_rate) = rates(
            degree,
            0.3,
            PlaneState::Strain,
            solenoidal,
            solenoidal_gradient,
            body_force,
            "divergence-free",
        );

        assert!(
            l2_rate > degree as f64 + 1.0 - 0.25,
            "p = {degree}: L2 converged at {l2_rate:.3}, expected about {}",
            degree + 1
        );
        assert!(
            h1_rate > degree as f64 - 0.25,
            "p = {degree}: H1 converged at {h1_rate:.3}, expected about {degree}"
        );
    }
}

/// The same measurement on a field with a non-zero dilatation, in both
/// idealisations. Each has its own `lambda` and its own body force, so a
/// substitution that was computed and then ignored breaks one of the two.
#[test]
fn a_compressible_field_converges_at_the_optimal_order_in_both_plane_states() {
    for plane in [PlaneState::Strain, PlaneState::Stress] {
        for degree in 1..=3 {
            let (lambda, mu) = lame(0.3, plane);
            let body_force = compressible_body_force(lambda, mu);

            let (l2_rate, h1_rate) = rates(
                degree,
                0.3,
                plane,
                compressible,
                compressible_gradient,
                body_force,
                match plane {
                    PlaneState::Strain => "compressible, plane strain",
                    PlaneState::Stress => "compressible, plane stress",
                },
            );

            assert!(
                l2_rate > degree as f64 + 1.0 - 0.3,
                "{plane:?}, p = {degree}: L2 converged at {l2_rate:.3}, expected about {}",
                degree + 1
            );
            assert!(
                h1_rate > degree as f64 - 0.3,
                "{plane:?}, p = {degree}: H1 converged at {h1_rate:.3}, expected about {degree}"
            );
        }
    }
}

/// Near incompressibility, `lambda / mu` grows without bound and the penalty --
/// sized from `lambda + 2 mu` -- over-penalises shear jumps by the same factor.
///
/// The **rate** is asserted and the **constant** only printed. That split is the
/// honest statement of what is known: DG is far more locking-resistant than
/// continuous P1 because the broken space admits many more nearly-incompressible
/// fields, but this is not a locking-free formulation and the error constant
/// does grow. Asserting a bound on it would be asserting a guess.
#[test]
fn a_nearly_incompressible_material_keeps_its_convergence_rate() {
    let degree = 2;

    for nu in [0.3, 0.45, 0.49] {
        let (lambda, mu) = lame(nu, PlaneState::Strain);
        let body_force = compressible_body_force(lambda, mu);

        let (l2_rate, h1_rate) = rates(
            degree,
            nu,
            PlaneState::Strain,
            compressible,
            compressible_gradient,
            body_force,
            &format!("nu = {nu}, lambda/mu = {:.0}", lambda / mu),
        );

        assert!(
            l2_rate > degree as f64 + 1.0 - 0.35,
            "nu = {nu}: L2 converged at {l2_rate:.3}, expected about {}",
            degree + 1
        );
        assert!(
            h1_rate > degree as f64 - 0.35,
            "nu = {nu}: H1 converged at {h1_rate:.3}, expected about {degree}"
        );
    }
}

/// Raising `p` on a fixed mesh must reduce the error sharply. A scheme can show
/// the right `h`-rate at every order while a high-order basis quietly fails to
/// deliver its extra accuracy, and no `h`-refinement test would notice.
#[test]
fn raising_the_polynomial_degree_reduces_the_error_on_a_fixed_mesh() {
    let meshes = refinement_sequence(&unit_square(), COARSEST_AREA, 1);
    let mesh = &meshes[0];
    let (lambda, mu) = lame(0.3, PlaneState::Strain);
    let body_force = compressible_body_force(lambda, mu);

    let mut previous: Option<f64> = None;
    for degree in 1..=4 {
        let reference = ReferenceElement::new(degree);
        let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

        let equation = LinearElasticity::from_youngs(YOUNGS, 0.3, PlaneState::Strain, body_force);
        let boundary = Dirichlet(|x: [f64; 2], _: [f64; 2], _: f64| compressible(x));
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
        let map = BoundaryMap::uniform(mesh, 0);

        let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "p = {degree}: {report:?}");

        let error = solution.l2_error(mesh, &fine, compressible);
        if let Some(previous) = previous {
            assert!(
                error < previous / 3.0,
                "p = {degree} gave L2 error {error:.3e} against {previous:.3e} at p = {}",
                degree - 1
            );
        }
        previous = Some(error);
    }
}
