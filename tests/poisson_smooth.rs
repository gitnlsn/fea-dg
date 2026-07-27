//! The headline benchmark: order of accuracy on a smooth Poisson problem.
//!
//! ```text
//! -laplacian u = 2 pi^2 sin(pi x) sin(pi y)   on the unit square
//!            u = 0                            on the boundary
//! ```
//!
//! whose exact solution is `sin(pi x) sin(pi y)`. This is the problem every DG
//! paper on elliptic problems reports, and theory gives `O(h^{p+1})` in L2 and
//! `O(h^p)` in the broken H1 seminorm.
//!
//! Meshes come from the mesher, not from a structured tiling. A rate measured
//! only on right-isoceles triangles in perfect rows is weak evidence: several
//! error terms are antisymmetric on such a mesh and cancel, so a scheme can show
//! the right order there and lose it on anything real. The cost is that `h` is
//! controlled only statistically -- the mesher meets an area target, not a
//! diameter target -- so rates are least-squares fitted against the measured
//! diameter and judged with a tolerance that admits that noise.

mod benchmarks;

use benchmarks::{fitted_rate, refinement_sequence, table, unit_square, Level};

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet, Neumann, Robin};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::{solve_steady, Poisson, SteadyOptions};

use std::f64::consts::PI;

fn exact([x, y]: [f64; 2]) -> f64 {
    (PI * x).sin() * (PI * y).sin()
}

fn exact_gradient([x, y]: [f64; 2]) -> [f64; 2] {
    [
        PI * (PI * x).cos() * (PI * y).sin(),
        PI * (PI * x).sin() * (PI * y).cos(),
    ]
}

fn source([x, y]: [f64; 2]) -> f64 {
    2.0 * PI * PI * (PI * x).sin() * (PI * y).sin()
}

/// Coarsest area target. Quartered per level, so three levels span a factor of
/// four in `h` -- enough to fit a rate, small enough that `p = 3` on the finest
/// mesh stays quick.
const COARSEST_AREA: f64 = 0.02;
const LEVELS: usize = 3;

#[test]
fn homogeneous_dirichlet_converges_at_the_optimal_order() {
    let meshes = refinement_sequence(&unit_square(), COARSEST_AREA, LEVELS);

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        // The error norm is integrated far more accurately than the solve, so
        // that quadrature error in the measurement cannot be mistaken for a
        // floor in the rate being measured.
        let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

        let mut levels = Vec::new();
        for mesh in &meshes {
            let equation = Poisson::new(source);
            let boundary = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
            let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
            let map = BoundaryMap::uniform(mesh, 0);

            let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);
            let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
            assert!(
                report.converged,
                "p = {degree} on {} elements did not converge: {report:?}",
                mesh.n_elements()
            );

            levels.push(Level {
                elements: mesh.n_elements(),
                h: mesh.max_diameter(),
                l2: solution.l2_error(mesh, &fine, |x| [exact(x)]),
                h1: solution.broken_h1_error(mesh, &fine, |x| [exact_gradient(x)]),
                iterations: report.iterations,
                relative_residual: report.residual_norm / report.initial_norm,
            });
        }

        let l2_rate = fitted_rate(&levels, |level| level.l2);
        let h1_rate = fitted_rate(&levels, |level| level.h1);

        // Printed so `cargo test -- --nocapture` produces the convergence table
        // itself, not merely the verdict on it. The table is the result a reader
        // wants to compare against a published one.
        println!(
            "p = {degree}   fitted L2 rate {l2_rate:.2}, H1 rate {h1_rate:.2}{}",
            table(&levels)
        );

        assert!(
            l2_rate > degree as f64 + 1.0 - 0.25,
            "p = {degree}: L2 converged at {l2_rate:.3}, expected about {}{}",
            degree + 1,
            table(&levels)
        );
        assert!(
            h1_rate > degree as f64 - 0.25,
            "p = {degree}: H1 converged at {h1_rate:.3}, expected about {degree}{}",
            table(&levels)
        );
    }
}

/// The same problem with a different condition on each side, so the boundary
/// paths are exercised at full order rather than only through homogeneous data.
///
/// The exact solution vanishes on the whole boundary of the unit square, so the
/// Dirichlet data is still zero -- but the Neumann and Robin data are not, and
/// they are what this measures.
#[test]
fn mixed_boundary_conditions_converge_at_the_optimal_order() {
    let meshes = refinement_sequence(&unit_square(), COARSEST_AREA, LEVELS);
    const COEFFICIENT: f64 = 2.0;

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

        let mut levels = Vec::new();
        for mesh in &meshes {
            let equation = Poisson::new(source);

            let dirichlet = Dirichlet(|x: [f64; 2], _: [f64; 2], _: f64| [exact(x)]);
            let neumann = Neumann(|x: [f64; 2], normal: [f64; 2], _: f64| {
                let g = exact_gradient(x);
                [-(g[0] * normal[0] + g[1] * normal[1])]
            });
            let robin = Robin::absorbing([COEFFICIENT], |x: [f64; 2], normal: [f64; 2], _: f64| {
                let g = exact_gradient(x);
                [COEFFICIENT * exact(x) + g[0] * normal[0] + g[1] * normal[1]]
            });
            let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&dirichlet, &neumann, &robin];

            // Left and right get Dirichlet, the bottom Neumann, the top Robin.
            let map = BoundaryMap::classify(mesh, |_, normal| {
                if normal[1] < -0.5 {
                    1
                } else if normal[1] > 0.5 {
                    2
                } else {
                    0
                }
            });

            let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);
            let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
            assert!(
                report.converged,
                "p = {degree} on {} elements did not converge: {report:?}",
                mesh.n_elements()
            );

            levels.push(Level {
                elements: mesh.n_elements(),
                h: mesh.max_diameter(),
                l2: solution.l2_error(mesh, &fine, |x| [exact(x)]),
                h1: solution.broken_h1_error(mesh, &fine, |x| [exact_gradient(x)]),
                iterations: report.iterations,
                relative_residual: report.residual_norm / report.initial_norm,
            });
        }

        let l2_rate = fitted_rate(&levels, |level| level.l2);
        let h1_rate = fitted_rate(&levels, |level| level.h1);

        assert!(
            l2_rate > degree as f64 + 1.0 - 0.3,
            "p = {degree}, mixed conditions: L2 converged at {l2_rate:.3}{}",
            table(&levels)
        );
        assert!(
            h1_rate > degree as f64 - 0.3,
            "p = {degree}, mixed conditions: H1 converged at {h1_rate:.3}{}",
            table(&levels)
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

    let mut previous: Option<f64> = None;
    for degree in 1..=4 {
        let reference = ReferenceElement::new(degree);
        let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

        let equation = Poisson::new(source);
        let boundary = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
        let map = BoundaryMap::uniform(mesh, 0);

        let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "p = {degree}: {report:?}");

        let error = solution.l2_error(mesh, &fine, |x| [exact(x)]);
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
