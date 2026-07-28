//! Order of accuracy for transport of a smooth profile.
//!
//! The manufactured solution is
//!
//! ```text
//! u(x, y, t) = sin(2 pi (x - a_x t)) sin(2 pi (y - a_y t))
//! ```
//!
//! which satisfies `du/dt + div(a u) = 0` exactly for a constant `a`, so the
//! benchmark needs no source term and there is nothing to project: the whole
//! error is the scheme's.
//!
//! ## Why the table stops at `p = 2`
//!
//! The stepping is third order and the CFL condition ties `dt` to `h`, so the
//! temporal error is `O(h^3)` however fine the mesh. At `p = 1` and `p = 2` the
//! spatial error is `O(h^2)` and `O(h^3)`, so the temporal part is at worst the
//! same order and the measured rate is the spatial one. At `p = 3` the spatial
//! error would be `O(h^4)` and the measurement would report 3 -- correctly, as
//! the rate of the scheme as a whole, and uselessly, as evidence about the
//! discretisation.
//!
//! A rate of 3 at `p = 3` is therefore **not** a bug, and driving it to 4 would
//! mean shrinking `dt` far below the stability limit purely to measure
//! something. What is worth asserting at `p = 3` is that the error still falls
//! when the degree rises on a fixed mesh, which is the last test here.

mod benchmarks;

use benchmarks::{fitted_rate, refinement_sequence, transient_table, unit_square, Level};

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet};
use fea_dg::mesh::dg_mesh::DgMesh;
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::solver::transient::{no_limiting, solve_transient, TransientOptions};
use fea_dg::Transport;

use std::f64::consts::TAU;

/// Coarsest area target. Smaller than the steady benchmarks' because a transient
/// run costs a few hundred operator applications rather than a few hundred
/// conjugate-gradient iterations, and the levels have to stay affordable.
const COARSEST_AREA: f64 = 0.02;
const LEVELS: usize = 3;

/// The transport velocity. Deliberately not axis-aligned and not diagonal, so no
/// face of any mesh is square to it and none is parallel to it.
const VELOCITY: [f64; 2] = [1.0, 0.5];

/// Short enough to keep the run cheap, long enough that the profile has crossed
/// several elements and the boundary has been in play throughout.
const END_TIME: f64 = 0.25;

fn exact(point: [f64; 2], time: f64) -> [f64; 1] {
    let [x, y] = point;
    [(TAU * (x - VELOCITY[0] * time)).sin() * (TAU * (y - VELOCITY[1] * time)).sin()]
}

fn exact_gradient(point: [f64; 2], time: f64) -> [[f64; 2]; 1] {
    let [x, y] = point;
    let (px, py) = (TAU * (x - VELOCITY[0] * time), TAU * (y - VELOCITY[1] * time));
    [[TAU * px.cos() * py.sin(), TAU * px.sin() * py.cos()]]
}

/// Transports the exact profile on one mesh and measures the error at the end.
fn level(mesh: &DgMesh, degree: usize) -> Level {
    let reference = ReferenceElement::new(degree);
    let equation = Transport::new(VELOCITY);

    // Exact data all round. At inflow it is what enters; at outflow the scheme
    // ignores it, which is itself part of what the rate is measuring.
    let condition = Dirichlet(|x: [f64; 2], _: [f64; 2], t: f64| exact(x, t));
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(mesh, 0);
    let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(mesh, &reference, |x| exact(x, 0.0));
    let options = TransientOptions {
        end_time: END_TIME,
        // Comfortably inside the stability limit, so the measurement is of the
        // scheme rather than of how close the step was to blowing up.
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});
    assert!(report.completed(), "the run did not finish: {report:?}");

    // Errors are integrated with a rule far finer than the solve used, so the
    // quadrature error sits well below the discretisation error being measured.
    let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

    Level {
        elements: mesh.n_elements(),
        h: mesh.max_diameter(),
        l2: final_state.l2_error(mesh, &fine, |x| exact(x, END_TIME)),
        h1: final_state.broken_h1_error(mesh, &fine, |x| exact_gradient(x, END_TIME)),
        iterations: report.steps,
        relative_residual: report.smallest_step,
    }
}

#[test]
fn linear_advection_converges_at_the_optimal_order() {
    let meshes = refinement_sequence(&unit_square(), COARSEST_AREA, LEVELS);

    for degree in 1..=2 {
        let levels: Vec<Level> = meshes.iter().map(|mesh| level(mesh, degree)).collect();

        let l2_rate = fitted_rate(&levels, |level| level.l2);
        let h1_rate = fitted_rate(&levels, |level| level.h1);
        println!("p = {degree}   fitted L2 rate {l2_rate:.2}, H1 rate {h1_rate:.2}");
        print!("{}", transient_table(&levels));

        assert!(
            l2_rate > degree as f64 + 1.0 - 0.25,
            "p = {degree}: L2 converged at {l2_rate}, expected about {}{}",
            degree + 1,
            transient_table(&levels)
        );
        assert!(
            h1_rate > degree as f64 - 0.25,
            "p = {degree}: H1 converged at {h1_rate}, expected about {degree}{}",
            transient_table(&levels)
        );
    }
}

/// What is worth asserting at `p = 3`, where the temporal error caps the
/// measured rate: the error on a fixed mesh still falls as the degree rises.
///
/// This is the statement a user actually cares about -- raising the degree is
/// worth doing -- and unlike a rate it is not confounded by the stepping.
#[test]
fn raising_the_degree_lowers_the_error_on_a_fixed_mesh() {
    let mesh = benchmarks::mesh_polygon(&unit_square(), COARSEST_AREA / 4.0);

    let mut previous = f64::INFINITY;
    for degree in 1..=3 {
        let measured = level(&mesh, degree);
        println!(
            "p = {degree}   {} elements, L2 {:.4e}, {} steps",
            measured.elements, measured.l2, measured.iterations
        );
        assert!(
            measured.l2 < previous,
            "p = {degree} has L2 error {} against {previous} at the degree below",
            measured.l2
        );
        previous = measured.l2;
    }
}

/// The rate is a property of the scheme, not of the mesh generator. Measured on
/// a structured tiling as well, where `h` is known exactly rather than fitted,
/// so a rate that only appears on unstructured meshes would show up as a
/// disagreement between the two.
#[test]
fn the_optimal_order_also_appears_on_a_structured_tiling() {
    let degree = 2;
    let mut levels = Vec::new();

    for cells in [8usize, 16, 24] {
        let mesh = benchmarks::structured_rectangle([0.0, 0.0], [1.0, 1.0], cells, cells);
        levels.push(level(&mesh, degree));
    }

    let l2_rate = fitted_rate(&levels, |level| level.l2);
    println!("structured, p = {degree}   fitted L2 rate {l2_rate:.2}");
    print!("{}", transient_table(&levels));

    assert!(
        l2_rate > degree as f64 + 1.0 - 0.25,
        "structured L2 converged at {l2_rate}{}",
        transient_table(&levels)
    );
}
