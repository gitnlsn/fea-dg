//! Sod's shock tube, against the exact Riemann solution.
//!
//! This is the definitive correctness test for the Euler path, and it is the
//! only one that can catch the failure that matters most: a **shock in the wrong
//! place**.
//!
//! Every other benchmark here measures a rate, and a rate cannot see this. A
//! scheme whose discretisation is not genuinely conservative -- one written in
//! pressure and velocity rather than in mass, momentum and energy -- converges
//! perfectly smoothly, at the full order, to a solution whose shock moves at the
//! wrong speed. The error against the truth stops falling at some fixed level
//! and nothing in a convergence table says why.
//!
//! The problem is one-dimensional, and is solved here on a two-dimensional mesh
//! in a channel: a jump across `x = 1/2`, reflecting walls along the channel and
//! open ends. So it also tests that a genuinely 1D solution stays 1D -- nothing
//! should ever develop a `y` velocity.
//!
//! Errors are measured in `L1`, not `L2`. At a discontinuity the `L2` error is
//! dominated by the handful of elements straddling the jump, where any scheme is
//! `O(1)` wrong, so it measures the width of the smear rather than the accuracy
//! of everything else. `L1` is the norm the theory states its rates in for
//! discontinuous solutions.

mod benchmarks;

use benchmarks::{exact_riemann, structured_rectangle, SOD_LEFT, SOD_RIGHT};

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Transmissive};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::limiter::{PositivityLimiter, SlopeLimiter};
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::solver::transient::{solve_transient, TransientOptions};
use fea_dg::{Euler, Primitive, SlipWall};

/// Where the diaphragm sits, and how long the tube is run for. At `t = 0.2` the
/// shock has travelled about a third of the way to the open end and no wave has
/// reached a boundary, so the ends play no part in the answer.
const DIAPHRAGM: f64 = 0.5;
const END_TIME: f64 = 0.2;

/// The exact solution, as a function of position and time.
fn exact(gas: &Euler, point: [f64; 2], time: f64) -> Primitive {
    let similarity = if time > 0.0 {
        (point[0] - DIAPHRAGM) / time
    } else if point[0] < DIAPHRAGM {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    let state = exact_riemann(gas.gamma, SOD_LEFT, SOD_RIGHT, similarity);
    Primitive {
        density: state.density,
        velocity: [state.velocity, 0.0],
        pressure: state.pressure,
    }
}

struct Measured {
    elements: usize,
    h: f64,
    density_l1: f64,
    pressure_l1: f64,
    /// The integrated transverse velocity. A one-dimensional problem has none,
    /// so all of this is manufactured by the scheme.
    transverse: f64,
    steps: usize,
}

/// Runs the tube on a channel `cells` long and reports the error at `END_TIME`.
fn run(cells: usize, degree: usize) -> Measured {
    // A short, wide channel: enough rows that the transverse direction is real
    // rather than a single layer of elements, few enough to stay cheap.
    let height = 4.0 / cells as f64;
    let mesh = structured_rectangle([0.0, 0.0], [1.0, height], cells, 2);
    let reference = ReferenceElement::new(degree);
    let gas = Euler::air();

    // Walls along the channel, open at both ends. The tags come from the outward
    // normal: a wall faces across the channel, an end faces along it.
    let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0].abs() > 0.5));
    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&SlipWall, &Transmissive];
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

    let initial = Solution::<4>::project(&mesh, &reference, |point| {
        gas.conserved(&exact(&gas, point, 0.0))
    });

    let mut slope = SlopeLimiter::<4>::new(&mesh, &reference, 0.0);
    let mut positivity = PositivityLimiter::<4>::new(&reference);
    let mut limit = |coefficients: &mut [f64]| {
        slope.apply(coefficients);
        positivity.apply(coefficients, &gas);
    };

    let options = TransientOptions {
        end_time: END_TIME,
        cfl: 0.3,
        ..TransientOptions::default()
    };
    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut limit, |_, _, _| {});
    assert!(report.completed(), "the tube did not finish: {report:?}");

    // L1 errors, integrated with the solve's own rule -- the integrand is
    // discontinuous, so a finer rule would not make the integral more accurate.
    let (mut density_l1, mut pressure_l1, mut transverse) = (0.0, 0.0, 0.0f64);
    let mut area = 0.0;
    for element in 0..mesh.n_elements() {
        let determinant = mesh.geometry(element).det_jacobian;
        for point in 0..reference.n_volume_points() {
            let weight = determinant * reference.volume_weights()[point];
            let position = mesh.map_to_physical(element, reference.volume_points()[point]);
            let state = final_state.evaluate_at_volume_point(element, &reference, point);
            let truth = exact(&gas, position, END_TIME);

            area += weight;
            density_l1 += weight * (state[0] - truth.density).abs();
            pressure_l1 += weight * (gas.pressure(&state) - truth.pressure).abs();
            transverse += weight * (state[2] / state[0]).abs();
        }
    }

    Measured {
        elements: mesh.n_elements(),
        h: mesh.max_diameter(),
        density_l1: density_l1 / area,
        pressure_l1: pressure_l1 / area,
        transverse: transverse / area,
        steps: report.steps,
    }
}

/// The exact solver itself, checked against Sod's published star state before
/// anything is compared to it. A benchmark measured against a wrong reference is
/// worse than no benchmark.
#[test]
fn the_exact_riemann_solver_reproduces_sods_known_star_state() {
    // Between the contact and the shock the pressure and velocity take the
    // classical values p* = 0.30313, u* = 0.92745.
    let between = exact_riemann(1.4, SOD_LEFT, SOD_RIGHT, 1.0);
    assert!(
        (between.pressure - 0.30313).abs() < 1e-4,
        "star pressure came out as {}",
        between.pressure
    );
    assert!(
        (between.velocity - 0.92745).abs() < 1e-4,
        "star velocity came out as {}",
        between.velocity
    );

    // Densities either side of the contact differ; pressure and velocity do not.
    let left_of_contact = exact_riemann(1.4, SOD_LEFT, SOD_RIGHT, 0.5);
    let right_of_contact = exact_riemann(1.4, SOD_LEFT, SOD_RIGHT, 1.5);
    assert!((left_of_contact.pressure - right_of_contact.pressure).abs() < 1e-9);
    assert!((left_of_contact.velocity - right_of_contact.velocity).abs() < 1e-9);
    assert!(
        left_of_contact.density > right_of_contact.density * 1.5,
        "the contact should carry a real density jump"
    );

    // Far from the diaphragm nothing has happened yet.
    let far_left = exact_riemann(1.4, SOD_LEFT, SOD_RIGHT, -100.0);
    let far_right = exact_riemann(1.4, SOD_LEFT, SOD_RIGHT, 100.0);
    assert_eq!(far_left, SOD_LEFT);
    assert_eq!(far_right, SOD_RIGHT);
}

/// The scheme reproduces all three waves, and the error falls as the mesh is
/// refined.
///
/// The rate is not asserted against a target. For a solution with a shock in it
/// the `L1` rate of any scheme is capped at one whatever the polynomial degree,
/// and the constant depends on how many elements the shock happens to straddle
/// -- so what is asserted is that the error is small and that refinement helps,
/// which is the honest statement.
#[test]
fn the_shock_tube_converges_to_the_exact_solution() {
    let degree = 1;
    let mut previous: Option<Measured> = None;

    println!("  elements       h    density L1    pressure L1     rate     steps");
    for cells in [100usize, 200, 400] {
        let measured = run(cells, degree);
        let rate = previous.as_ref().map_or(f64::NAN, |previous| {
            (previous.density_l1 / measured.density_l1).ln() / (previous.h / measured.h).ln()
        });
        println!(
            "  {:8}  {:7.5}  {:11.4e}  {:11.4e}  {:7.2}  {:8}",
            measured.elements, measured.h, measured.density_l1, measured.pressure_l1, rate, measured.steps
        );

        if let Some(previous) = &previous {
            assert!(
                measured.density_l1 < previous.density_l1,
                "refining from {} to {} elements raised the density error from {} to {}",
                previous.elements,
                measured.elements,
                previous.density_l1,
                measured.density_l1
            );
        }
        previous = Some(measured);
    }

    let finest = previous.expect("the sweep ran");
    assert!(
        finest.density_l1 < 0.02,
        "density is off by {} in L1 at the finest level",
        finest.density_l1
    );
    assert!(
        finest.pressure_l1 < 0.02,
        "pressure is off by {} in L1 at the finest level",
        finest.pressure_l1
    );
}

/// A one-dimensional problem on a two-dimensional mesh stays one-dimensional in
/// the limit: the transverse velocity the scheme manufactures converges away at
/// the same first-order rate as everything else.
///
/// It does **not** vanish pointwise, and cannot. The tiling splits every cell
/// along the same diagonal, so it is not symmetric about the channel's axis, and
/// the two triangles of a cell see a shock crossing them differently. What that
/// produces is confined to the element or two the shock is passing through, and
/// there -- as for any quantity at a discontinuity -- the error is `O(1)` and
/// stays `O(1)` under refinement. Only its extent shrinks.
///
/// So the measure is the integral, not the maximum. Measured at `p = 1`:
///
/// | cells across the tube | 100 | 200 | 400 | 800 |
/// |---|---|---|---|---|
/// | integrated transverse velocity | `1.3e-3` | `6.3e-4` | `3.0e-4` | `1.5e-4` |
///
/// while the pointwise maximum sits at about `5.6e-2` at every one of them.
#[test]
fn the_transverse_velocity_a_one_dimensional_problem_manufactures_converges_away() {
    let coarse = run(100, 1);
    let fine = run(200, 1);
    println!(
        "transverse velocity: {:.4e} at {} elements, {:.4e} at {}",
        coarse.transverse, coarse.elements, fine.transverse, fine.elements
    );

    assert!(
        coarse.transverse < 5e-3,
        "a transverse velocity of {} is too large to be a shock artefact",
        coarse.transverse
    );
    let rate = (coarse.transverse / fine.transverse).ln() / (coarse.h / fine.h).ln();
    assert!(
        rate > 0.8,
        "the transverse velocity converged at rate {rate}; it should fall with the mesh"
    );
}

/// A higher degree does **not** pay off across a shock with this limiter, and
/// that is worth recording rather than discovering.
///
/// Measured on a fixed 100-cell tube, `p = 2` gives a density `L1` error of
/// `6.4e-3` against `p = 1`'s `4.3e-3` -- half again as bad, for nearly twice
/// the work.
///
/// The cause is the limiter, not the discretisation. It scales *every* mode
/// above the constant one by a single factor, so an element it touches at all is
/// reduced to a linear reconstruction whatever its degree -- and a degree-two
/// reconstruction wanders further from its cell average than a linear one, so it
/// trips the bracket more often and is limited more aggressively. The extra
/// modes are paid for and then discarded.
///
/// The remedy is a hierarchical limiter, which limits mode by mode and keeps the
/// degree-two content where only the degree-three content was troubled. That is
/// a worthwhile improvement and is not implemented here.
///
/// The assertion is therefore not that `p = 2` wins, but that it is not
/// *catastrophically* worse -- which would mean something beyond limiting was
/// wrong. If a future limiter makes `p = 2` win, this test keeps passing and its
/// documentation is what needs updating.
#[test]
fn a_higher_degree_does_not_pay_off_across_a_shock_with_this_limiter() {
    let linear = run(100, 1);
    let quadratic = run(100, 2);
    println!(
        "p = 1: L1 {:.4e} in {} steps; p = 2: L1 {:.4e} in {} steps",
        linear.density_l1, linear.steps, quadratic.density_l1, quadratic.steps
    );
    assert!(
        quadratic.density_l1 < 2.0 * linear.density_l1,
        "p = 2 gave {} against p = 1's {}, which is worse than limiting alone explains",
        quadratic.density_l1,
        linear.density_l1
    );
}
