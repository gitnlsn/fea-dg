//! What transport must do, stated as properties rather than as rates.
//!
//! A convergence table says the scheme approaches the right answer as the mesh
//! is refined. It does not say the answer is conservative, or stable, or that a
//! boundary lets a wave out instead of reflecting it -- and a scheme can be
//! wrong in all three ways while converging, because each of those errors falls
//! with `h` too. These are the statements that hold at *every* mesh size, so a
//! failure is a failure rather than a slightly disappointing number.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet, Neumann};
use fea_dg::mesh::dg_mesh::DgMesh;
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::solver::transient::{no_limiting, solve_transient, stable_time_step, TransientOptions};
use fea_dg::Transport;

/// The standard mollifier: infinitely smooth, and **exactly** zero outside a
/// disc of radius `radius` rather than merely small there.
///
/// A Gaussian would be the obvious choice and is the wrong one for a
/// conservation test. Its tail at the boundary is around `1e-5` of its peak for
/// any width wide enough to resolve, and at an inflow wall that tail is not
/// transported out but replaced by the prescribed value -- a genuine mass sink,
/// correct behaviour for the boundary condition, and indistinguishable in the
/// result from the scatter bug the test is looking for.
fn bump(centre: [f64; 2], radius: f64) -> impl Fn([f64; 2]) -> [f64; 1] {
    move |[x, y]| {
        let scaled =
            ((x - centre[0]).powi(2) + (y - centre[1]).powi(2)) / (radius * radius);
        if scaled >= 1.0 {
            [0.0]
        } else {
            [(-1.0 / (1.0 - scaled)).exp()]
        }
    }
}

/// A field transported by a constant velocity, with data on the boundary that
/// matches it exactly, must come back unchanged.
///
/// This is the sharpest test in the file, because a uniform field lies in the
/// discrete space at every degree, so there is no discretisation error to hide
/// behind: the volume term and the face terms have to cancel to machine
/// precision on every element, including the boundary ones. A sign error
/// anywhere in the numerical flux, a mismatched face pairing, or a wrongly
/// oriented normal all break it immediately.
#[test]
fn a_uniform_field_is_transported_without_change() {
    const LEVEL: f64 = 2.75;

    for degree in 1..=3 {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let reference = ReferenceElement::new(degree);
        let equation = Transport::new([1.0, 0.5]);

        let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [LEVEL]);
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
        let map = BoundaryMap::uniform(&mesh, 0);
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

        let initial = Solution::<1>::project(&mesh, &reference, |_| [LEVEL]);
        let options = TransientOptions {
            end_time: 0.5,
            ..TransientOptions::default()
        };

        let (final_state, report) =
            solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

        assert!(report.completed(), "p = {degree}: {report:?}");
        let error = final_state.l2_error(&mesh, &reference, |_| [LEVEL]);
        assert!(
            error < 1e-12,
            "p = {degree}: a uniform field drifted by {error} over {} steps",
            report.steps
        );
    }
}

/// With no inflow, the upwind flux is dissipative: the discrete `L2` norm can
/// only fall. Checked after **every step**, not merely at the end, because a
/// scheme that grows and then leaves the domain would pass an end-state check.
///
/// This is the test that catches taking the advective flux from the wrong side
/// of a face. A downwind flux is unconditionally unstable and shows up here
/// within a handful of steps, where an end-state check would only see a field
/// that had already gone to infinity and might read as a time-step problem.
#[test]
fn the_l2_norm_never_grows_under_upwind_transport() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 6, 6);
    let reference = ReferenceElement::new(2);
    let equation = Transport::new([1.0, 0.3]);

    let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(&mesh, &reference, bump([0.35, 0.5], 0.12));

    // One step per frame, so "every step" is literal.
    let step = stable_time_step(&operator, &initial, 0.5);
    const STEPS: usize = 120;
    let options = TransientOptions {
        end_time: step * STEPS as f64,
        fixed_step: Some(step),
        frames: STEPS + 1,
        ..TransientOptions::default()
    };

    let mut previous = f64::INFINITY;
    let mut worst_growth = 0.0f64;
    let (_, report) = solve_transient(
        &mut operator,
        initial,
        &options,
        &mut no_limiting(),
        |frame, time, state| {
            let norm = state.l2_error(&mesh, &reference, |_| [0.0]);
            if frame > 0 {
                worst_growth = worst_growth.max(norm - previous);
                assert!(
                    norm <= previous + 1e-14,
                    "at t = {time} the L2 norm rose from {previous} to {norm}"
                );
            }
            previous = norm;
        },
    );

    assert!(report.completed(), "{report:?}");
    assert!(worst_growth <= 1e-14, "worst growth over a step was {worst_growth}");
}

/// Interior faces conserve mass **exactly**: the same numerical flux is added to
/// one element and subtracted from the other, and the constant mode takes the
/// same value at both, so the total is a telescoping sum whatever the flux
/// happens to be.
///
/// Stated on the spatial operator rather than on a run, because that is where
/// the claim is exact. `d/dt` of the total mass is the integral of `rate`, and
/// with the profile exactly zero on every boundary element the boundary flux is
/// exactly zero -- so the integral must be zero to machine precision, with no
/// discretisation error anywhere in the statement. Any drift here is a scatter
/// bug: a mismatched quadrature-point pairing, a sign error in the right
/// element's contribution, or a normal pointing the wrong way.
#[test]
fn the_spatial_operator_conserves_mass_exactly_away_from_the_boundary() {
    for degree in 1..=3 {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 8, 8);
        let reference = ReferenceElement::new(degree);
        // A velocity square to nothing, so every face pairing is exercised.
        let equation = Transport::new([0.8, -0.6]);

        let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
        let map = BoundaryMap::uniform(&mesh, 0);
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

        // Support is the disc of radius 0.15 about the centre, which does not
        // reach the outermost ring of elements at h = 0.125.
        let state = Solution::<1>::project(&mesh, &reference, bump([0.5, 0.5], 0.15));

        let mut rate = vec![0.0; operator.len()];
        operator.rate(state.coefficients(), &mut rate);

        let drift = Solution::<1>::from_coefficients(mesh.n_elements(), reference.n_modes(), rate)
            .integral(&mesh, &reference)[0];
        let mass = state.integral(&mesh, &reference)[0];

        assert!(
            drift.abs() < 1e-15,
            "p = {degree}: mass changes at {drift} per unit time with nothing at the boundary \
             (total mass {mass})"
        );
    }
}

/// The same statement over a whole run, where it is no longer exact.
///
/// Once the scheme steps, an under-resolved profile develops the small
/// oscillations any high-order method does, those spread a few cells, and what
/// reaches the wall is genuinely lost through it -- correct behaviour, since the
/// inflow condition prescribes zero rather than transporting the trace out. So
/// the residual here measures resolution, not conservation, and it falls away
/// under refinement: at `p = 2` the relative drift goes `1.2e-4`, `4.8e-8`,
/// `3.1e-10` over `8`, `16` and `32` cells a side. The exact statement is the
/// test above.
#[test]
fn a_resolved_profile_keeps_its_mass_across_a_whole_run() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 16, 16);
    let reference = ReferenceElement::new(2);
    let equation = Transport::new([1.0, 0.0]);

    let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(&mesh, &reference, bump([0.3, 0.5], 0.15));
    let start = initial.integral(&mesh, &reference)[0];

    // Support is x in [0.15, 0.45] at t = 0 and [0.45, 0.75] at t = 0.3, clear
    // of every wall throughout.
    let options = TransientOptions {
        end_time: 0.3,
        frames: 16,
        ..TransientOptions::default()
    };

    let mut worst = 0.0f64;
    let (_, report) = solve_transient(
        &mut operator,
        initial,
        &options,
        &mut no_limiting(),
        |_, _, state| {
            let mass = state.integral(&mesh, &reference)[0];
            worst = worst.max((mass - start).abs() / start.abs());
        },
    );

    assert!(report.completed(), "{report:?}");
    assert!(
        worst < 1e-6,
        "mass drifted by {worst} relative over {} steps",
        report.steps
    );
}

/// A wave reaching the downstream boundary must leave. The condition there
/// prescribes a value of zero, and at outflow that value is correctly ignored --
/// the flux is taken from inside the domain, so nothing is reflected.
///
/// A scheme that imposed the data at outflow would hold the trace at zero, and
/// the mismatch would send a wave back inside; a scheme with an inflated wave
/// speed would do the same thing more weakly. Either leaves residue behind.
#[test]
fn an_outflow_boundary_lets_a_pulse_leave_without_reflection() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 8, 8);
    let reference = ReferenceElement::new(2);
    let equation = Transport::new([1.0, 0.0]);

    let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(&mesh, &reference, bump([0.5, 0.5], 0.1));
    let start = initial.l2_error(&mesh, &reference, |_| [0.0]);

    // Speed 1 over a unit square: t = 1.5 is ample for the whole profile to
    // cross the far wall.
    let options = TransientOptions {
        end_time: 1.5,
        ..TransientOptions::default()
    };

    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

    assert!(report.completed(), "{report:?}");
    let residue = final_state.l2_error(&mesh, &reference, |_| [0.0]);
    assert!(
        residue < 1e-6 * start,
        "after the pulse left, {residue} remained of an initial {start}"
    );
}

/// A boundary condition whose data varies with time must be sampled at each
/// Runge-Kutta stage's own time, not once per step.
///
/// The test transports a sinusoid injected at the inflow wall and compares
/// against the exact solution, which is that sinusoid translated. Sampling every
/// stage at the start of the step is a first-order error in time, so it survives
/// the free-stream test and every constant-data test in this file, and shows up
/// only here.
#[test]
fn an_inflow_wall_injects_time_dependent_data_at_the_right_stage_times() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 10, 10);
    let reference = ReferenceElement::new(3);
    let speed = 1.0;
    let equation = Transport::new([speed, 0.0]);

    // u(x, t) = sin(2 pi (x - t)); at the inflow wall x = 0 that is sin(-2 pi t).
    let exact = move |[x, _]: [f64; 2], t: f64| (std::f64::consts::TAU * (x - speed * t)).sin();

    let condition = Dirichlet(move |x: [f64; 2], _: [f64; 2], t: f64| [exact(x, t)]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(&mesh, &reference, |x| [exact(x, 0.0)]);
    let end_time = 0.35;
    let options = TransientOptions {
        end_time,
        cfl: 0.4,
        ..TransientOptions::default()
    };

    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

    assert!(report.completed(), "{report:?}");
    let error = final_state.l2_error(&mesh, &reference, |x| [exact(x, end_time)]);
    assert!(
        error < 2e-4,
        "transported sinusoid is off by {error} after {} steps",
        report.steps
    );
}

/// A flux condition says nothing about the state, so its ghost is the interior
/// trace and the face is transparent. With such a condition all round, a pulse
/// leaves exactly as it does through an outflow Dirichlet wall -- and the two
/// must agree, because at outflow neither is imposing anything.
#[test]
fn a_flux_condition_and_an_outflow_value_condition_agree_at_outflow() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 6, 6);
    let reference = ReferenceElement::new(2);
    let equation = Transport::new([1.0, 0.0]);
    let initial = Solution::<1>::project(&mesh, &reference, bump([0.7, 0.5], 0.1));

    let options = TransientOptions {
        end_time: 0.2,
        fixed_step: Some(1e-3),
        ..TransientOptions::default()
    };

    let run = |condition: &dyn BoundaryCondition<1>| {
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![condition];
        let map = BoundaryMap::uniform(&mesh, 0);
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
        let (state, report) = solve_transient(
            &mut operator,
            initial.clone(),
            &options,
            &mut no_limiting(),
            |_, _, _| {},
        );
        assert!(report.completed(), "{report:?}");
        state
    };

    let dirichlet = run(&Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]));
    let neumann = run(&Neumann(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]));

    // The bump starts at x = 0.7 moving right, so every boundary face it reaches
    // is outflow and the two conditions cannot differ there. The inflow wall at
    // x = 0 never sees anything but zero, where they agree as well.
    let difference = neumann
        .coefficients()
        .iter()
        .zip(dirichlet.coefficients())
        .fold(0.0f64, |worst, (a, b)| worst.max((a - b).abs()));
    assert!(
        difference < 1e-12,
        "the two conditions differed by {difference} at outflow"
    );
}

/// The mesher's own unstructured output, rather than a tiling whose every
/// element is the same shape and whose normals point four ways. A face pairing
/// or normal-orientation bug can be invisible on a structured grid.
#[test]
fn a_uniform_field_survives_transport_on_an_unstructured_mesh() {
    const LEVEL: f64 = -1.5;

    let mesh = benchmarks::mesh_polygon(&benchmarks::unit_square(), 0.01);
    let reference = ReferenceElement::new(2);
    let equation = Transport::new([0.8, -0.6]);

    let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [LEVEL]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(&mesh, &reference, |_| [LEVEL]);
    let options = TransientOptions {
        end_time: 0.25,
        ..TransientOptions::default()
    };

    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

    assert!(report.completed(), "{report:?}");
    let error = final_state.l2_error(&mesh, &reference, |_| [LEVEL]);
    assert!(
        error < 1e-12,
        "on {} unstructured elements a uniform field drifted by {error}",
        mesh.n_elements()
    );
}

/// The report has to distinguish "reached the end time" from "stopped early",
/// because the returned state looks the same either way.
#[test]
fn a_run_that_hits_its_step_cap_says_so_rather_than_reporting_the_end_time() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
    let reference = ReferenceElement::new(1);
    let equation = Transport::new([1.0, 0.0]);

    let condition = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&condition];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let initial = Solution::<1>::project(&mesh, &reference, bump([0.5, 0.5], 0.1));
    let options = TransientOptions {
        end_time: 10.0,
        max_steps: 5,
        ..TransientOptions::default()
    };

    let (_, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

    assert!(report.hit_step_cap, "{report:?}");
    assert!(!report.completed());
    assert_eq!(report.steps, 5);
    assert!(report.time < options.end_time);
}

/// `DgMesh` is re-exported through the test's own imports only to keep the
/// unstructured case honest about what it is meshing; this asserts the mesher
/// produced something worth testing on.
#[test]
fn the_unstructured_test_mesh_is_not_degenerate() {
    let mesh: DgMesh = benchmarks::mesh_polygon(&benchmarks::unit_square(), 0.01);
    assert!(mesh.n_elements() > 100, "only {} elements", mesh.n_elements());
    assert!((mesh.area() - 1.0).abs() < 1e-9);
}
