//! What an opening in the domain must do.
//!
//! A wall is easy to check: nothing crosses it. An *opening* is not, because the
//! failure it has is silent. A boundary that under-specifies a subsonic outflow
//! still runs, still conserves, still looks plausible — it simply sends a little
//! of every wave back into the domain, and after a while the answer is the
//! superposition of the problem and its own echoes.
//!
//! So the tests here are of two kinds. The free-stream ones are exact and catch
//! a wrong ghost immediately. The reflection one is a *comparison*: it measures
//! what is left behind after a pulse should have gone, for the characteristic
//! condition and for plain extrapolation, and asserts the gap between them.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Transmissive};
use fea_dg::mesh::dg_mesh::DgMesh;
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::limiter::{PositivityLimiter, SlopeLimiter};
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::solver::transient::{solve_transient, TransientOptions};
use fea_dg::{Euler, Inflow, Outflow, Primitive, Regime, SlipWall};

/// A channel two elements deep, long enough that a pulse launched in the middle
/// reaches one end well before the other.
fn channel(cells: usize) -> DgMesh {
    structured_rectangle([0.0, 0.0], [1.0, 4.0 / cells as f64], cells, 2)
}

/// Tags a channel: 0 upstream, 1 downstream, 2 the walls along it.
fn tag_channel(mesh: &DgMesh) -> BoundaryMap {
    BoundaryMap::classify(mesh, |_, normal| {
        if normal[0] < -0.5 {
            0
        } else if normal[0] > 0.5 {
            1
        } else {
            2
        }
    })
}

/// A stream along `+x` at the given Mach number, at unit density and pressure.
fn stream(gas: &Euler, mach: f64) -> Primitive {
    let ambient = Primitive::at_rest(1.0, 1.0);
    let sound = gas.sound_speed(&gas.conserved(&ambient));
    Primitive {
        velocity: [mach * sound, 0.0],
        ..ambient
    }
}

/// A free stream must pass through an inflow and an outflow untouched.
///
/// The sharpest test available for the pair, and it exercises both at once: the
/// inflow takes density and velocity from its target and pressure from inside,
/// the outflow rebuilds its ghost from entropy, the outgoing invariant and the
/// back pressure — and when the target and the back pressure agree with the
/// stream, both reconstructions have to return exactly the stream. Any error in
/// either shows up here at the first step.
#[test]
fn a_uniform_flow_passes_through_an_inflow_and_an_outflow_unchanged() {
    for mach in [0.3, 0.7, 1.6] {
        for degree in 1..=2 {
            let mesh = channel(20);
            let reference = ReferenceElement::new(degree);
            let gas = Euler::air();
            let free = stream(&gas, mach);
            let state = gas.conserved(&free);

            let inflow = Inflow::new(gas, move |_, _, _| free);
            let outflow = Outflow::new(gas, free.pressure);
            let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&inflow, &outflow, &SlipWall];
            let map = tag_channel(&mesh);
            let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

            let initial = Solution::<4>::project(&mesh, &reference, |_| state);
            let options = TransientOptions {
                end_time: 0.4,
                cfl: 0.3,
                ..TransientOptions::default()
            };
            let (final_state, report) = solve_transient(
                &mut operator,
                initial,
                &options,
                &mut fea_dg::no_limiting(),
                |_, _, _| {},
            );

            assert!(report.completed(), "M = {mach}, p = {degree}: {report:?}");
            let error = final_state.l2_error(&mesh, &reference, |_| state);
            let scale = state.iter().fold(0.0f64, |worst, value| worst.max(value.abs()));
            assert!(
                error < 1e-11 * scale,
                "M = {mach}, p = {degree}: the free stream drifted by {error} over {} steps",
                report.steps
            );
        }
    }
}

/// The disturbance left in the domain, as the `L2` distance of the pressure from
/// the free stream's.
fn residual_disturbance(
    mesh: &DgMesh,
    reference: &ReferenceElement,
    gas: &Euler,
    state: &Solution<4>,
    ambient: f64,
) -> f64 {
    let mut total = 0.0;
    for element in 0..mesh.n_elements() {
        let determinant = mesh.geometry(element).det_jacobian;
        for point in 0..reference.n_volume_points() {
            let weight = determinant * reference.volume_weights()[point];
            let here = gas.pressure(&state.evaluate_at_volume_point(element, reference, point));
            total += weight * (here - ambient).powi(2);
        }
    }
    total.sqrt()
}

/// Runs a pressure pulse down the channel and reports what is left once it
/// should have gone, for whichever downstream condition is supplied.
fn pulse_residual(downstream: &dyn BoundaryCondition<4>, mach: f64) -> f64 {
    let mesh = channel(60);
    let reference = ReferenceElement::new(2);
    let gas = Euler::air();
    let free = stream(&gas, mach);

    let inflow = Inflow::new(gas, move |_, _, _| free);
    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&inflow, downstream, &SlipWall];
    let map = tag_channel(&mesh);
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

    // A smooth, compact pressure bump on the stream, well inside the channel.
    let initial = Solution::<4>::project(&mesh, &reference, |[x, _]| {
        let scaled = (x - 0.35) / 0.08;
        let bump = if scaled.abs() < 1.0 {
            0.2 * (-1.0 / (1.0 - scaled * scaled)).exp()
        } else {
            0.0
        };
        gas.conserved(&Primitive {
            pressure: free.pressure * (1.0 + bump),
            ..free
        })
    });

    // The pulse splits into an acoustic wave running each way. At M = 0.3 the
    // downstream one travels at u + c and the upstream one at u - c, so both
    // have left by the time the slower has crossed the channel twice over.
    let sound = gas.sound_speed(&gas.conserved(&free));
    let options = TransientOptions {
        end_time: 3.0 / (sound - free.velocity[0]).abs(),
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let mut slope = SlopeLimiter::<4>::new(&mesh, &reference, 0.0);
    let mut positivity = PositivityLimiter::<4>::new(&reference);
    let mut limit = |coefficients: &mut [f64]| {
        slope.apply(coefficients);
        positivity.apply(coefficients, &gas);
    };

    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut limit, |_, _, _| {});
    assert!(report.completed(), "{report:?}");

    residual_disturbance(&mesh, &reference, &gas, &final_state, free.pressure)
}

/// The reason the characteristic outflow exists.
///
/// Both conditions let the pulse out. The difference is what stays behind:
/// extrapolating every component leaves the incoming acoustic characteristic
/// with no condition at all, so part of the wave turns around at the boundary
/// and the domain never settles. Prescribing the back pressure and carrying the
/// outgoing invariant gives that characteristic the one thing it needs.
///
/// The threshold is deliberately loose. What matters is that the gap is large
/// and in the right direction, not its exact size, which depends on the mesh and
/// on how long the run is given to settle.
#[test]
fn a_subsonic_outflow_reflects_less_than_a_transmissive_one() {
    let gas = Euler::air();
    let mach = 0.3;
    let free = stream(&gas, mach);

    let characteristic = pulse_residual(&Outflow::new(gas, free.pressure), mach);
    let extrapolated = pulse_residual(&Transmissive, mach);

    println!(
        "residual disturbance after the pulse has left:\n  \
         characteristic outflow {characteristic:.4e}\n  \
         plain extrapolation    {extrapolated:.4e}\n  \
         ratio                  {:.1}x",
        extrapolated / characteristic
    );

    assert!(
        characteristic < extrapolated / 2.0,
        "the characteristic outflow left {characteristic} against extrapolation's \
         {extrapolated}; it is supposed to reflect substantially less"
    );
}

/// An outflow holds the domain at the pressure it was given. Extrapolation
/// cannot: with nothing prescribed there is no anchor, and the level is free to
/// drift wherever the initial transient leaves it.
#[test]
fn an_outflow_holds_the_domain_at_its_back_pressure() {
    let mesh = channel(40);
    let reference = ReferenceElement::new(1);
    let gas = Euler::air();
    let free = stream(&gas, 0.3);
    let back = free.pressure * 0.9;

    let inflow = Inflow::new(gas, move |_, _, _| free);
    let outflow = Outflow::new(gas, back);
    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&inflow, &outflow, &SlipWall];
    let map = tag_channel(&mesh);
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

    let initial = Solution::<4>::project(&mesh, &reference, |_| gas.conserved(&free));
    let options = TransientOptions {
        end_time: 6.0,
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let mut slope = SlopeLimiter::<4>::new(&mesh, &reference, 0.0);
    let mut positivity = PositivityLimiter::<4>::new(&reference);
    let mut limit = |coefficients: &mut [f64]| {
        slope.apply(coefficients);
        positivity.apply(coefficients, &gas);
    };
    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut limit, |_, _, _| {});
    assert!(report.completed(), "{report:?}");

    // Read the pressure in the last column of elements, nearest the outflow.
    let mut nearest = (0.0, 0.0);
    for element in 0..mesh.n_elements() {
        let centroid = mesh.geometry(element).centroid;
        if centroid[0] > nearest.0 {
            let value = final_state.evaluate_at_volume_point(element, &reference, 0);
            nearest = (centroid[0], gas.pressure(&value));
        }
    }

    println!("pressure at the outflow: {:.5} against a back pressure of {back:.5}", nearest.1);
    assert!(
        (nearest.1 - back).abs() < 0.05 * back,
        "the outflow settled at {} rather than near its back pressure {back}",
        nearest.1
    );
}

/// An inflow whose state varies with time drives the domain, which is what makes
/// it worth having: the gas can be pushed rather than only released.
///
/// It also exercises the per-stage clock. Sampling the target once per step
/// rather than once per stage is a first-order error in time, invisible to every
/// test that uses constant data.
///
/// **The ramp is on velocity, and it has to be.** A subsonic inflow may impose
/// only three of the four components, and the one it gives up is the pressure --
/// which comes out along the characteristic leaving through the boundary. A
/// pressure ramp is therefore discarded in full, and a version of this test that
/// ramped pressure measured a disturbance of `7e-17` at every frame: the
/// condition working exactly as specified, and the test asking the wrong thing.
#[test]
fn a_time_varying_inflow_drives_the_domain() {
    let mesh = channel(40);
    let reference = ReferenceElement::new(1);
    let gas = Euler::air();
    let free = stream(&gas, 0.3);

    // A velocity ramp on the incoming gas, over the first half of the run.
    let inflow = Inflow::new(gas, move |_, _, t: f64| Primitive {
        velocity: [free.velocity[0] * (1.0 + 0.5 * (t / 1.0).min(1.0)), 0.0],
        ..free
    });
    let outflow = Outflow::new(gas, free.pressure);
    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&inflow, &outflow, &SlipWall];
    let map = tag_channel(&mesh);
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

    let initial = Solution::<4>::project(&mesh, &reference, |_| gas.conserved(&free));
    let options = TransientOptions {
        end_time: 2.0,
        frames: 5,
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let mut slope = SlopeLimiter::<4>::new(&mesh, &reference, 0.0);
    let mut positivity = PositivityLimiter::<4>::new(&reference);
    let mut limit = |coefficients: &mut [f64]| {
        slope.apply(coefficients);
        positivity.apply(coefficients, &gas);
    };

    let mut disturbance = Vec::new();
    let (_, report) = solve_transient(&mut operator, initial, &options, &mut limit, |_, _, state| {
        disturbance.push(residual_disturbance(&mesh, &reference, &gas, state, free.pressure));
    });

    assert!(report.completed(), "{report:?}");
    println!("disturbance by frame: {disturbance:?}");

    assert!(
        disturbance[0] < 1e-10,
        "the run did not start from the undisturbed stream: {}",
        disturbance[0]
    );

    let peak = disturbance.iter().fold(0.0f64, |worst, &value| worst.max(value));
    assert!(peak > 0.03, "the ramp did not disturb the domain: {disturbance:?}");

    // It grows while the ramp is still rising ...
    assert!(
        disturbance[2] > disturbance[1],
        "the disturbance did not grow with the ramp: {disturbance:?}"
    );
    // ... and falls back once the ramp levels off, because the outflow lets what
    // it made leave. A boundary that reflected would hold it up instead, so this
    // is a second, independent statement about the outflow.
    assert!(
        *disturbance.last().expect("frames were collected") < peak,
        "nothing left through the outflow after the ramp levelled off: {disturbance:?}"
    );
}

/// The regime is read per face at every evaluation, so a boundary that starts
/// supersonic and slows down changes treatment with it. Asserted on the
/// classification directly, since the alternative — a run that crosses Mach 1 at
/// a boundary — would take a long time to say the same thing less clearly.
#[test]
fn a_boundary_changes_treatment_when_the_flow_crosses_the_speed_of_sound() {
    let gas = Euler::air();
    let outward = [1.0, 0.0];

    let fast = gas.conserved(&stream(&gas, 1.4));
    let slow = gas.conserved(&stream(&gas, 0.6));
    assert_eq!(gas.regime(&fast, outward), Regime::SupersonicOutflow);
    assert_eq!(gas.regime(&slow, outward), Regime::SubsonicOutflow);

    let outflow = Outflow::new(gas, 0.5);
    // Supersonic: nothing imposed, so the ghost is the interior.
    assert_eq!(outflow.exterior(&fast, &[0.0; 4], outward), fast);
    // Subsonic: the back pressure is imposed, so it is not.
    assert!(outflow.exterior(&slow, &[0.0; 4], outward) != slow);
}
