//! Structural properties of the Euler solver: free stream, walls, symmetry and
//! conservation.
//!
//! These are the statements that hold exactly, at any mesh size, and each of
//! them fails loudly for a different bug. A shock tube compared against an exact
//! solution says the scheme is roughly right; these say *which* part is wrong
//! when it is not.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, SupersonicInflow, Transmissive};
use fea_dg::mesh::dg_mesh::DgMesh;
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::limiter::{PositivityLimiter, SlopeLimiter};
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::solver::transient::{no_limiting, solve_transient, TransientOptions, TransientReport};
use fea_dg::{Euler, Primitive, SlipWall};

/// Gas at rest inside a disc, at a much higher density and pressure than
/// outside: a blast, the scenario the whole solver is for.
fn blast(gas: &Euler, centre: [f64; 2], radius: f64, ratio: f64) -> impl Fn([f64; 2]) -> [f64; 4] {
    let inside = gas.conserved(&Primitive::at_rest(ratio, ratio));
    let outside = gas.conserved(&Primitive::at_rest(1.0, 1.0));
    move |[x, y]| {
        if (x - centre[0]).hypot(y - centre[1]) < radius {
            inside
        } else {
            outside
        }
    }
}

/// Integrates `weight(position) * u(position)` over the mesh, per variable.
fn weighted_integral(
    mesh: &DgMesh,
    reference: &ReferenceElement,
    solution: &Solution<4>,
    weight: impl Fn([f64; 2]) -> f64,
) -> [f64; 4] {
    let mut total = [0.0; 4];
    for element in 0..mesh.n_elements() {
        let determinant = mesh.geometry(element).det_jacobian;
        for point in 0..reference.n_volume_points() {
            let scale = determinant * reference.volume_weights()[point];
            let position = mesh.map_to_physical(element, reference.volume_points()[point]);
            let state = solution.evaluate_at_volume_point(element, reference, point);
            let factor = scale * weight(position);
            for variable in 0..4 {
                total[variable] += factor * state[variable];
            }
        }
    }
    total
}

/// A blast with a smooth profile rather than a sharp edge.
///
/// Needed wherever a *symmetry* is being tested, and the reason is the initial
/// condition rather than the scheme. Projecting a sharp disc means integrating a
/// step function over elements the disc's edge cuts in arbitrary places, and the
/// quadrature cannot be accurate there -- so the projected field is already
/// asymmetric before a single step is taken. Measured on a 16-by-16 tiling at
/// `p = 2`, a sharp disc's first moments differ by `6e-4` at `t = 0` while this
/// profile's differ by `2e-15`.
///
/// So a symmetry test built on a sharp disc measures the quadrature error of its
/// own initial condition, and would keep passing with the flux thoroughly
/// broken.
fn smooth_blast(gas: &Euler, centre: [f64; 2], radius: f64, ratio: f64) -> impl Fn([f64; 2]) -> [f64; 4] {
    let gas = *gas;
    move |[x, y]| {
        let scaled = (x - centre[0]).hypot(y - centre[1]) / radius;
        let amplitude = 1.0 + (ratio - 1.0) * (-3.0 * scaled * scaled).exp();
        gas.conserved(&Primitive::at_rest(amplitude, amplitude))
    }
}

/// Runs an initial state inside a box whose every wall reflects, limiting on
/// every stage.
fn run_in_a_box(
    mesh: &DgMesh,
    reference: &ReferenceElement,
    gas: &Euler,
    initial: Solution<4>,
    options: &TransientOptions,
    observe: impl FnMut(usize, f64, &Solution<4>),
) -> TransientReport {
    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&SlipWall];
    let map = BoundaryMap::uniform(mesh, 0);
    let mut operator = LdgOperator::new(mesh, reference, gas, &map, conditions);

    let mut slope = SlopeLimiter::<4>::new(mesh, reference, 0.0);
    let mut positivity = PositivityLimiter::<4>::new(reference);
    let mut limit = |coefficients: &mut [f64]| {
        slope.apply(coefficients);
        positivity.apply(coefficients, gas);
    };

    let (_, report) = solve_transient(&mut operator, initial, options, &mut limit, observe);
    report
}

/// A uniform flow is an exact solution of the Euler equations, and the scheme
/// must reproduce it to machine precision.
///
/// The sharpest test available for a nonlinear flux, and the one that catches
/// the most: a wrongly oriented normal, a mismatched quadrature pairing between
/// the two sides of a face, a transposed momentum row in the flux, or a volume
/// term that does not cancel its face terms. None of those need be large to
/// destroy a real solution, and all of them show up here at the first step.
#[test]
fn a_uniform_flow_is_preserved_exactly() {
    for degree in 1..=3 {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let reference = ReferenceElement::new(degree);
        let gas = Euler::air();

        let stream = Primitive {
            density: 1.225,
            velocity: [2.0, 0.7],
            pressure: 1.5,
        };
        let state = gas.conserved(&stream);

        // Supersonic in x, so an inflow condition stating the whole state is
        // legitimate on every side.
        let inflow = SupersonicInflow::new(state);
        let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&inflow];
        let map = BoundaryMap::uniform(&mesh, 0);
        let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

        let initial = Solution::<4>::project(&mesh, &reference, |_| state);
        let options = TransientOptions {
            end_time: 0.2,
            ..TransientOptions::default()
        };

        let (final_state, report) =
            solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});
        assert!(report.completed(), "p = {degree}: {report:?}");

        let error = final_state.l2_error(&mesh, &reference, |_| state);
        let scale = state.iter().fold(0.0f64, |worst, value| worst.max(value.abs()));
        assert!(
            error < 1e-12 * scale,
            "p = {degree}: a uniform flow drifted by {error} over {} steps",
            report.steps
        );
    }
}

/// A transmissive boundary is also transparent to a uniform flow: its ghost is
/// the interior trace, so nothing about the free stream can be disturbed by it.
#[test]
fn a_uniform_flow_survives_a_transmissive_boundary() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 5, 5);
    let reference = ReferenceElement::new(2);
    let gas = Euler::air();

    let state = gas.conserved(&Primitive {
        density: 0.8,
        velocity: [-1.0, 2.5],
        pressure: 3.0,
    });

    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&Transmissive];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

    let initial = Solution::<4>::project(&mesh, &reference, |_| state);
    let options = TransientOptions {
        end_time: 0.2,
        ..TransientOptions::default()
    };
    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

    assert!(report.completed(), "{report:?}");
    let error = final_state.l2_error(&mesh, &reference, |_| state);
    assert!(error < 1e-12, "the free stream drifted by {error}");
}

/// A slip wall carries no mass and no energy across itself, exactly.
///
/// The ghost has the same density, the same total energy and the reversed
/// normal momentum, so in the numerical flux the mass and energy averages
/// cancel term for term and their jump contributions are identically zero. With
/// walls all round, the totals are therefore constant to machine precision for
/// as long as the run lasts -- through the whole blast, its reflection off every
/// wall, and everything the limiter does in between.
///
/// This is also a test of the limiter, which runs on every stage of every step
/// and touches only modes that integrate to zero.
#[test]
fn slip_walls_conserve_mass_and_energy_exactly() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 16, 16);
    let reference = ReferenceElement::new(2);
    let gas = Euler::air();
    let initial = Solution::<4>::project(&mesh, &reference, blast(&gas, [0.5, 0.5], 0.2, 10.0));

    let options = TransientOptions {
        end_time: 0.15,
        frames: 24,
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let mut start = None;
    let mut worst_mass = 0.0f64;
    let mut worst_energy = 0.0f64;

    let report = run_in_a_box(&mesh, &reference, &gas, initial, &options, |_, _, state| {
        let totals = state.integral(&mesh, &reference);
        let start = *start.get_or_insert(totals);
        worst_mass = worst_mass.max((totals[0] - start[0]).abs() / start[0].abs());
        worst_energy = worst_energy.max((totals[3] - start[3]).abs() / start[3].abs());
    });

    assert!(report.completed(), "{report:?}");
    assert!(
        worst_mass < 1e-12,
        "mass drifted by {worst_mass} relative over {} steps",
        report.steps
    );
    assert!(
        worst_energy < 1e-12,
        "energy drifted by {worst_energy} relative over {} steps",
        report.steps
    );
}

/// The mesh is symmetric under a half turn about the centre of the square, and
/// so is a blast placed at that centre. The total momentum of such a
/// configuration is zero, and every wall force cancels against its opposite, so
/// it must stay zero.
///
/// Momentum is the one conserved quantity a wall *does* change -- it is how a
/// wall pushes back -- so this checks that those pushes are balanced rather than
/// absent, which conservation of mass and energy cannot.
///
/// A flux with any directional bias breaks it: an `x` used where a `y` was
/// meant, or a face-normal convention applied inconsistently to the two sides.
#[test]
fn a_centred_blast_in_a_symmetric_box_develops_no_net_momentum() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 16, 16);
    // Integrated far more finely than the scheme needs, for the reason spelled
    // out in `the_only_asymmetry_is_the_quadrature_rules_own`.
    let reference = ReferenceElement::with_quadrature_degree(2, 14);
    let gas = Euler::air();
    let initial =
        Solution::<4>::project(&mesh, &reference, smooth_blast(&gas, [0.5, 0.5], 0.2, 10.0));

    let options = TransientOptions {
        end_time: 0.15,
        frames: 12,
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let mut worst = 0.0f64;
    let mut scale = 0.0f64;

    let report = run_in_a_box(&mesh, &reference, &gas, initial, &options, |_, _, state| {
        let totals = state.integral(&mesh, &reference);
        // Momentum is measured against the mass, which sets the scale a momentum
        // would have if there were one.
        scale = scale.max(totals[0].abs());
        worst = worst.max(totals[1].abs()).max(totals[2].abs());
    });

    assert!(report.completed(), "{report:?}");
    assert!(
        worst < 1e-11 * scale,
        "net momentum reached {worst} against a mass of {scale}"
    );
}

/// The tiling is symmetric under reflection about the line `y = x` -- every cell
/// is split along that diagonal -- and so is a blast at the centre. So the
/// density's first moments about the two axes must agree, and the two momentum
/// components must be mirror images.
///
/// Where the momentum test above would pass a flux that is wrong in the same way
/// in both directions, this one would not.
/// Runs the smooth blast at a given quadrature exactness and reports how far the
/// result departs from mirror symmetry, relative to the total mass.
fn diagonal_asymmetry(quadrature_degree: usize) -> f64 {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 16, 16);
    let reference = ReferenceElement::with_quadrature_degree(2, quadrature_degree);
    let gas = Euler::air();
    let initial =
        Solution::<4>::project(&mesh, &reference, smooth_blast(&gas, [0.5, 0.5], 0.2, 10.0));

    // The initial condition's own symmetry is the floor on what a run can hold
    // to, so it is measured rather than assumed.
    let start_x = weighted_integral(&mesh, &reference, &initial, |[x, _]| x);
    let start_y = weighted_integral(&mesh, &reference, &initial, |[_, y]| y);
    assert!(
        (start_x[0] - start_y[0]).abs() < 1e-13,
        "the initial condition is already asymmetric by {}",
        (start_x[0] - start_y[0]).abs()
    );

    let options = TransientOptions {
        end_time: 0.15,
        frames: 2,
        cfl: 0.3,
        ..TransientOptions::default()
    };

    let mut worst = 0.0f64;
    let mut mass = 1.0f64;
    let report = run_in_a_box(&mesh, &reference, &gas, initial, &options, |_, _, state| {
        let about_x = weighted_integral(&mesh, &reference, state, |[x, _]| x);
        let about_y = weighted_integral(&mesh, &reference, state, |[_, y]| y);
        mass = state.integral(&mesh, &reference)[0];
        // The density's moment about each axis, and the momentum's -- under the
        // mirror, x-momentum weighted by x maps onto y-momentum weighted by y.
        worst = worst
            .max((about_x[0] - about_y[0]).abs())
            .max((about_x[1] - about_y[2]).abs());
    });

    assert!(report.completed(), "{report:?}");
    worst / mass.abs()
}

/// The tiling is symmetric under reflection about `y = x` -- every cell is split
/// along that diagonal -- and so is a smooth blast at the centre. So the
/// density's first moments about the two axes must agree, and the two momentum
/// components must be mirror images.
///
/// Where the momentum test above would pass a flux that is wrong in the same way
/// in both directions, this one would not.
#[test]
fn a_centred_blast_stays_symmetric_about_the_diagonal() {
    let asymmetry = diagonal_asymmetry(14);
    assert!(
        asymmetry < 1e-12,
        "the field lost its diagonal symmetry by {asymmetry} relative"
    );
}

/// The scheme is symmetric; the *quadrature rule* is not.
///
/// The triangle rule is a collapsed-coordinate tensor product, which is not
/// invariant under the reference triangle's own symmetries, so two mirror-image
/// elements sample the integrand at points that are not mirror images. For a
/// polynomial integrand that is harmless, because the rule is exact either way.
/// The Euler flux is *not* a polynomial -- it divides by density -- so the two
/// elements make slightly different errors, and the difference is a real,
/// systematic asymmetry that no amount of mesh refinement removes.
///
/// Refining the *quadrature* does remove it, and that is what this measures.
/// Without it, the previous test would look like a tolerance chosen to make a
/// failure pass; with it, the residual asymmetry is attributed rather than
/// merely tolerated.
///
/// Measured, at `p = 2` on a 16-by-16 tiling:
///
/// | quadrature degree | 6 (the default) | 10 | 14 |
/// |---|---|---|---|
/// | relative asymmetry | `3e-8` | `1e-10` | `3e-14` |
#[test]
fn the_only_asymmetry_is_the_quadrature_rules_own() {
    let default_rule = diagonal_asymmetry(2 * 2 + 2);
    let finer = diagonal_asymmetry(10);
    println!("default rule {default_rule:.3e}, refined {finer:.3e}");

    assert!(
        default_rule < 1e-4,
        "even the default rule should be nearly symmetric, got {default_rule}"
    );
    assert!(
        finer < default_rule / 50.0,
        "refining the quadrature took the asymmetry from {default_rule} only to {finer}; \
         it is therefore not the quadrature's doing and the flux should be suspected"
    );
}

/// A blast is exactly what the positivity limiter exists for: at a pressure
/// ratio this high an unlimited high-order reconstruction reaches negative
/// pressure, the sound speed becomes the square root of a negative number, and
/// the field is `NaN` within a few steps.
#[test]
fn a_strong_blast_runs_to_completion_without_going_inadmissible() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 20, 20);
    let reference = ReferenceElement::new(2);
    let gas = Euler::air();

    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&SlipWall];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);

    // A thousand to one, which is a genuinely strong blast.
    let initial = Solution::<4>::project(&mesh, &reference, blast(&gas, [0.5, 0.5], 0.15, 1000.0));

    let mut slope = SlopeLimiter::<4>::new(&mesh, &reference, 0.0);
    let mut positivity = PositivityLimiter::<4>::new(&reference);
    let mut lost = 0usize;
    let mut limit = |coefficients: &mut [f64]| {
        slope.apply(coefficients);
        positivity.apply(coefficients, &gas);
        lost += positivity.unrecoverable();
    };

    let options = TransientOptions {
        end_time: 0.05,
        cfl: 0.25,
        ..TransientOptions::default()
    };

    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut limit, |_, _, _| {});

    assert!(report.completed(), "the blast did not survive: {report:?}");
    assert_eq!(lost, 0, "{lost} element-stages had an inadmissible average");

    // And the field that came out is a gas everywhere it is evaluated.
    for element in 0..mesh.n_elements() {
        for point in 0..reference.n_volume_points() {
            let state = final_state.evaluate_at_volume_point(element, &reference, point);
            assert!(
                gas.is_admissible(&state),
                "element {element} is not a gas: density {}, pressure {}",
                state[0],
                gas.pressure(&state)
            );
        }
    }
}

/// Without the positivity limiter the same blast is expected to fail. Asserting
/// it makes the limiter's necessity a measured fact rather than a claim in a
/// comment -- and turns "the limiter is redundant, let us drop it" into a
/// failing test.
#[test]
fn the_same_blast_without_positivity_limiting_does_not_survive() {
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 20, 20);
    let reference = ReferenceElement::new(2);
    let gas = Euler::air();

    let conditions: Vec<&dyn BoundaryCondition<4>> = vec![&SlipWall];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &gas, &map, conditions);
    let initial = Solution::<4>::project(&mesh, &reference, blast(&gas, [0.5, 0.5], 0.15, 1000.0));

    let options = TransientOptions {
        end_time: 0.05,
        cfl: 0.25,
        ..TransientOptions::default()
    };
    let (final_state, report) =
        solve_transient(&mut operator, initial, &options, &mut no_limiting(), |_, _, _| {});

    let survived = report.completed()
        && (0..mesh.n_elements()).all(|element| {
            (0..reference.n_volume_points()).all(|point| {
                gas.is_admissible(&final_state.evaluate_at_volume_point(element, &reference, point))
            })
        });

    assert!(
        !survived,
        "the unlimited run survived a 1000:1 blast, so this test no longer demonstrates \
         what the positivity limiter is for"
    );
}
