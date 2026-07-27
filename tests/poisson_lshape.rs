//! The L-shaped domain: convergence limited by a corner, not by the scheme.
//!
//! On the L-shaped domain the harmonic function
//!
//! ```text
//! u = r^(2/3) sin(2 theta / 3)
//! ```
//!
//! satisfies `laplacian u = 0` and vanishes on both edges meeting at the
//! re-entrant corner, where the interior angle is `3 pi / 2`. Its gradient
//! behaves like `r^(-1/3)`, so `u` lies in `H^(1 + 2/3 - eps)` and no more. On a
//! quasi-uniform mesh the theory then caps convergence at `O(h^(2/3))` in the H1
//! seminorm and `O(h^(4/3))` in L2 -- **regardless of polynomial degree**.
//!
//! That cap is the point of the test. A solver that kept showing `O(h^p)` here
//! would be reporting accuracy it does not have, and one that collapsed to a
//! much worse rate would be failing for a reason unrelated to the corner. Both
//! are caught by asserting a band rather than a lower bound, and by checking that
//! raising `p` does *not* raise the rate.
//!
//! This is also the geometry the root README once warned about: reflex corners
//! used to trigger an unbounded allocation in the mesher's segment recovery. That
//! defect is fixed -- `known_issues::repeated_identical_requests_are_stable` in
//! `fea-wasm` covers exactly this shape and passes -- so the domain is meshed
//! directly here with no special handling.

mod benchmarks;

use benchmarks::{l_shape, refinement_sequence, table, trailing_rate, Level};

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::{solve_steady, Laplace, SteadyOptions};

use std::f64::consts::PI;

/// Polar angle measured counter-clockwise from the `+x` axis, in
/// `(-pi/4, 7 pi / 4]`.
///
/// The L-shaped domain spans `[0, 3 pi / 2]` in this convention, which is what
/// makes `sin(2 theta / 3)` vanish on both edges meeting at the corner.
///
/// **The branch cut placement is not cosmetic.** The obvious choice -- shifting
/// `atan2` to `[0, 2 pi)` by adding `2 pi` to anything negative -- puts the cut
/// on the `+x` axis, which is a boundary *edge* of this domain. A quadrature
/// point on that edge landing at `y = -1e-17` then reports `theta ~ 2 pi`
/// instead of `0`, and `sin(2 theta / 3)` jumps from `0` to `-0.866`: the
/// Dirichlet data is wrong by order one along part of the boundary. That is not
/// a rounding error, it is a different problem being solved, and it showed up as
/// the error *growing* under refinement.
///
/// Cutting at `-pi/4` instead puts the discontinuity in the middle of the
/// removed quadrant, where the domain has no points at all.
fn angle([x, y]: [f64; 2]) -> f64 {
    let theta = y.atan2(x);
    if theta < -PI / 4.0 {
        theta + 2.0 * PI
    } else {
        theta
    }
}

fn exact(position: [f64; 2]) -> f64 {
    let [x, y] = position;
    let radius = (x * x + y * y).sqrt();
    radius.powf(2.0 / 3.0) * (2.0 * angle(position) / 3.0).sin()
}

fn exact_gradient(position: [f64; 2]) -> [f64; 2] {
    let [x, y] = position;
    let radius = (x * x + y * y).sqrt();
    // Singular at the corner itself. No quadrature point lands there -- the
    // volume rule is strictly interior to every element -- but the guard keeps a
    // stray evaluation from producing an infinity that would poison a norm.
    if radius == 0.0 {
        return [0.0, 0.0];
    }

    let theta = angle(position);
    let scale = (2.0 / 3.0) * radius.powf(-1.0 / 3.0);
    let (radial, angular) = ((2.0 * theta / 3.0).sin(), (2.0 * theta / 3.0).cos());
    let (cosine, sine) = (theta.cos(), theta.sin());

    // grad u = du/dr * rhat + (1/r) du/dtheta * thetahat, written in Cartesian
    // components.
    [
        scale * (radial * cosine - angular * sine),
        scale * (radial * sine + angular * cosine),
    ]
}

/// The domain has area 3, so this is a comparable element count to the unit
/// square benchmark at the same target.
const COARSEST_AREA: f64 = 0.06;
const LEVELS: usize = 3;

/// The rate the corner imposes on the H1 seminorm.
const CORNER_H1_RATE: f64 = 2.0 / 3.0;

#[test]
fn the_reentrant_corner_caps_convergence_at_two_thirds_whatever_the_degree() {
    let meshes = refinement_sequence(&l_shape(), COARSEST_AREA, LEVELS);
    let mut observed = Vec::new();

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

        let mut levels = Vec::new();
        for mesh in &meshes {
            let equation = Laplace::new();
            let boundary = Dirichlet(|x: [f64; 2], _: [f64; 2], _: f64| [exact(x)]);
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

        // The trailing pair, not a fit over all levels: see `trailing_rate`.
        // On the coarse meshes the smooth part of this solution still converges
        // at the full order, so a global fit would average the pre-asymptotic
        // and asymptotic regimes and report a rate belonging to neither.
        let l2_rate = trailing_rate(&levels, |level| level.l2);
        let h1_rate = trailing_rate(&levels, |level| level.h1);
        println!(
            "p = {degree}   asymptotic L2 rate {l2_rate:.2}, H1 rate {h1_rate:.2}{}",
            table(&levels)
        );

        // A band, not a bound. Falling well short means something other than the
        // corner is limiting the solver; exceeding it means the error is not
        // being measured where the singularity lives.
        assert!(
            (h1_rate - CORNER_H1_RATE).abs() < 0.2,
            "p = {degree}: H1 converged at {h1_rate:.3}, expected about {CORNER_H1_RATE:.3}{}",
            table(&levels)
        );
        assert!(
            (l2_rate - 2.0 * CORNER_H1_RATE).abs() < 0.35,
            "p = {degree}: L2 converged at {l2_rate:.3}, expected about {:.3}{}",
            2.0 * CORNER_H1_RATE,
            table(&levels)
        );

        observed.push(h1_rate);
    }

    // The cap is a property of the solution's regularity, so a higher-order
    // basis must not lift it. Asserted directly: this is the statement that
    // distinguishes "correctly limited" from "accidentally limited".
    for (index, &rate) in observed.iter().enumerate().skip(1) {
        assert!(
            rate < observed[0] + 0.2,
            "p = {} reached H1 rate {rate:.3}, above the {:.3} at p = 1; \
             the corner should cap every degree alike",
            index + 1,
            observed[0]
        );
    }
}

/// Even though the *rate* is capped, a higher-order basis must still reduce the
/// error on a fixed mesh -- the extra degrees of freedom resolve the smooth part
/// of the solution away from the corner. A scheme that gained nothing at all from
/// raising `p` here would be broken in a way the rate cap would disguise.
#[test]
fn a_higher_degree_still_lowers_the_error_despite_the_capped_rate() {
    let meshes = refinement_sequence(&l_shape(), COARSEST_AREA, 1);
    let mesh = &meshes[0];

    let mut previous: Option<f64> = None;
    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let fine = ReferenceElement::with_quadrature_degree(degree, 2 * degree + 8);

        let equation = Laplace::new();
        let boundary = Dirichlet(|x: [f64; 2], _: [f64; 2], _: f64| [exact(x)]);
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
        let map = BoundaryMap::uniform(mesh, 0);

        let mut operator = LdgOperator::new(mesh, &reference, &equation, &map, conditions);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "p = {degree}: {report:?}");

        let error = solution.l2_error(mesh, &fine, |x| [exact(x)]);
        if let Some(previous) = previous {
            assert!(
                error < previous,
                "p = {degree} gave L2 error {error:.3e}, no better than {previous:.3e}"
            );
        }
        previous = Some(error);
    }
}
