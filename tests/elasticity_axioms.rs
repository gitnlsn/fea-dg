//! Laws the elastic operator must obey, independent of any particular problem.
//!
//! `tests/operator_axioms.rs` asserts the same laws for the scalar diffusion
//! operator. This file exists separately because elasticity is the first
//! equation whose flux *couples* its variables -- `sigma_xx` reads `du_y/dy`,
//! `sigma_xy` reads both -- and the argument that the assembled operator stays
//! symmetric under that coupling is exactly the kind of argument that is
//! convincing on paper and wrong in code.
//!
//! Two things are checked here that the scalar file has no analogue for.
//!
//! The **per-variable mixed condition** -- a roller, Dirichlet in one component
//! and Neumann in the other on the same face -- exercises a branch that no
//! scalar problem can reach, because with one variable there is nothing to be
//! mixed with. On such a face the Dirichlet row legitimately reads `sigma_xy`
//! and so the *other* variable's gradient, and whether that is a symmetric
//! coupling or a leak is not obvious by inspection.
//!
//! The **rigid-body null space** is three-dimensional rather than one:
//! two translations and a rotation. A pure-traction elastic problem is singular
//! in all three directions, and a partially constrained one -- rollers holding
//! the same direction on opposite sides -- is singular in a direction no
//! inspection of the condition table reveals.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet, Neumann, Robin};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::{
    roller, solve_steady_with_null_space, LinearElasticity, PlaneState, SteadyOptions, Traction,
};

/// A deterministic vector filler, identical to the one in `operator_axioms.rs`.
/// Duplicated rather than shared because the test harness module is about
/// meshes and rates, and a random-number generator is neither.
fn pseudo_random(length: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..length)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn steel() -> LinearElasticity<fn([f64; 2]) -> [f64; 2]> {
    LinearElasticity::from_youngs(210.0, 0.3, PlaneState::Strain, (|_| [0.0, 0.0]) as fn(_) -> _)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The three rigid-body motions in modal coefficients, as the solver stores them.
///
/// Projected rather than written out by hand: both translations are constants
/// and the rotation is affine, so all three lie in the discrete space at every
/// degree the solver offers and the projection reproduces them exactly. Writing
/// the coefficients directly would have to know the value of the constant
/// Dubiner mode, which is a fact about the basis a test has no business
/// carrying.
fn rigid_body_modes(
    mesh: &fea_dg::mesh::dg_mesh::DgMesh,
    reference: &ReferenceElement,
) -> Vec<Vec<f64>> {
    vec![
        Solution::<2>::project(mesh, reference, |_| [1.0, 0.0]).into_coefficients(),
        Solution::<2>::project(mesh, reference, |_| [0.0, 1.0]).into_coefficients(),
        Solution::<2>::project(mesh, reference, |[x, y]| [-y, x]).into_coefficients(),
    ]
}

/// The unconstrained directions must be *found*, not read off the condition
/// table -- which is the whole reason `annihilates` exists. The two cases below
/// are the ones the table gets wrong in opposite directions.
#[test]
fn the_operator_reports_which_directions_it_annihilates() {
    let free = Traction(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);
    let clamped = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);
    let slide = roller(0);

    let reference = ReferenceElement::new(2);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
    let equation = steel();
    let modes = rigid_body_modes(&mesh, &reference);

    // Pure traction: all three rigid motions are free, and `is_singular` agrees
    // because every tag has a zero alpha.
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&free];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut loose = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
    assert!(loose.is_singular());
    for (name, mode) in ["x translation", "y translation", "rotation"]
        .into_iter()
        .zip(&modes)
    {
        assert!(loose.annihilates(mode), "{name} should be free");
    }

    // Rollers holding u_x on the vertical sides: `is_singular` says the problem
    // is well posed, and y translation is still free. This is the case a
    // condition-table test cannot see.
    let rollered: Vec<&dyn BoundaryCondition<2>> = vec![&slide, &free];
    let roller_map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0].abs() < 0.5));
    let mut partial = LdgOperator::new(&mesh, &reference, &equation, &roller_map, rollered);
    assert!(
        !partial.is_singular(),
        "the condition table cannot see the free direction, which is the point"
    );
    assert!(!partial.annihilates(&modes[0]), "x translation is held");
    assert!(partial.annihilates(&modes[1]), "y translation is free");

    // A clamped edge holds everything.
    let held: Vec<&dyn BoundaryCondition<2>> = vec![&clamped, &free];
    let held_map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > -0.5));
    let mut pinned = LdgOperator::new(&mesh, &reference, &equation, &held_map, held);
    for (name, mode) in ["x translation", "y translation", "rotation"]
        .into_iter()
        .zip(&modes)
    {
        assert!(!pinned.annihilates(mode), "{name} should be held");
    }
}

/// A plate pulled equally on both ends: pure traction data, no displacement
/// prescribed anywhere, and self-equilibrated, so it *has* a solution -- unique
/// only up to a rigid motion.
///
/// This is what the rigid-body null space buys, and the only way to check that
/// projecting three directions works rather than merely compiling. The answer is
/// compared modulo a rigid motion, because that is all it determines: the
/// **strain** is unique, and asserting on it rather than on the displacement is
/// the honest statement of what was solved.
#[test]
fn a_self_equilibrated_traction_problem_solves_modulo_a_rigid_motion() {
    let reference = ReferenceElement::new(2);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
    let equation = steel();
    let (lambda, mu) = (equation.lambda, equation.mu);

    // Uniaxial tension: sigma = (s, 0, 0) everywhere, which is in equilibrium
    // with no body force and self-equilibrated over a closed boundary.
    const PULL: f64 = 0.7;
    let load = Traction(move |_: [f64; 2], normal: [f64; 2], _: f64| [PULL * normal[0], 0.0]);
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&load];
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let null_space = fea_dg::rigid_body_modes(&mesh, &reference);
    assert_eq!(null_space.dimension(), 3);

    let (solution, report) = solve_steady_with_null_space(
        &mut operator,
        &SteadyOptions::default(),
        Some(&null_space),
    );
    assert!(report.converged, "{report:?}");

    // Invert the constitutive law for the uniform strain this stress implies:
    //   (lambda + 2 mu) exx +  lambda        eyy = PULL
    //    lambda         exx + (lambda + 2 mu) eyy = 0
    let a = lambda + 2.0 * mu;
    let determinant = a * a - lambda * lambda;
    let exact_xx = a * PULL / determinant;
    let exact_yy = -lambda * PULL / determinant;

    let error = solution.broken_h1_error(&mesh, &reference, |_| {
        [[exact_xx, 0.0], [0.0, exact_yy]]
    });
    assert!(
        error < 1e-9,
        "a uniform stretch came back with broken H1 error {error:.3e}"
    );
}

#[test]
fn the_elastic_operator_is_symmetric_under_every_boundary_condition() {
    let clamped = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);
    let load = Traction(|_: [f64; 2], _: [f64; 2], _: f64| [0.3, -0.2]);
    let raw_flux = Neumann(|_: [f64; 2], _: [f64; 2], _: f64| [0.1, 0.4]);
    let foundation = Robin::absorbing([2.0, 5.0], |_: [f64; 2], _: [f64; 2], _: f64| [0.5, 0.0]);
    let slide_x = roller(0);
    let slide_y = roller(1);

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.3, 0.9], 3, 3);
        let equation = steel();

        // Five arrangements. The last is the one this file exists for: a
        // different condition on each side, two of them per-variable mixed, so
        // a roller's Dirichlet row is assembled against a neighbour's Neumann
        // row across an interior face. A boundary term can be symmetric when it
        // is the only one present and still break symmetry against a different
        // neighbour.
        let arrangements: Vec<(&str, BoundaryMap, Vec<&dyn BoundaryCondition<2>>)> = vec![
            (
                "all clamped",
                BoundaryMap::uniform(&mesh, 0),
                vec![&clamped],
            ),
            ("all loaded", BoundaryMap::uniform(&mesh, 0), vec![&load]),
            (
                "all foundation",
                BoundaryMap::uniform(&mesh, 0),
                vec![&foundation],
            ),
            (
                "all rollers",
                BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0].abs() < 0.5)),
                vec![&slide_x, &slide_y],
            ),
            (
                "one condition per side",
                BoundaryMap::classify(&mesh, |_, normal| {
                    if normal[0] < -0.5 {
                        0
                    } else if normal[0] > 0.5 {
                        1
                    } else if normal[1] < -0.5 {
                        2
                    } else {
                        3
                    }
                }),
                vec![&clamped, &raw_flux, &slide_y, &foundation],
            ),
        ];

        for (name, map, conditions) in arrangements {
            let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
            let length = operator.len();

            for seed in 0..3 {
                let x = pseudo_random(length, seed * 2 + 1);
                let y = pseudo_random(length, seed * 2 + 2);

                let mut ax = vec![0.0; length];
                let mut ay = vec![0.0; length];
                operator.apply(&x, &mut ax);
                operator.apply(&y, &mut ay);

                let left = dot(&ax, &y);
                let right = dot(&x, &ay);
                let scale = left.abs().max(right.abs()).max(1.0);

                assert!(
                    (left - right).abs() < 1e-10 * scale,
                    "p = {degree}, {name}: <Ax, y> = {left} but <x, Ay> = {right}"
                );
            }
        }
    }
}

#[test]
fn the_operator_is_positive_definite_when_an_edge_is_clamped() {
    let clamped = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);
    let free = Traction(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let equation = steel();
        let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > -0.5));
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&clamped, &free];
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

        let length = operator.len();
        let mut applied = vec![0.0; length];

        for seed in 0..5 {
            let x = pseudo_random(length, seed + 17);
            operator.apply(&x, &mut applied);
            let energy = dot(&x, &applied);
            assert!(
                energy > 0.0,
                "p = {degree}, seed {seed}: energy is {energy}, not positive"
            );
        }

        // The rigid motions are the hard cases: the stiffness term annihilates
        // every one of them, so only the clamped edge's penalty makes them
        // positive. A scalar problem has one such vector; elasticity has three,
        // and the rotation is the one a constant-only check would miss.
        for (name, mode) in ["x translation", "y translation", "rotation"]
            .into_iter()
            .zip(rigid_body_modes(&mesh, &reference))
        {
            operator.apply(&mode, &mut applied);
            let energy = dot(&mode, &applied);
            assert!(
                energy > 0.0,
                "p = {degree}: the {name} mode has energy {energy} against a clamped edge"
            );
        }
    }
}

/// Under traction data everywhere the operator annihilates the rigid motions and
/// nothing else. Both halves matter: the first says the null space is at least
/// three-dimensional, and the second -- an affine field that is *not* rigid
/// having strictly positive energy -- is what says it is not four.
#[test]
fn the_rigid_body_modes_span_the_null_space_of_a_pure_traction_problem() {
    let free = Traction(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let equation = steel();
        let map = BoundaryMap::uniform(&mesh, 0);
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&free];
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

        let mut applied = vec![0.0; operator.len()];

        // A reference scale: what the operator does to a vector that is not in
        // the null space. Comparing against it rather than against an absolute
        // threshold keeps the test the same test at every stiffness, since the
        // operator norm scales with the material.
        let generic = pseudo_random(operator.len(), 5);
        operator.apply(&generic, &mut applied);
        let scale = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));

        for (name, mode) in ["x translation", "y translation", "rotation"]
            .into_iter()
            .zip(rigid_body_modes(&mesh, &reference))
        {
            operator.apply(&mode, &mut applied);
            let worst = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));
            assert!(
                worst < 1e-10 * scale,
                "p = {degree}: the {name} mode should be annihilated, \
                 but A(r) has magnitude {worst} against a scale of {scale}"
            );
        }

        // Simple shear is affine and not rigid, so it stores energy.
        let shear = Solution::<2>::project(&mesh, &reference, |[_, y]| [y, 0.0])
            .into_coefficients();
        operator.apply(&shear, &mut applied);
        let energy = dot(&shear, &applied);
        assert!(
            energy > 1e-6 * scale,
            "p = {degree}: a shear field has energy {energy}, so the null space is too large"
        );
    }
}

/// Rollers holding the same direction on opposite sides leave the *other*
/// direction free, and nothing in the condition table says so -- every tag has a
/// non-zero `alpha`, so the existing `is_singular` reports a well-posed problem.
/// This pins the failure mode rather than the fix, so that whatever detects it
/// later has a test to satisfy.
#[test]
fn rollers_alone_leave_a_translation_unconstrained() {
    let slide = roller(0);
    let free = Traction(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);

    let reference = ReferenceElement::new(2);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
    let equation = steel();
    // Tag 0 on the two vertical sides, which hold u_x; tag 1 elsewhere.
    let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0].abs() < 0.5));
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&slide, &free];
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    let mut applied = vec![0.0; operator.len()];
    let generic = pseudo_random(operator.len(), 9);
    operator.apply(&generic, &mut applied);
    let scale = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));

    let modes = rigid_body_modes(&mesh, &reference);
    operator.apply(&modes[1], &mut applied);
    let sliding = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));
    assert!(
        sliding < 1e-10 * scale,
        "y translation should be free, but A(r) has magnitude {sliding}"
    );

    operator.apply(&modes[0], &mut applied);
    let held = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));
    assert!(
        held > 1e-6 * scale,
        "x translation is held by the rollers, but A(r) has magnitude {held}"
    );
}

/// Conjugate gradient must reach the same answer a direct solve does. Small
/// enough to form the matrix densely by applying the operator to unit vectors,
/// which is also an independent check that the matrix-free application is the
/// matrix it claims to be -- and at `N = 2` that check catches an interleaving
/// error in the coefficient indexing, which symmetry alone cannot see.
#[test]
fn conjugate_gradient_agrees_with_a_dense_direct_solve() {
    let reference = ReferenceElement::new(1);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
    let equation =
        LinearElasticity::from_youngs(2.0, 0.25, PlaneState::Stress, |[x, y]: [f64; 2]| {
            [0.5 + x, -0.25 * y]
        });
    let boundary = Dirichlet(|[x, y]: [f64; 2], _: [f64; 2], _: f64| [0.1 * x, -0.05 * y]);
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
    let map = BoundaryMap::uniform(&mesh, 0);

    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
    let length = operator.len();

    let mut matrix = vec![0.0; length * length];
    let mut column = vec![0.0; length];
    for index in 0..length {
        let mut unit = vec![0.0; length];
        unit[index] = 1.0;
        operator.apply(&unit, &mut column);
        for row in 0..length {
            matrix[row * length + index] = column[row];
        }
    }

    let mut rhs = vec![0.0; length];
    operator.right_hand_side(&mut rhs);
    let direct = gaussian_solve(&mut matrix, &mut rhs.clone(), length);

    let (solution, report) = fea_dg::solve_steady(&mut operator, &Default::default());
    assert!(report.converged, "{report:?}");

    let worst = solution
        .coefficients()
        .iter()
        .zip(&direct)
        .fold(0.0f64, |worst, (a, b)| worst.max((a - b).abs()));
    assert!(
        worst < 1e-9,
        "conjugate gradient and the direct solve differ by {worst} after {} iterations",
        report.iterations
    );
}

/// Gaussian elimination with partial pivoting, for the direct comparison above.
fn gaussian_solve(matrix: &mut [f64], rhs: &mut [f64], n: usize) -> Vec<f64> {
    for pivot in 0..n {
        let best = (pivot..n)
            .max_by(|&a, &b| {
                matrix[a * n + pivot]
                    .abs()
                    .partial_cmp(&matrix[b * n + pivot].abs())
                    .unwrap()
            })
            .unwrap();
        if best != pivot {
            for column in 0..n {
                matrix.swap(pivot * n + column, best * n + column);
            }
            rhs.swap(pivot, best);
        }

        let diagonal = matrix[pivot * n + pivot];
        assert!(diagonal.abs() > 1e-14, "the assembled matrix is singular");

        for row in (pivot + 1)..n {
            let factor = matrix[row * n + pivot] / diagonal;
            if factor == 0.0 {
                continue;
            }
            for column in pivot..n {
                matrix[row * n + column] -= factor * matrix[pivot * n + column];
            }
            rhs[row] -= factor * rhs[pivot];
        }
    }

    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut sum = rhs[row];
        for column in (row + 1)..n {
            sum -= matrix[row * n + column] * solution[column];
        }
        solution[row] = sum / matrix[row * n + row];
    }
    solution
}
