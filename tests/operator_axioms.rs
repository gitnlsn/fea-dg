//! Laws the discrete operator must obey, independent of any particular problem.
//!
//! Symmetry is the one that matters most. Conjugate gradient assumes it silently
//! -- handed a non-symmetric operator, CG still converges, just not to the
//! solution of the system -- so a symmetry error produces a plausible answer that
//! is wrong everywhere, and no convergence test built on CG can detect it. It is
//! also exactly what a sign error in an interface or penalty term breaks.
//!
//! Positive definiteness is the other half of the same assumption, and it is what
//! the penalty is sized to protect.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet, Neumann, Robin};
use fea_dg::mesh::dg_mesh::DgMesh;
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::{Laplace, Poisson};

/// A deterministic vector filler. No `rand` dependency in the workspace, and a
/// fixed sequence is better here anyway: a failure reproduces exactly.
fn pseudo_random(length: usize, seed: u64) -> Vec<f64> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (0..length)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn dirichlet_operator<'a>(
    mesh: &'a DgMesh,
    reference: &'a ReferenceElement,
    equation: &'a Laplace,
    map: &'a BoundaryMap,
    conditions: &'a [&'a dyn BoundaryCondition<1>],
) -> LdgOperator<'a, 1, Laplace> {
    LdgOperator::new(mesh, reference, equation, map, conditions.to_vec())
}

#[test]
fn the_operator_is_symmetric_under_every_boundary_condition() {
    let zero = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let flux = Neumann(|_: [f64; 2], _: [f64; 2], _: f64| [0.3]);
    let mixed = Robin::absorbing([2.0], |_: [f64; 2], _: [f64; 2], _: f64| [0.5]);

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.3, 0.9], 3, 3);
        let equation = Laplace::new();

        // Three arrangements: all Dirichlet, all Robin, and a mix that puts a
        // different condition on each side of the rectangle. The mix matters --
        // a boundary term can be symmetric when it is the only one present and
        // still break symmetry against a different neighbour.
        let arrangements: Vec<(&str, BoundaryMap, Vec<&dyn BoundaryCondition<1>>)> = vec![
            (
                "all Dirichlet",
                BoundaryMap::uniform(&mesh, 0),
                vec![&zero],
            ),
            ("all Robin", BoundaryMap::uniform(&mesh, 0), vec![&mixed]),
            (
                "mixed sides",
                BoundaryMap::classify(&mesh, |_, normal| {
                    if normal[0] < -0.5 {
                        0
                    } else if normal[0] > 0.5 {
                        1
                    } else {
                        2
                    }
                }),
                vec![&zero, &flux, &mixed],
            ),
        ];

        for (name, map, conditions) in arrangements {
            let mut operator = dirichlet_operator(&mesh, &reference, &equation, &map, &conditions);
            let length = operator.len();

            for seed in 0..3 {
                let x = pseudo_random(length, seed * 2 + 1);
                let y = pseudo_random(length, seed * 2 + 2);

                let mut ax = vec![0.0; length];
                let mut ay = vec![0.0; length];
                operator.apply(&x, &mut ax);
                operator.apply(&y, &mut ay);

                let left: f64 = ax.iter().zip(&y).map(|(a, b)| a * b).sum();
                let right: f64 = x.iter().zip(&ay).map(|(a, b)| a * b).sum();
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
fn the_operator_is_positive_definite_when_the_boundary_pins_the_level() {
    let zero = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&zero];

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let equation = Laplace::new();
        let map = BoundaryMap::uniform(&mesh, 0);
        let mut operator = dirichlet_operator(&mesh, &reference, &equation, &map, &conditions);

        let length = operator.len();
        let mut applied = vec![0.0; length];

        for seed in 0..5 {
            let x = pseudo_random(length, seed + 17);
            operator.apply(&x, &mut applied);
            let energy: f64 = x.iter().zip(&applied).map(|(a, b)| a * b).sum();
            assert!(
                energy > 0.0,
                "p = {degree}, seed {seed}: energy is {energy}, not positive"
            );
        }

        // The constant is the hardest case: it is in the null space of the
        // stiffness term, so only the Dirichlet penalty makes it positive.
        let constant = vec![1.0; length];
        operator.apply(&constant, &mut applied);
        let energy: f64 = constant.iter().zip(&applied).map(|(a, b)| a * b).sum();
        assert!(energy > 0.0, "p = {degree}: a constant has energy {energy}");
    }
}

/// A pure Neumann problem is singular by construction -- shifting the solution
/// by a constant changes nothing -- and the operator must report that, since it
/// is what tells the driver to project the null direction out.
#[test]
fn a_pure_neumann_problem_is_reported_as_singular_and_annihilates_constants() {
    let flux = Neumann(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&flux];

    let reference = ReferenceElement::new(2);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
    let equation = Laplace::new();
    let map = BoundaryMap::uniform(&mesh, 0);
    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

    assert!(operator.is_singular());

    // The modal constant: mode 0 of every element, nothing else.
    let mut constant = vec![0.0; operator.len()];
    for element in 0..mesh.n_elements() {
        constant[element * reference.n_modes()] = 1.0;
    }

    let mut applied = vec![0.0; operator.len()];
    operator.apply(&constant, &mut applied);
    let worst = applied.iter().fold(0.0f64, |worst, v| worst.max(v.abs()));
    assert!(
        worst < 1e-11,
        "a constant should be annihilated, but A(1) has magnitude {worst}"
    );

    // A Dirichlet segment anywhere pins the level.
    let value = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    let mixed: Vec<&dyn BoundaryCondition<1>> = vec![&flux, &value];
    let mixed_map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] < -0.5));
    let pinned = LdgOperator::new(&mesh, &reference, &equation, &mixed_map, mixed);
    assert!(!pinned.is_singular());
}

/// Conjugate gradient must reach the same answer a direct solve does. Built on a
/// mesh small enough to form the matrix densely by applying the operator to unit
/// vectors, which is also an independent check that the matrix-free application
/// is the matrix it claims to be.
#[test]
fn conjugate_gradient_agrees_with_a_dense_direct_solve() {
    let reference = ReferenceElement::new(1);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
    let equation = Poisson::new(|[x, y]: [f64; 2]| 1.0 + x * y);
    let boundary = Dirichlet(|[x, _]: [f64; 2], _: [f64; 2], _: f64| [0.25 * x]);
    let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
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
    let direct = gaussian_solve(&mut matrix.clone(), &mut rhs.clone(), length);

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
