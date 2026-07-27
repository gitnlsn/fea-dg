//! The patch test: a solution that lies in the discrete space must be
//! reproduced to machine precision.
//!
//! If the exact solution is a polynomial of degree at most `p`, Galerkin
//! orthogonality plus coercivity force the discrete solution to *be* it -- the
//! error satisfies `a(e, e) = 0` with `e` in the space, so `e = 0`. There is no
//! discretisation error to hide behind, which makes this the sharpest and
//! cheapest test in the suite: a wrong penalty sign, a flux taken from the wrong
//! side, a mis-oriented normal, or a boundary term off by a factor all show up
//! as an error of order one rather than as a slightly disappointing rate.
//!
//! Every monomial the space contains is swept, and each of the three boundary
//! condition types is exercised, because a boundary term can be right for the
//! data it was written against and wrong for another.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet, Neumann, Robin};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::{solve_steady, Poisson, Solution, SteadyOptions};

/// `x^m y^k`, its gradient, and its negative Laplacian -- the source that makes
/// it an exact Poisson solution.
fn monomial(m: i32, k: i32) -> (
    impl Fn([f64; 2]) -> f64 + Copy,
    impl Fn([f64; 2]) -> [f64; 2] + Copy,
    impl Fn([f64; 2]) -> f64 + Copy,
) {
    let value = move |[x, y]: [f64; 2]| x.powi(m) * y.powi(k);
    let gradient = move |[x, y]: [f64; 2]| {
        [
            if m == 0 { 0.0 } else { m as f64 * x.powi(m - 1) * y.powi(k) },
            if k == 0 { 0.0 } else { k as f64 * x.powi(m) * y.powi(k - 1) },
        ]
    };
    // -laplacian(x^m y^k)
    let source = move |[x, y]: [f64; 2]| {
        let xx = if m < 2 { 0.0 } else { (m * (m - 1)) as f64 * x.powi(m - 2) * y.powi(k) };
        let yy = if k < 2 { 0.0 } else { (k * (k - 1)) as f64 * x.powi(m) * y.powi(k - 2) };
        -(xx + yy)
    };
    (value, gradient, source)
}

#[test]
fn dirichlet_data_reproduces_an_in_space_polynomial_exactly() {
    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

        for m in 0..=degree as i32 {
            for k in 0..=(degree as i32 - m) {
                let (exact, _, source) = monomial(m, k);
                let equation = Poisson::new(source);
                let boundary = Dirichlet(move |x, _, _| [exact(x)]);
                let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
                let map = BoundaryMap::uniform(&mesh, 0);
                let mut operator =
                    LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

                let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
                assert!(report.converged, "p = {degree}, x^{m} y^{k}: {report:?}");

                let error = solution.l2_error(&mesh, &reference, |x| [exact(x)]);
                assert!(
                    error < 1e-10,
                    "p = {degree}: x^{m} y^{k} came back with L2 error {error} \
                     after {} iterations",
                    report.iterations
                );
            }
        }
    }
}

/// Neumann on one side, Dirichlet on the other three. Pure Neumann would leave
/// the level undetermined, and this test is about the flux term rather than the
/// null space.
#[test]
fn a_neumann_side_reproduces_an_in_space_polynomial_exactly() {
    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

        for m in 0..=degree as i32 {
            for k in 0..=(degree as i32 - m) {
                let (exact, gradient, source) = monomial(m, k);
                let equation = Poisson::new(source);

                let dirichlet = Dirichlet(move |x, _, _| [exact(x)]);
                // J . n = -grad u . n, since the Poisson flux is the negated
                // gradient. Getting this backwards is precisely the confusion
                // the normal argument exists to make visible.
                let neumann = Neumann(move |x, normal: [f64; 2], _| {
                    let g = gradient(x);
                    [-(g[0] * normal[0] + g[1] * normal[1])]
                });
                let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&dirichlet, &neumann];
                let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > 0.5));

                let mut operator =
                    LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
                let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
                assert!(report.converged, "p = {degree}, x^{m} y^{k}: {report:?}");

                let error = solution.l2_error(&mesh, &reference, |x| [exact(x)]);
                assert!(
                    error < 1e-9,
                    "p = {degree}: x^{m} y^{k} with a Neumann side has L2 error {error}"
                );
            }
        }
    }
}

/// An absorbing Robin side, `k du/dn + c u = g`, against Dirichlet elsewhere.
#[test]
fn a_robin_side_reproduces_an_in_space_polynomial_exactly() {
    const COEFFICIENT: f64 = 3.0;

    for degree in 1..=3 {
        let reference = ReferenceElement::new(degree);
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

        for m in 0..=degree as i32 {
            for k in 0..=(degree as i32 - m) {
                let (exact, gradient, source) = monomial(m, k);
                let equation = Poisson::new(source);

                let dirichlet = Dirichlet(move |x, _, _| [exact(x)]);
                // absorbing states c u - (J . n) = g, and J . n = -grad u . n,
                // so g = c u + grad u . n.
                let robin = Robin::absorbing([COEFFICIENT], move |x, normal: [f64; 2], _| {
                    let g = gradient(x);
                    [COEFFICIENT * exact(x) + g[0] * normal[0] + g[1] * normal[1]]
                });
                let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&dirichlet, &robin];
                let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[1] < -0.5));

                let mut operator =
                    LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
                let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
                assert!(report.converged, "p = {degree}, x^{m} y^{k}: {report:?}");

                let error = solution.l2_error(&mesh, &reference, |x| [exact(x)]);
                assert!(
                    error < 1e-9,
                    "p = {degree}: x^{m} y^{k} with a Robin side has L2 error {error}"
                );
            }
        }
    }
}

/// The patch test must not depend on the penalty constant. It is a conditioning
/// knob, not part of the discretisation's consistency, so varying it over two
/// orders of magnitude must leave an in-space solution exact.
#[test]
fn the_penalty_constant_does_not_affect_an_exactly_representable_solution() {
    let degree = 2;
    let reference = ReferenceElement::new(degree);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

    let exact = |[x, y]: [f64; 2]| 1.0 + 2.0 * x - 0.5 * y + x * y - 0.25 * y * y;
    let equation = Poisson::new(|_| 0.5);
    let boundary = Dirichlet(move |x, _, _| [exact(x)]);
    let map = BoundaryMap::uniform(&mesh, 0);

    for constant in [0.5, 1.0, 5.0, 50.0] {
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
        let mut operator = LdgOperator::with_penalty(
            &mesh,
            &reference,
            &equation,
            &map,
            conditions,
            constant,
        );
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "penalty {constant}: {report:?}");

        let error = solution.l2_error(&mesh, &reference, |x| [exact(x)]);
        assert!(
            error < 1e-10,
            "penalty {constant} gave L2 error {error}, so it is affecting consistency"
        );
    }
}

/// Preconditioning must change how long the solve takes and nothing else.
#[test]
fn preconditioning_changes_the_iteration_count_but_not_the_answer() {
    let degree = 3;
    let reference = ReferenceElement::new(degree);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 6, 6);

    let exact = |[x, y]: [f64; 2]| x * x * y - 0.5 * y * y * y;
    let equation = Poisson::new(|[_, y]: [f64; 2]| -(2.0 * y - 3.0 * y));
    let boundary = Dirichlet(move |x, _, _| [exact(x)]);
    let map = BoundaryMap::uniform(&mesh, 0);

    let mut answers: Vec<Solution<1>> = Vec::new();
    let mut counts = Vec::new();

    for preconditioned in [false, true] {
        let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
        let options = SteadyOptions {
            preconditioned,
            ..Default::default()
        };
        let (solution, report) = solve_steady(&mut operator, &options);
        assert!(report.converged, "preconditioned = {preconditioned}: {report:?}");
        counts.push(report.iterations);
        answers.push(solution);
    }

    let worst = answers[0]
        .coefficients()
        .iter()
        .zip(answers[1].coefficients())
        .fold(0.0f64, |worst, (a, b)| worst.max((a - b).abs()));
    assert!(
        worst < 1e-8,
        "preconditioned and unpreconditioned answers differ by {worst}"
    );

    assert!(
        counts[1] < counts[0],
        "preconditioning took {} iterations against {} without",
        counts[1],
        counts[0]
    );
}
