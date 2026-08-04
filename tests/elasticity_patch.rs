//! The patch test for elasticity: a displacement field that lies in the discrete
//! space must be reproduced to machine precision.
//!
//! The argument is the one `tests/patch_test.rs` makes for Poisson -- Galerkin
//! orthogonality plus coercivity force the error to vanish when the exact
//! solution is in the space -- and it carries over unchanged, because the only
//! property of the flux it uses is the self-adjointness asserted in
//! `src/equation/elasticity.rs`. That makes this the sharpest and cheapest test
//! of the elastic path: a wrong penalty sign, a flux from the wrong side, a
//! mis-oriented normal, or a transposed `sigma_xy` all show up as an error of
//! order one rather than as a slightly disappointing rate.
//!
//! Three things are swept that the scalar patch test has no analogue for.
//!
//! **Both components.** A monomial is placed in `u_x` with `u_y` zero, and then
//! the other way round. The two are not symmetric under the code: the volume
//! term walks variables in a fixed order and the stress rows are written out by
//! hand, so a swapped row survives one and not the other.
//!
//! **Both idealisations.** Plane stress and plane strain differ only in
//! `lambda`, and running one of them proves nothing about whether the
//! substitution was applied -- or applied and then silently dropped.
//!
//! **The traction sign.** `J = -sigma`, so prescribing a traction `t` means
//! prescribing `J . n = -t`. Both readings are plausible and only one is the
//! load that was asked for, which is why `Traction` exists and why the test
//! that exercises it is called out here rather than left as one arrangement
//! among several.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet};
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::{roller, solve_steady, LinearElasticity, PlaneState, Solution, SteadyOptions, Traction};

/// `x^m y^k` and every partial derivative the elastic residual needs.
#[derive(Clone, Copy)]
struct Monomial {
    m: i32,
    k: i32,
}

impl Monomial {
    fn value(&self, [x, y]: [f64; 2]) -> f64 {
        x.powi(self.m) * y.powi(self.k)
    }

    fn dx(&self, [x, y]: [f64; 2]) -> f64 {
        if self.m == 0 {
            0.0
        } else {
            self.m as f64 * x.powi(self.m - 1) * y.powi(self.k)
        }
    }

    fn dy(&self, [x, y]: [f64; 2]) -> f64 {
        if self.k == 0 {
            0.0
        } else {
            self.k as f64 * x.powi(self.m) * y.powi(self.k - 1)
        }
    }

    fn dxx(&self, [x, y]: [f64; 2]) -> f64 {
        if self.m < 2 {
            0.0
        } else {
            (self.m * (self.m - 1)) as f64 * x.powi(self.m - 2) * y.powi(self.k)
        }
    }

    fn dyy(&self, [x, y]: [f64; 2]) -> f64 {
        if self.k < 2 {
            0.0
        } else {
            (self.k * (self.k - 1)) as f64 * x.powi(self.m) * y.powi(self.k - 2)
        }
    }

    fn dxy(&self, [x, y]: [f64; 2]) -> f64 {
        if self.m == 0 || self.k == 0 {
            0.0
        } else {
            (self.m * self.k) as f64 * x.powi(self.m - 1) * y.powi(self.k - 1)
        }
    }
}

/// The exact field `u = f e_component`, its gradient, and the body force that
/// makes it an equilibrium state.
///
/// ```text
/// b_i = -(div sigma)_i = -[(lambda + mu) d_i(div u) + mu lap u_i]
/// ```
///
/// Derived once here rather than per test: the identity
/// `d_j(d_i u_j + d_j u_i) = d_i(div u) + lap u_i` is the only step, and it is
/// the step where a stray factor of two would go unnoticed.
fn placed(
    f: Monomial,
    component: usize,
    lambda: f64,
    mu: f64,
) -> (
    impl Fn([f64; 2]) -> [f64; 2] + Copy,
    impl Fn([f64; 2]) -> [[f64; 2]; 2] + Copy,
    impl Fn([f64; 2]) -> [f64; 2] + Copy,
) {
    let exact = move |x: [f64; 2]| {
        let mut u = [0.0; 2];
        u[component] = f.value(x);
        u
    };
    let gradient = move |x: [f64; 2]| {
        let mut q = [[0.0; 2]; 2];
        q[component] = [f.dx(x), f.dy(x)];
        q
    };
    let body_force = move |x: [f64; 2]| {
        // div u is the derivative of f along `component`.
        let (d_div_dx, d_div_dy) = if component == 0 {
            (f.dxx(x), f.dxy(x))
        } else {
            (f.dxy(x), f.dyy(x))
        };
        let laplacian = f.dxx(x) + f.dyy(x);
        let mut b = [
            -(lambda + mu) * d_div_dx,
            -(lambda + mu) * d_div_dy,
        ];
        b[component] -= mu * laplacian;
        b
    };
    (exact, gradient, body_force)
}

/// `sigma . n` from an exact gradient, which is the traction to prescribe.
fn traction_of(
    gradient: impl Fn([f64; 2]) -> [[f64; 2]; 2] + Copy,
    lambda: f64,
    mu: f64,
) -> impl Fn([f64; 2], [f64; 2], f64) -> [f64; 2] + Copy {
    move |x: [f64; 2], normal: [f64; 2], _| {
        let q = gradient(x);
        let dilatation = lambda * (q[0][0] + q[1][1]);
        let sxx = dilatation + 2.0 * mu * q[0][0];
        let syy = dilatation + 2.0 * mu * q[1][1];
        let sxy = mu * (q[0][1] + q[1][0]);
        [
            sxx * normal[0] + sxy * normal[1],
            sxy * normal[0] + syy * normal[1],
        ]
    }
}

const PLANES: [PlaneState; 2] = [PlaneState::Strain, PlaneState::Stress];

/// The Lame pair, from the textbook formulae.
///
/// Deliberately *not* read off a constructed [`LinearElasticity`]: the body
/// force and the prescribed tractions have to be derived from the material
/// independently, or a wrong constant inside the equation would be cancelled by
/// the same wrong constant in the data and every field below would be
/// reproduced exactly for a material nobody asked for.
fn lame(youngs: f64, nu: f64, plane: PlaneState) -> (f64, f64) {
    let mu = youngs / (2.0 * (1.0 + nu));
    let lambda = match plane {
        PlaneState::Strain => youngs * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)),
        PlaneState::Stress => youngs * nu / (1.0 - nu * nu),
    };
    (lambda, mu)
}

#[test]
fn prescribed_displacement_reproduces_an_in_space_field_exactly() {
    for plane in PLANES {
        let (lambda, mu) = lame(2.5, 0.3, plane);

        for degree in 1..=3 {
            let reference = ReferenceElement::new(degree);
            let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

            for component in 0..2 {
                for m in 0..=degree as i32 {
                    for k in 0..=(degree as i32 - m) {
                        let f = Monomial { m, k };
                        let (exact, _, body_force) = placed(f, component, lambda, mu);
                        let equation =
                            LinearElasticity::from_youngs(2.5, 0.3, plane, body_force);
                        let boundary = Dirichlet(move |x, _, _| exact(x));
                        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
                        let map = BoundaryMap::uniform(&mesh, 0);
                        let mut operator =
                            LdgOperator::new(&mesh, &reference, &equation, &map, conditions);

                        let (solution, report) =
                            solve_steady(&mut operator, &SteadyOptions::default());
                        assert!(
                            report.converged,
                            "{plane:?}, p = {degree}, u_{component} = x^{m} y^{k}: {report:?}"
                        );

                        let error = solution.l2_error(&mesh, &reference, exact);
                        assert!(
                            error < 1e-9,
                            "{plane:?}, p = {degree}: u_{component} = x^{m} y^{k} came back \
                             with L2 error {error} after {} iterations",
                            report.iterations
                        );
                    }
                }
            }
        }
    }
}

/// A loaded side, with prescribed displacement on the other three.
///
/// **This is the test that catches the `J . n = -t` sign.** With the negation
/// missing the residual imposes the opposite load, which is still a well-posed
/// problem with a smooth answer -- it is simply a different one, and only an
/// exactly-known solution makes the difference visible.
#[test]
fn a_loaded_side_reproduces_an_in_space_field_exactly() {
    for plane in PLANES {
        let (lambda, mu) = lame(2.5, 0.3, plane);

        for degree in 1..=3 {
            let reference = ReferenceElement::new(degree);
            let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

            for component in 0..2 {
                for m in 0..=degree as i32 {
                    for k in 0..=(degree as i32 - m) {
                        let f = Monomial { m, k };
                        let (exact, gradient, body_force) = placed(f, component, lambda, mu);
                        let equation =
                            LinearElasticity::from_youngs(2.5, 0.3, plane, body_force);

                        let held = Dirichlet(move |x, _, _| exact(x));
                        let load = Traction(traction_of(gradient, lambda, mu));
                        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&held, &load];
                        let map =
                            BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > 0.5));

                        let mut operator =
                            LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
                        let (solution, report) =
                            solve_steady(&mut operator, &SteadyOptions::default());
                        assert!(
                            report.converged,
                            "{plane:?}, p = {degree}, u_{component} = x^{m} y^{k}: {report:?}"
                        );

                        let error = solution.l2_error(&mesh, &reference, exact);
                        assert!(
                            error < 1e-8,
                            "{plane:?}, p = {degree}: u_{component} = x^{m} y^{k} with a \
                             loaded side has L2 error {error}"
                        );
                    }
                }
            }
        }
    }
}

/// A biaxial stretch held by rollers on two sides and loaded on the other two --
/// the setup a symmetry model of a plate under tension actually uses.
///
/// `u = (a x, b y)` is chosen so the rollers are exactly consistent with it:
/// `u_x = 0` on `x = 0`, `u_y = 0` on `y = 0`, and `sigma_xy = 0` everywhere, so
/// the traction the roller leaves free is genuinely zero rather than merely
/// small. The three rigid motions are all held -- the rotation because
/// `u_x = -y` is non-zero along the left edge -- so the problem is well posed
/// with no displacement prescribed anywhere.
#[test]
fn rollers_and_a_load_reproduce_a_biaxial_stretch() {
    const A: f64 = 0.03;
    const B: f64 = -0.011;

    for plane in PLANES {
        let (lambda, mu) = lame(2.5, 0.3, plane);
        let exact = |[x, y]: [f64; 2]| [A * x, B * y];
        let gradient = |_: [f64; 2]| [[A, 0.0], [0.0, B]];

        for degree in 1..=3 {
            let reference = ReferenceElement::new(degree);
            let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
            let equation =
                LinearElasticity::from_youngs(2.5, 0.3, plane, |_: [f64; 2]| [0.0, 0.0]);

            let hold_x = roller(0);
            let hold_y = roller(1);
            let load = Traction(traction_of(gradient, lambda, mu));
            let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&hold_x, &hold_y, &load];
            // 0 on the left edge, 1 on the bottom, 2 on the loaded right and top.
            let map = BoundaryMap::classify(&mesh, |_, normal| {
                if normal[0] < -0.5 {
                    0
                } else if normal[1] < -0.5 {
                    1
                } else {
                    2
                }
            });

            let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
            let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
            assert!(report.converged, "{plane:?}, p = {degree}: {report:?}");

            let error = solution.l2_error(&mesh, &reference, exact);
            assert!(
                error < 1e-10,
                "{plane:?}, p = {degree}: a roller-held biaxial stretch has L2 error {error}"
            );
        }
    }
}

/// The recovered gradient is the *stress*, which is the output the study exists
/// to draw, so it gets its own in-space check.
///
/// It is not implied by the displacement being exact. `q` comes from the LDG
/// auxiliary solve, with its own interface trace and its own boundary data, and
/// it is entirely possible to reproduce `u` exactly while recovering a `q` that
/// is wrong near the boundary -- which is what a stress plot would show as a
/// fringe of nonsense one element deep along every support.
///
/// The mechanism is worth stating, since it is why machine precision is the
/// right threshold and not merely a tight one: when `u_h` is the exact in-space
/// field it is continuous, so the alternating trace `uhat` taken from the left
/// equals the trace from the right, and the lifted recovery integrates by parts
/// back to `grad u` identically.
#[test]
fn the_recovered_gradient_reproduces_an_in_space_strain_exactly() {
    use fea_dg::solver::gradient::gradient_trace;

    let degree = 2;
    let reference = ReferenceElement::new(degree);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

    let (lambda, mu) = lame(2.5, 0.3, PlaneState::Strain);
    let f = Monomial { m: 1, k: 1 };
    let (exact, exact_gradient, body_force) = placed(f, 0, lambda, mu);
    let equation = LinearElasticity::from_youngs(2.5, 0.3, PlaneState::Strain, body_force);
    let boundary = Dirichlet(move |x, _, _| exact(x));
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
    let map = BoundaryMap::uniform(&mesh, 0);

    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
    let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
    assert!(report.converged, "{report:?}");

    let n_modes = reference.n_modes();
    let recovered = operator.recover_gradient(solution.coefficients()).to_vec();

    let mut worst = 0.0f64;
    for element in 0..mesh.n_elements() {
        for point in 0..reference.n_volume_points() {
            let basis = reference.volume_basis(point);
            let q = gradient_trace::<2>(&recovered, n_modes, element, basis);
            let x = mesh.map_to_physical(element, reference.volume_points()[point]);
            let expected = exact_gradient(x);
            for variable in 0..2 {
                for dimension in 0..2 {
                    worst = worst.max((q[variable][dimension] - expected[variable][dimension]).abs());
                }
            }
        }
    }

    assert!(
        worst < 1e-9,
        "the recovered gradient is off by {worst:.3e} from the exact strain field"
    );
}

/// The penalty is a conditioning knob, not part of the discretisation's
/// consistency, so varying it over two orders of magnitude must leave an
/// in-space solution exact.
///
/// It does **not** follow that the penalty may be switched off. For the scalar
/// Laplacian a zero penalty is still coercive; the elastic argument runs through
/// `sym`, which piecewise-rigid fields annihilate, so a zero penalty leaves a
/// null space unrelated to the boundary conditions. The sweep starts above zero
/// deliberately.
#[test]
fn the_penalty_constant_does_not_affect_an_exactly_representable_solution() {
    let degree = 2;
    let reference = ReferenceElement::new(degree);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);

    let (lambda, mu) = lame(2.5, 0.3, PlaneState::Strain);
    let f = Monomial { m: 1, k: 1 };
    let (exact, _, body_force) = placed(f, 0, lambda, mu);
    let equation = LinearElasticity::from_youngs(2.5, 0.3, PlaneState::Strain, body_force);
    let boundary = Dirichlet(move |x, _, _| exact(x));
    let map = BoundaryMap::uniform(&mesh, 0);

    for constant in [0.25, 1.0, 5.0, 50.0] {
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
        let mut operator =
            LdgOperator::with_penalty(&mesh, &reference, &equation, &map, conditions, constant);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "penalty {constant}: {report:?}");

        let error = solution.l2_error(&mesh, &reference, exact);
        assert!(
            error < 1e-9,
            "penalty {constant} gave L2 error {error}, so it is affecting consistency"
        );
    }
}

/// Preconditioning must change how long the solve takes and nothing else.
///
/// The elastic case is the one `SteadyOptions::preconditioned` warns about: the
/// block ignores the `sigma_xy` coupling and is built from the scalar P-wave
/// modulus, so it is a coarser approximation here than for Poisson. The
/// iteration counts are printed rather than bounded, because what the
/// approximation is worth is a measurement, not a specification.
#[test]
fn preconditioning_changes_the_iteration_count_but_not_the_answer() {
    let degree = 3;
    let reference = ReferenceElement::new(degree);
    let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 5, 5);

    let (lambda, mu) = lame(2.5, 0.3, PlaneState::Strain);
    let f = Monomial { m: 2, k: 1 };
    let (exact, _, body_force) = placed(f, 1, lambda, mu);
    let equation = LinearElasticity::from_youngs(2.5, 0.3, PlaneState::Strain, body_force);
    let boundary = Dirichlet(move |x, _, _| exact(x));
    let map = BoundaryMap::uniform(&mesh, 0);

    let mut answers: Vec<Solution<2>> = Vec::new();
    let mut counts = Vec::new();

    for preconditioned in [false, true] {
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&boundary];
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
        let options = SteadyOptions {
            preconditioned,
            ..Default::default()
        };
        let (solution, report) = solve_steady(&mut operator, &options);
        assert!(
            report.converged,
            "preconditioned = {preconditioned}: {report:?}"
        );
        counts.push(report.iterations);
        answers.push(solution);
    }

    println!(
        "elastic conjugate gradient: {} iterations unpreconditioned, {} with block Jacobi",
        counts[0], counts[1]
    );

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
        "preconditioning took {} iterations against {} without, \
         so the block approximation is not helping at all",
        counts[1],
        counts[0]
    );
}
