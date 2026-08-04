//! An end-loaded cantilever, against the closed-form two-dimensional solution.
//!
//! This is the problem an engineer would reach for to decide whether to believe
//! the solver, and it is worth having in exactly that form: a beam, a load, a
//! tip deflection, compared against a number that can be computed on paper.
//!
//! ## The exact field
//!
//! The beam occupies `0 <= x <= L`, `-c <= y <= c`, with unit thickness and
//! `I = 2 c^3 / 3`. The Airy solution (Timoshenko & Goodier, *Theory of
//! Elasticity*, Art. 21) is
//!
//! ```text
//! sigma_xx = P (L - x) y / I
//! sigma_yy = 0
//! sigma_xy = -P (c^2 - y^2) / (2 I)
//! ```
//!
//! which satisfies equilibrium with no body force, leaves `y = +-c`
//! traction-free, and carries a resultant `-P` (downward) through the end
//! `x = L`. Integrating the plane-stress strains with the origin held against
//! translation and against rotation of the vertical fibre -- `u = v = 0` and
//! `du/dy = 0` at `(0, 0)` -- gives
//!
//! ```text
//! u = P y (L x - x^2 / 2) / (E I) - nu P y^3 / (6 E I) + P y^3 / (6 G I)
//! v = -nu P (L - x) y^2 / (2 E I) - P c^2 x / (2 G I) - P (L x^2 / 2 - x^3 / 6) / (E I)
//! ```
//!
//! Both components are **cubic**, so at `p >= 3` the exact solution lies in the
//! discrete space and the patch-test argument applies: the answer must come back
//! to machine precision, tractions and all. That turns a benchmark that would
//! normally be judged by eye into one with a sharp threshold.
//!
//! The tip deflection follows by substitution:
//!
//! ```text
//! -v(L, 0) = P L^3 / (3 E I) + P c^2 L / (2 G I)
//! ```
//!
//! the first term being exactly Euler-Bernoulli and the second the shear
//! correction, which for this end condition is `3 P L / (2 G A)` against
//! Timoshenko's `6 P L / (5 G A)`. The two differ because "built in" means
//! something slightly different in each, which is why the test that uses a
//! pointwise clamp brackets the answer rather than pinning it.

mod benchmarks;

use benchmarks::structured_rectangle;

use fea_dg::mesh::boundary::{BoundaryCondition, BoundaryMap, Dirichlet};
use fea_dg::mesh::dg_mesh::DgMesh;
use fea_dg::reference::dubiner::Dubiner;
use fea_dg::reference::element::ReferenceElement;
use fea_dg::solver::residual::LdgOperator;
use fea_dg::solver::solution::Solution;
use fea_dg::{solve_steady, LinearElasticity, PlaneState, SteadyOptions, Traction};

/// Beam geometry and material, and everything derived from them.
#[derive(Clone, Copy)]
struct Cantilever {
    length: f64,
    /// Half the depth.
    half_depth: f64,
    youngs: f64,
    poisson: f64,
    /// Downward tip load, per unit thickness.
    load: f64,
}

impl Cantilever {
    fn second_moment(&self) -> f64 {
        2.0 * self.half_depth.powi(3) / 3.0
    }

    fn shear_modulus(&self) -> f64 {
        self.youngs / (2.0 * (1.0 + self.poisson))
    }

    /// `(sigma_xx, sigma_yy, sigma_xy)` of the Airy solution.
    fn stress(&self, [x, y]: [f64; 2]) -> [f64; 3] {
        let i = self.second_moment();
        [
            self.load * (self.length - x) * y / i,
            0.0,
            -self.load * (self.half_depth * self.half_depth - y * y) / (2.0 * i),
        ]
    }

    fn displacement(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let i = self.second_moment();
        let e = self.youngs;
        let g = self.shear_modulus();
        let p = self.load;
        [
            p * y * (self.length * x - x * x / 2.0) / (e * i) - self.poisson * p * y.powi(3)
                / (6.0 * e * i)
                + p * y.powi(3) / (6.0 * g * i),
            -self.poisson * p * (self.length - x) * y * y / (2.0 * e * i)
                - p * self.half_depth * self.half_depth * x / (2.0 * g * i)
                - p * (self.length * x * x / 2.0 - x.powi(3) / 6.0) / (e * i),
        ]
    }

    fn displacement_gradient(&self, [x, y]: [f64; 2]) -> [[f64; 2]; 2] {
        let i = self.second_moment();
        let e = self.youngs;
        let g = self.shear_modulus();
        let p = self.load;
        [
            [
                p * y * (self.length - x) / (e * i),
                p * (self.length * x - x * x / 2.0) / (e * i)
                    - self.poisson * p * y * y / (2.0 * e * i)
                    + p * y * y / (2.0 * g * i),
            ],
            [
                self.poisson * p * y * y / (2.0 * e * i)
                    - p * self.half_depth * self.half_depth / (2.0 * g * i)
                    - p * (self.length * x - x * x / 2.0) / (e * i),
                -self.poisson * p * (self.length - x) * y / (e * i),
            ],
        ]
    }

    /// `-v(L, 0)`: the downward tip deflection of the exact field.
    fn exact_tip_deflection(&self) -> f64 {
        -self.displacement([self.length, 0.0])[1]
    }

    /// `P L^3 / (3 E I)`, the slender-beam answer.
    fn euler_bernoulli(&self) -> f64 {
        self.load * self.length.powi(3) / (3.0 * self.youngs * self.second_moment())
    }

    /// `P L^3 / (3 E I) + P L / (kappa G A)`, with the usual `kappa = 5/6` for a
    /// rectangle.
    fn timoshenko(&self) -> f64 {
        let area = 2.0 * self.half_depth;
        self.euler_bernoulli()
            + self.load * self.length / ((5.0 / 6.0) * self.shear_modulus() * area)
    }

    fn equation(&self) -> LinearElasticity<impl Fn([f64; 2]) -> [f64; 2] + Copy> {
        LinearElasticity::from_youngs(self.youngs, self.poisson, PlaneState::Stress, |_| {
            [0.0, 0.0]
        })
    }

    /// The traction the exact stress field puts on a face with the given normal.
    fn traction(&self) -> impl Fn([f64; 2], [f64; 2], f64) -> [f64; 2] + Copy {
        let beam = *self;
        move |x, normal: [f64; 2], _| {
            let [sxx, syy, sxy] = beam.stress(x);
            [
                sxx * normal[0] + sxy * normal[1],
                sxy * normal[0] + syy * normal[1],
            ]
        }
    }

    fn mesh(&self, nx: usize, ny: usize) -> DgMesh {
        structured_rectangle(
            [0.0, -self.half_depth],
            [self.length, 2.0 * self.half_depth],
            nx,
            ny,
        )
    }
}

/// The displacement at a physical point, averaged over every element that
/// contains it.
///
/// Averaging rather than taking the first hit: on a discontinuous space the
/// point sits on a face shared by several elements whose traces differ, and
/// picking one of them would make the measurement depend on element ordering.
/// The spread between them is itself the local jump, and it vanishes as the
/// solution converges.
fn displacement_at(
    mesh: &DgMesh,
    degree: usize,
    solution: &Solution<2>,
    point: [f64; 2],
) -> [f64; 2] {
    let dubiner = Dubiner::new(degree);
    let mut basis = vec![0.0; dubiner.len()];
    let mut total = [0.0; 2];
    let mut hits = 0;

    for element in 0..mesh.n_elements() {
        let geometry = mesh.geometry(element);
        let origin = mesh.coords()[mesh.elements()[element][0] as usize];
        let offset = [point[0] - origin[0], point[1] - origin[1]];
        // The map is affine, so grad_r and grad_s -- the rows of the inverse
        // Jacobian -- give the reference coordinates directly.
        let r = geometry.grad_r[0] * offset[0] + geometry.grad_r[1] * offset[1];
        let s = geometry.grad_s[0] * offset[0] + geometry.grad_s[1] * offset[1];
        if r < -1e-9 || s < -1e-9 || r + s > 1.0 + 1e-9 {
            continue;
        }

        dubiner.evaluate(r.clamp(0.0, 1.0), s.clamp(0.0, 1.0), &mut basis);
        let value = solution.evaluate_with(element, &basis);
        total[0] += value[0];
        total[1] += value[1];
        hits += 1;
    }

    assert!(hits > 0, "no element contains {point:?}");
    [total[0] / hits as f64, total[1] / hits as f64]
}

fn slender() -> Cantilever {
    Cantilever {
        length: 4.0,
        half_depth: 0.25,
        youngs: 1000.0,
        poisson: 0.3,
        load: 1.0,
    }
}

/// The exact field is cubic, so at `p = 3` it lies in the discrete space and
/// must be reproduced to machine precision -- including through the parabolic
/// shear traction on the loaded end and the traction-free top and bottom.
///
/// Only the clamped end is given displacement data. Everything else the solver
/// learns from the loads, which is what makes this a test of the load path
/// rather than of the interpolation.
#[test]
fn a_loaded_cantilever_reproduces_the_airy_solution_exactly() {
    let beam = slender();
    let mesh = beam.mesh(8, 2);
    let equation = beam.equation();

    for degree in 3..=4 {
        let reference = ReferenceElement::new(degree);

        let clamped = Dirichlet(move |x: [f64; 2], _: [f64; 2], _: f64| beam.displacement(x));
        let loaded = Traction(beam.traction());
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&clamped, &loaded];
        // Tag 0 is the clamped end at x = 0; everything else carries its exact
        // traction, which is zero along the top and bottom.
        let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > -0.5));

        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "p = {degree}: {report:?}");

        let error = solution.l2_error(&mesh, &reference, |x| beam.displacement(x));
        let scale = beam.exact_tip_deflection();
        assert!(
            error < 1e-9 * scale,
            "p = {degree}: the Airy field came back with L2 error {error:.3e} \
             against a tip deflection of {scale:.3e}"
        );

        let tip = -displacement_at(&mesh, degree, &solution, [beam.length, 0.0])[1];
        let relative = (tip - scale).abs() / scale;
        assert!(
            relative < 1e-8,
            "p = {degree}: tip deflection {tip:.6e} against the exact {scale:.6e}"
        );
    }
}

/// The exact tip deflection must sit just above Euler-Bernoulli, which neglects
/// shear entirely, and near Timoshenko, which corrects for it with a shape
/// factor. This is arithmetic on the closed form rather than a solve -- it is
/// here so the bracket the next test uses is stated where it can be checked.
#[test]
fn the_closed_form_tip_deflection_brackets_the_beam_theories() {
    let beam = slender();
    let exact = beam.exact_tip_deflection();
    let bernoulli = beam.euler_bernoulli();
    let timoshenko = beam.timoshenko();

    println!(
        "L/h = {:.0}: Euler-Bernoulli {bernoulli:.6e}, elasticity {exact:.6e}, \
         Timoshenko {timoshenko:.6e}",
        beam.length / (2.0 * beam.half_depth)
    );

    assert!(
        exact > bernoulli,
        "shear must add deflection: {exact} against {bernoulli}"
    );
    // The two shear corrections differ by 5/4 -- 3/(2 G A) against 6/(5 G A) --
    // so the elasticity answer sits above Timoshenko's by a quarter of a
    // correction that is itself small on a slender beam.
    assert!(
        exact < 1.05 * timoshenko,
        "elasticity {exact} is far above Timoshenko {timoshenko}"
    );
}

/// The engineering setup: the clamped end held at zero displacement pointwise,
/// rather than given the exact field, and the load applied as a traction.
///
/// A pointwise clamp is *stiffer* than the classical end condition -- it
/// suppresses the warping the exact solution has at `x = 0` -- so the answer
/// comes out below the closed form. The bracket is deliberately loose at the
/// bottom for that reason: tightening it would be asserting a guess about how
/// much stiffer, which is a boundary-layer effect and not something this test
/// knows.
#[test]
fn a_pointwise_clamped_cantilever_deflects_close_to_beam_theory() {
    let beam = Cantilever {
        length: 10.0,
        half_depth: 0.5,
        youngs: 1.0e5,
        poisson: 0.3,
        load: 1.0,
    };
    let mesh = beam.mesh(40, 4);
    let equation = beam.equation();
    let degree = 2;
    let reference = ReferenceElement::new(degree);

    let clamped = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [0.0, 0.0]);
    let loaded = Traction(beam.traction());
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&clamped, &loaded];
    let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > -0.5));

    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
    let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
    assert!(report.converged, "{report:?}");

    let tip = -displacement_at(&mesh, degree, &solution, [beam.length, 0.0])[1];
    let bernoulli = beam.euler_bernoulli();
    let timoshenko = beam.timoshenko();

    println!(
        "pointwise clamp, L/h = 10: solved {tip:.6e}, Euler-Bernoulli {bernoulli:.6e}, \
         Timoshenko {timoshenko:.6e}"
    );

    assert!(
        tip > 0.9 * bernoulli,
        "solved tip deflection {tip:.6e} is well below Euler-Bernoulli {bernoulli:.6e}"
    );
    assert!(
        tip < 1.15 * timoshenko,
        "solved tip deflection {tip:.6e} is well above Timoshenko {timoshenko:.6e}"
    );
}

/// Linear elasticity is linear, and the cheapest way to say so is to double the
/// load and quadruple the stiffness. It catches an equation that is right up to
/// a factor -- which every convergence test above would report as optimal, since
/// they each compare against a load derived from the same constants.
#[test]
fn the_response_is_linear_in_the_load_and_inverse_in_the_stiffness() {
    let base = slender();
    let mesh = base.mesh(8, 2);
    let degree = 3;
    let reference = ReferenceElement::new(degree);

    let solve = |beam: Cantilever| {
        let equation = beam.equation();
        let clamped = Dirichlet(move |x: [f64; 2], _: [f64; 2], _: f64| beam.displacement(x));
        let loaded = Traction(beam.traction());
        let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&clamped, &loaded];
        let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > -0.5));
        let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
        let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
        assert!(report.converged, "{report:?}");
        -displacement_at(&mesh, degree, &solution, [beam.length, 0.0])[1]
    };

    let reference_tip = solve(base);

    let doubled = solve(Cantilever {
        load: 2.0 * base.load,
        ..base
    });
    assert!(
        (doubled / reference_tip - 2.0).abs() < 1e-8,
        "doubling the load gave {doubled} against {reference_tip}"
    );

    let stiffer = solve(Cantilever {
        youngs: 4.0 * base.youngs,
        ..base
    });
    assert!(
        (stiffer / reference_tip - 0.25).abs() < 1e-8,
        "quadrupling the modulus gave {stiffer} against {reference_tip}"
    );
}

/// The broken H1 error measures the recovered gradient, and so the stress. A
/// displacement that is right while its gradient is not would pass every test
/// above and still draw the wrong stress picture, which is the output this whole
/// study exists to produce.
#[test]
fn the_recovered_gradient_matches_the_exact_strain_field() {
    let beam = slender();
    let mesh = beam.mesh(8, 2);
    let equation = beam.equation();
    let degree = 3;
    let reference = ReferenceElement::new(degree);

    let clamped = Dirichlet(move |x: [f64; 2], _: [f64; 2], _: f64| beam.displacement(x));
    let loaded = Traction(beam.traction());
    let conditions: Vec<&dyn BoundaryCondition<2>> = vec![&clamped, &loaded];
    let map = BoundaryMap::classify(&mesh, |_, normal| u16::from(normal[0] > -0.5));

    let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
    let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
    assert!(report.converged, "{report:?}");

    let error = solution.broken_h1_error(&mesh, &reference, |x| beam.displacement_gradient(x));
    // Scaled by the peak strain, which is sigma_max / E at the root.
    let peak_strain = beam.load * beam.length * beam.half_depth
        / (beam.second_moment() * beam.youngs);
    assert!(
        error < 1e-8 * peak_strain,
        "the broken H1 error is {error:.3e} against a peak strain of {peak_strain:.3e}"
    );
}
