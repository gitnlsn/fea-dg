//! Shared harness for the benchmark suites.
//!
//! Pulled in by the other test binaries with `mod benchmarks;`, so each item is
//! unused in most of them -- hence the file-level allow, matching what
//! `nlsn-delaunay`'s own `tests/invariants.rs` does for the same reason.
//!
//! Two mesh sources live here. Structured tilings are for tests that need a mesh
//! whose every property is known in advance; mesher-driven unstructured meshes
//! are for the convergence benchmarks, because a rate measured only on
//! right-isoceles triangles in perfect rows is not evidence about a general
//! mesh.
//!
//! Mesh sequences quarter the maximum element area per level, which halves `h`.
//! Rates are then fitted against the *measured* diameter rather than the
//! requested one: on an unstructured mesh the mesher meets an area target, not a
//! diameter target, and the two differ by an element-shape factor that would bias
//! the fitted rate if assumed away.

#![allow(dead_code)]

use fea_dg::mesh::dg_mesh::DgMesh;

use nlsn_delaunay::elements::polyline::Polyline;
use nlsn_delaunay::elements::vertex::Vertex;
use nlsn_delaunay::planar::mesh::FlatMesh;
use nlsn_delaunay::planar::refine_params::RefineParams;
use nlsn_delaunay::planar::triangulator::Triangulator;

use std::rc::Rc;

/// A uniform right-triangle tiling of a rectangle.
///
/// Half the elements are listed clockwise on purpose, so that anything built on
/// this exercises the winding normalisation rather than assuming it away.
pub fn structured_rectangle(corner: [f64; 2], extent: [f64; 2], nx: usize, ny: usize) -> DgMesh {
    let mut coords = Vec::with_capacity((nx + 1) * (ny + 1) * 2);
    for j in 0..=ny {
        for i in 0..=nx {
            coords.push(corner[0] + extent[0] * i as f64 / nx as f64);
            coords.push(corner[1] + extent[1] * j as f64 / ny as f64);
        }
    }

    let index = |i: usize, j: usize| (j * (nx + 1) + i) as u32;
    let mut connectivity = Vec::with_capacity(nx * ny * 6);
    for j in 0..ny {
        for i in 0..nx {
            connectivity.extend_from_slice(&[index(i, j), index(i + 1, j), index(i + 1, j + 1)]);
            connectivity.extend_from_slice(&[index(i, j), index(i, j + 1), index(i + 1, j + 1)]);
        }
    }

    DgMesh::from_arrays(&coords, &connectivity).expect("structured rectangle is a valid mesh")
}

pub fn unit_square() -> Vec<[f64; 2]> {
    vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
}

/// The classic L-shaped domain: the unit-ish square with one quadrant removed,
/// leaving a re-entrant corner at the origin with interior angle `3 pi / 2`.
pub fn l_shape() -> Vec<[f64; 2]> {
    vec![
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [-1.0, 1.0],
        [-1.0, -1.0],
        [0.0, -1.0],
    ]
}

/// Meshes a closed polygon, refined until no element exceeds `max_area`.
///
/// The minimum angle is deliberately modest. Ruppert's algorithm is only
/// provably terminating below about 20.7 degrees, and the mesher reports
/// anything above that as empirical; a benchmark should not be the place that
/// discovers the difference.
pub fn mesh_polygon(outline: &[[f64; 2]], max_area: f64) -> DgMesh {
    let vertices: Vec<Rc<Vertex>> = outline
        .iter()
        .map(|&[x, y]| Rc::new(Vertex::new(x, y)))
        .collect();
    let boundary = Rc::new(Polyline::new_closed(vertices).expect("outline is a closed polygon"));

    let mut triangulator = Triangulator::new(&boundary);
    triangulator.triangulate();
    let outcome = triangulator.refine(RefineParams::from_min_angle_deg(20.0, Some(max_area)));
    assert!(
        !outcome.terminated_early(),
        "refinement did not converge at max_area {max_area}: {outcome:?}"
    );

    let flat = FlatMesh::from_triangulation(&triangulator.triangulation.borrow());
    DgMesh::from_flat_mesh(&flat).expect("the mesher produced a valid mesh")
}

/// A sequence of meshes with `h` roughly halving between levels.
///
/// Quartering the area target halves the linear element size, which is the
/// controllable knob the mesher offers -- there is no diameter target.
pub fn refinement_sequence(outline: &[[f64; 2]], coarsest_area: f64, levels: usize) -> Vec<DgMesh> {
    (0..levels)
        .map(|level| mesh_polygon(outline, coarsest_area / 4f64.powi(level as i32)))
        .collect()
}

/// One row of a convergence table.
#[derive(Debug, Clone, Copy)]
pub struct Level {
    pub elements: usize,
    pub h: f64,
    pub l2: f64,
    pub h1: f64,
    /// Conjugate gradient iterations, and the relative residual it reached.
    ///
    /// Carried in the table because an error that stops falling has two very
    /// different causes -- the discretisation, or the linear solve -- and
    /// without these the table cannot distinguish them.
    pub iterations: usize,
    pub relative_residual: f64,
}

/// Least-squares fit of `log(error)` against `log(h)` -- the slope is the
/// observed order of accuracy.
///
/// Fitted over every level rather than taken from the last consecutive pair,
/// because a single pair on an unstructured sequence is noisy: the meshes are
/// not nested, so each level's constant differs slightly.
pub fn fitted_rate(levels: &[Level], error: impl Fn(&Level) -> f64) -> f64 {
    let n = levels.len() as f64;
    assert!(n >= 2.0, "a rate needs at least two levels");

    let xs: Vec<f64> = levels.iter().map(|level| level.h.ln()).collect();
    let ys: Vec<f64> = levels.iter().map(|level| error(level).ln()).collect();

    let mean_x = xs.iter().sum::<f64>() / n;
    let mean_y = ys.iter().sum::<f64>() / n;

    let covariance: f64 = xs
        .iter()
        .zip(&ys)
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum();
    let variance: f64 = xs.iter().map(|x| (x - mean_x).powi(2)).sum();

    covariance / variance
}

/// The rate between the two finest levels alone.
///
/// For a problem whose asymptotic rate is limited by a singularity, a fit across
/// every level is the wrong statistic: on coarse meshes the smooth part of the
/// solution still dominates and converges at the full order, so the fit averages
/// two different regimes and reports a rate belonging to neither. The trailing
/// pair is the only part of the sequence that is asymptotic.
///
/// Correspondingly it is a *worse* statistic for a smooth problem, where every
/// level is asymptotic and using them all averages out the mesh-to-mesh noise of
/// an unstructured sequence.
pub fn trailing_rate(levels: &[Level], error: impl Fn(&Level) -> f64) -> f64 {
    assert!(levels.len() >= 2, "a rate needs at least two levels");
    let last = &levels[levels.len() - 1];
    let previous = &levels[levels.len() - 2];
    (error(previous) / error(last)).ln() / (previous.h / last.h).ln()
}

/// The exact solution of a one-dimensional Riemann problem for an ideal gas.
///
/// Two constant states meeting at a point resolve into at most three waves: a
/// shock or rarefaction running each way, and a contact discontinuity between
/// them. The whole solution is self-similar -- it depends on `x` and `t` only
/// through `s = x / t` -- so one function of `s` describes it for all time.
///
/// This is the only reference in the suite that is *exact* at a discontinuity.
/// Every smooth benchmark measures how fast the error falls; this measures
/// whether the shock is in the right place moving at the right speed, and a
/// scheme can converge beautifully to a shock at the wrong speed. That happens
/// whenever the discretisation is not genuinely conservative -- which is why the
/// state is carried as `(rho, rho u, rho v, E)` and never as pressure and
/// velocity.
///
/// Follows Toro's construction: solve for the pressure between the two waves by
/// Newton iteration, then read off which region `s` falls in.
pub fn exact_riemann(gamma: f64, left: RiemannState, right: RiemannState, s: f64) -> RiemannState {
    let sound = |state: &RiemannState| (gamma * state.pressure / state.density).sqrt();
    let (cl, cr) = (sound(&left), sound(&right));

    // Pressure function for one side, and its derivative. A shock above the
    // side's own pressure, a rarefaction below it.
    let wave = |state: &RiemannState, c: f64, p: f64| -> (f64, f64) {
        if p > state.pressure {
            let a = 2.0 / ((gamma + 1.0) * state.density);
            let b = state.pressure * (gamma - 1.0) / (gamma + 1.0);
            let root = (a / (b + p)).sqrt();
            (
                (p - state.pressure) * root,
                root * (1.0 - 0.5 * (p - state.pressure) / (b + p)),
            )
        } else {
            let ratio = p / state.pressure;
            let exponent = (gamma - 1.0) / (2.0 * gamma);
            (
                2.0 * c / (gamma - 1.0) * (ratio.powf(exponent) - 1.0),
                ratio.powf(-(gamma + 1.0) / (2.0 * gamma)) / (state.density * c),
            )
        }
    };

    // Start from the linearised (primitive-variable) estimate, floored away from
    // vacuum; Newton then converges in a handful of steps.
    let mut star_pressure = (0.5 * (left.pressure + right.pressure)
        - 0.125 * (right.velocity - left.velocity) * (left.density + right.density) * (cl + cr))
        .max(1e-12);

    for _ in 0..100 {
        let (fl, dfl) = wave(&left, cl, star_pressure);
        let (fr, dfr) = wave(&right, cr, star_pressure);
        let residual = fl + fr + right.velocity - left.velocity;
        let step = residual / (dfl + dfr);
        star_pressure = (star_pressure - step).max(1e-12);
        if (step / star_pressure).abs() < 1e-14 {
            break;
        }
    }

    let (fl, _) = wave(&left, cl, star_pressure);
    let (fr, _) = wave(&right, cr, star_pressure);
    let star_velocity = 0.5 * (left.velocity + right.velocity) + 0.5 * (fr - fl);

    // `sign` folds the two sides into one branch: +1 looking left, -1 right.
    let sample = |state: RiemannState, c: f64, sign: f64| -> RiemannState {
        let ratio = star_pressure / state.pressure;
        if star_pressure > state.pressure {
            // Shock.
            let speed = state.velocity
                - sign
                    * c
                    * ((gamma + 1.0) / (2.0 * gamma) * ratio + (gamma - 1.0) / (2.0 * gamma)).sqrt();
            if sign * (s - speed) < 0.0 {
                state
            } else {
                RiemannState {
                    density: state.density * (ratio + (gamma - 1.0) / (gamma + 1.0))
                        / ((gamma - 1.0) / (gamma + 1.0) * ratio + 1.0),
                    velocity: star_velocity,
                    pressure: star_pressure,
                }
            }
        } else {
            // Rarefaction, spread between a head and a tail.
            let star_sound = c * ratio.powf((gamma - 1.0) / (2.0 * gamma));
            let head = state.velocity - sign * c;
            let tail = star_velocity - sign * star_sound;
            if sign * (s - head) < 0.0 {
                state
            } else if sign * (s - tail) > 0.0 {
                RiemannState {
                    density: state.density * ratio.powf(1.0 / gamma),
                    velocity: star_velocity,
                    pressure: star_pressure,
                }
            } else {
                // Inside the fan.
                let factor = 2.0 / (gamma + 1.0)
                    + sign * (gamma - 1.0) / ((gamma + 1.0) * c) * (state.velocity - s);
                RiemannState {
                    density: state.density * factor.powf(2.0 / (gamma - 1.0)),
                    velocity: 2.0 / (gamma + 1.0)
                        * (sign * c + (gamma - 1.0) / 2.0 * state.velocity + s),
                    pressure: state.pressure * factor.powf(2.0 * gamma / (gamma - 1.0)),
                }
            }
        }
    };

    if s <= star_velocity {
        sample(left, cl, 1.0)
    } else {
        sample(right, cr, -1.0)
    }
}

/// One side of a Riemann problem, in primitive variables along the jump's normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiemannState {
    pub density: f64,
    pub velocity: f64,
    pub pressure: f64,
}

/// Sod's shock tube: the standard test, chosen because it produces all three
/// waves at once -- a rarefaction left, a contact in the middle, a shock right.
pub const SOD_LEFT: RiemannState = RiemannState {
    density: 1.0,
    velocity: 0.0,
    pressure: 1.0,
};
pub const SOD_RIGHT: RiemannState = RiemannState {
    density: 0.125,
    velocity: 0.0,
    pressure: 0.1,
};

/// The same table for a transient run, where the two solver columns mean
/// something else.
///
/// A steady level reports what the linear solve did; a transient one has no
/// linear solve and reports what the stepping did instead. Sharing one printer
/// between them would mean a column headed "rel res" carrying a time step, and a
/// convergence table whose columns are mislabelled is worse than no table.
pub fn transient_table(levels: &[Level]) -> String {
    let mut text =
        String::from("\n  elements       h          L2 err     rate      H1 err     rate     steps      min dt\n");
    for (index, level) in levels.iter().enumerate() {
        let (l2_rate, h1_rate) = if index == 0 {
            (f64::NAN, f64::NAN)
        } else {
            let previous = &levels[index - 1];
            let ratio = (previous.h / level.h).ln();
            (
                (previous.l2 / level.l2).ln() / ratio,
                (previous.h1 / level.h1).ln() / ratio,
            )
        };
        text.push_str(&format!(
            "  {:8}  {:9.5}  {:11.4e}  {:6.2}  {:11.4e}  {:6.2}  {:7}  {:9.2e}\n",
            level.elements,
            level.h,
            level.l2,
            l2_rate,
            level.h1,
            h1_rate,
            level.iterations,
            level.relative_residual
        ));
    }
    text
}

/// A readable convergence table, printed in an assertion message so a failure
/// says *what* the order became rather than only that it was wrong.
pub fn table(levels: &[Level]) -> String {
    let mut text =
        String::from("\n  elements       h          L2 err     rate      H1 err     rate     iters    rel res\n");
    for (index, level) in levels.iter().enumerate() {
        let (l2_rate, h1_rate) = if index == 0 {
            (f64::NAN, f64::NAN)
        } else {
            let previous = &levels[index - 1];
            let ratio = (previous.h / level.h).ln();
            (
                (previous.l2 / level.l2).ln() / ratio,
                (previous.h1 / level.h1).ln() / ratio,
            )
        };
        text.push_str(&format!(
            "  {:8}  {:9.5}  {:11.4e}  {:6.2}  {:11.4e}  {:6.2}  {:7}  {:9.2e}\n",
            level.elements,
            level.h,
            level.l2,
            l2_rate,
            level.h1,
            h1_rate,
            level.iterations,
            level.relative_residual
        ));
    }
    text
}
