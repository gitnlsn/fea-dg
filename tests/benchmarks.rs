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
