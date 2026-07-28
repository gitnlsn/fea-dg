//! Slope limiting: keeping a high-order reconstruction from inventing extrema.
//!
//! A degree-`p` polynomial fitted to data with a steep front overshoots it, and
//! the overshoot does not go away with refinement -- it is Gibbs' phenomenon, and
//! on a nonlinear system it is not merely ugly. An overshoot in density or
//! pressure can take either below zero, at which point the sound speed is the
//! square root of a negative number and the entire field becomes `NaN` on the
//! next step.
//!
//! The limiter's job is to detect an element whose reconstruction leaves the
//! range its neighbours suggest, and pull it back.
//!
//! ## What it does
//!
//! For each element and each variable:
//!
//! 1. Take the cell average, which on an orthonormal modal basis is the constant
//!    mode alone -- every other mode integrates to zero over the element.
//! 2. Bracket it by the smallest and largest cell average over the element and
//!    every element sharing a **vertex** with it.
//! 3. Find the largest factor `phi` in `[0, 1]` such that scaling *every mode
//!    above the constant one* by `phi` keeps the reconstruction inside that
//!    bracket at all three corners.
//! 4. Scale by it.
//!
//! The extremes of the reconstruction are sought at the corners because a linear
//! polynomial over a triangle attains its extremes there. For `p > 1` that is no
//! longer the whole story, and this limiter is correspondingly not a bound on a
//! `p > 1` reconstruction -- it is a bound on where it *starts* to misbehave,
//! which is what it is for. Where a genuine bound is needed --- density and
//! pressure staying positive -- there is a separate, stricter pass.
//!
//! ## Why the stencil is vertex neighbours and not face neighbours
//!
//! The obvious stencil is the three elements across the faces, and on triangles
//! it is too narrow to be usable: it clips linear fields. A limiter that clips a
//! linear field is not a limiter, it is a first-order scheme, because the
//! reconstruction it leaves behind is flat everywhere.
//!
//! The reason is geometric. The bracket is built from cell averages, which for a
//! linear field are its values at the centroids, and the test is applied at the
//! corners. So the limiter leaves a linear field alone exactly when each corner
//! lies inside the convex hull of the surrounding centroids. Across faces there
//! are only three centroids and a corner routinely falls outside their hull --
//! worst on a boundary element, which has two neighbours or one, where the hull
//! is a segment or a point and *every* non-constant field is clipped to nothing.
//!
//! Taking every element around a vertex puts that vertex inside the ring of
//! centroids surrounding it, which is what makes the containment hold. It still
//! fails on a boundary vertex, where the ring is open and the vertex sits on its
//! edge, so some clipping there is inherent to a limiter of this kind rather
//! than a defect in this one.
//!
//! ## Why it is conservative, exactly
//!
//! Only modes above the constant one are touched, and those integrate to zero
//! over the element. So the element's mass is the constant mode's alone and no
//! choice of `phi` can move it. That is exact, not approximate, and it does not
//! depend on `phi` being computed correctly -- a limiter with a bug in its
//! bracket is still conservative, which is why conservation is tested separately
//! from behaviour.
//!
//! ## The threshold, and what limiting costs
//!
//! Applied without qualification, this clips smooth extrema too: a smooth peak
//! sits above every neighbouring average by construction, so the limiter reads
//! it as an overshoot and flattens it. The result is a scheme that is
//! second-order accurate at best however high the degree, since a limited
//! element's reconstruction is at most linear.
//!
//! The standard remedy is a threshold below which nothing is limited. A smooth
//! solution's deviation from its cell average scales like `h^2` times its
//! curvature, while a discontinuity's does not shrink at all, so a threshold of
//! `m * h^2` separates the two in the limit for any positive `m`. Choosing `m`
//! trades oscillation against smearing and is a property of the problem, not of
//! the scheme; `m = 0` limits everywhere and is the safe, dissipative choice.
//!
//! **Convergence benchmarks run with no limiter at all**, because the rate they
//! measure is the unlimited scheme's. A table produced with limiting on caps
//! near 2 whatever the degree, and that is the limiter working, not a fault.

use crate::equation::euler::Euler;
use crate::mesh::dg_mesh::DgMesh;
use crate::reference::element::ReferenceElement;
use crate::solver::gradient::{solution_index, trace};

/// A slope limiter bound to one mesh and basis.
///
/// Holds the neighbour table and the per-element thresholds, both of which
/// depend only on the mesh, so a run builds them once rather than once per
/// Runge-Kutta stage.
pub struct SlopeLimiter<'a, const N: usize> {
    reference: &'a ReferenceElement,
    /// Every element sharing a vertex with each element, itself excluded.
    /// Typically around a dozen; fewer at a boundary.
    neighbours: Vec<Vec<u32>>,
    /// `m * h^2` per element; nothing below this is limited.
    thresholds: Vec<f64>,
    /// The value of the constant mode. `average = coefficient * this`.
    constant_mode: f64,
    /// Cell averages, rebuilt on each application. A field rather than a local
    /// because this runs three times per step for the whole run.
    averages: Vec<f64>,
}

impl<'a, const N: usize> SlopeLimiter<'a, N> {
    /// Builds the limiter for a mesh, with TVB constant `m`.
    ///
    /// `m = 0` limits wherever the reconstruction leaves its neighbours' range,
    /// which is the choice that cannot be too permissive. A positive `m` leaves
    /// smooth extrema alone at the cost of tolerating an overshoot of that size.
    ///
    /// # Panics
    /// If `m` is negative or not finite.
    pub fn new(mesh: &DgMesh, reference: &'a ReferenceElement, m: f64) -> Self {
        assert!(
            m >= 0.0 && m.is_finite(),
            "the TVB constant must be finite and non-negative, got {m}"
        );

        let mut incident: Vec<Vec<u32>> = vec![Vec::new(); mesh.n_vertices()];
        for (element, corners) in mesh.elements().iter().enumerate() {
            for &corner in corners {
                incident[corner as usize].push(element as u32);
            }
        }

        let neighbours: Vec<Vec<u32>> = (0..mesh.n_elements())
            .map(|element| {
                let mut ring = Vec::with_capacity(12);
                for &corner in &mesh.elements()[element] {
                    for &other in &incident[corner as usize] {
                        if other as usize != element {
                            ring.push(other);
                        }
                    }
                }
                // Sorted and deduplicated rather than gathered through a set:
                // an element appears once per shared vertex, and a hashed
                // container on a decision path is what this workspace forbids
                // for the sake of run-to-run reproducibility.
                ring.sort_unstable();
                ring.dedup();
                ring
            })
            .collect();

        let thresholds = (0..mesh.n_elements())
            .map(|element| m * mesh.element_diameter(element).powi(2))
            .collect();

        // Read the constant mode's value off the table rather than writing the
        // normalisation down. It is `sqrt(2)`, because the basis is orthonormal
        // against a reference triangle of area one half -- and a limiter that
        // hardcoded `1.0` would under-bracket every element by 41% and clip a
        // solution that was never overshooting.
        let constant_mode = reference.vertex_basis(0)[0];

        SlopeLimiter {
            reference,
            neighbours,
            thresholds,
            constant_mode,
            averages: vec![0.0; mesh.n_elements() * N],
        }
    }

    /// The cell average of variable `variable` on `element`, from the last
    /// application.
    pub fn average(&self, element: usize, variable: usize) -> f64 {
        self.averages[element * N + variable]
    }

    /// Limits a coefficient vector in place.
    pub fn apply(&mut self, coefficients: &mut [f64]) {
        let n_modes = self.reference.n_modes();
        let n_elements = self.averages.len() / N;
        debug_assert_eq!(coefficients.len(), n_elements * n_modes * N);

        // A degree-zero space has nothing above the constant mode to scale, so
        // it is already its own cell average everywhere and limiting is a no-op.
        if n_modes < 2 {
            return;
        }

        for element in 0..n_elements {
            for variable in 0..N {
                let index = solution_index::<N>(n_modes, element, 0, variable);
                self.averages[element * N + variable] =
                    coefficients[index] * self.constant_mode;
            }
        }

        for element in 0..n_elements {
            for variable in 0..N {
                let factor = self.factor(coefficients, n_modes, element, variable);
                if factor < 1.0 {
                    for mode in 1..n_modes {
                        coefficients[solution_index::<N>(n_modes, element, mode, variable)] *=
                            factor;
                    }
                }
            }
        }
    }

    /// The largest `phi` in `[0, 1]` keeping this element's reconstruction of
    /// this variable inside its neighbours' range at every corner.
    fn factor(
        &self,
        coefficients: &[f64],
        n_modes: usize,
        element: usize,
        variable: usize,
    ) -> f64 {
        let average = self.averages[element * N + variable];

        let (mut lowest, mut highest) = (average, average);
        for &neighbour in &self.neighbours[element] {
            let other = self.averages[neighbour as usize * N + variable];
            lowest = lowest.min(other);
            highest = highest.max(other);
        }

        let threshold = self.thresholds[element];
        let mut factor = 1.0f64;

        for corner in 0..3 {
            let basis = self.reference.vertex_basis(corner);
            let mut value = 0.0;
            for mode in 0..n_modes {
                value += basis[mode]
                    * coefficients[solution_index::<N>(n_modes, element, mode, variable)];
            }

            let deviation = value - average;
            // A deviation the threshold tolerates is read as curvature rather
            // than as an overshoot, and left alone.
            if deviation.abs() <= threshold {
                continue;
            }

            let allowed = if deviation > 0.0 {
                highest - average
            } else {
                lowest - average
            };
            // `allowed` and `deviation` share a sign, so the ratio is
            // non-negative; it is zero when this element already sits at the
            // extreme of its neighbourhood, which flattens it completely.
            factor = factor.min((allowed / deviation).clamp(0.0, 1.0));
        }

        factor
    }
}

/// The two quantities a gas-like system must keep positive.
///
/// Split in two because they behave differently under the scaling the limiter
/// does. Density is *linear* in the state, so scaling toward the cell average
/// moves it linearly and the factor that fixes it can be written down. Pressure
/// is not -- it is concave, being total energy minus a quadratic form over
/// density -- so its factor is found by bisection instead. Getting that
/// backwards produces a limiter that appears to work and lets pressure go
/// negative on the states that matter.
pub trait Positivity<const N: usize> {
    /// The linear positive quantity: density.
    fn density(&self, state: &[f64; N]) -> f64;
    /// The concave positive quantity: pressure.
    fn pressure(&self, state: &[f64; N]) -> f64;
}

impl Positivity<4> for crate::equation::euler::Euler {
    fn density(&self, state: &[f64; 4]) -> f64 {
        state[0]
    }

    fn pressure(&self, state: &[f64; 4]) -> f64 {
        Euler::pressure(self, state)
    }
}

/// Keeps density and pressure positive at every point where a flux is
/// evaluated.
///
/// This is not a refinement of the slope limiter, it is a different guarantee.
/// The slope limiter suppresses oscillation, which is a matter of taste and of
/// picture quality; this one keeps the solver's arithmetic defined. A negative
/// pressure makes the sound speed the square root of a negative number, and one
/// `NaN` reaches the whole field within a few steps -- so on a strong blast the
/// choice is not between a nicer answer and a rougher one, it is between an
/// answer and none.
///
/// ## The construction
///
/// Scaling every mode above the constant one by `theta` slides the whole
/// reconstruction toward the cell average, and at `theta = 0` it *is* the cell
/// average. So provided the average itself is admissible -- which it is, because
/// the scheme is conservative and a convex combination of admissible states is
/// admissible -- there is always some `theta` that works, and the limiter takes
/// the largest one.
///
/// Density first, then pressure, because the pressure at a point depends on the
/// density there and fixing the density afterwards would undo the pressure fix.
///
/// ## The floor is relative, and it has to be
///
/// An absolute floor -- "pressure must exceed `1e-13`" -- is unusable, because
/// pressure is not measured, it is *reconstructed* as `E` minus the kinetic
/// energy, and that is a cancellation. Its round-off is roughly machine epsilon
/// times `E`, so on a blast at a pressure of a thousand, where `E` is a few
/// thousand, the noise in the pressure is around `2e-13` -- larger than the
/// floor it was being asked to clear. The limiter then chases a target it cannot
/// hit, and reports a state it has just made admissible as inadmissible.
///
/// So the floor is a fraction of the element's own mean: `rel * rho_bar` and
/// `rel * p_bar`. That scales with the problem, sits far above the cancellation
/// noise at any scale, and is a physically negligible clip -- a millionth of a
/// millionth of the local mean.
pub struct PositivityLimiter<'a, const N: usize> {
    reference: &'a ReferenceElement,
    constant_mode: f64,
    relative_floor: f64,
    /// Elements whose *average* was already inadmissible on the last
    /// application. Nothing can be done for those -- the scheme has failed
    /// before the limiter is reached -- so they are counted and reported rather
    /// than silently passed over.
    unrecoverable: usize,
}

/// Default fraction of an element's mean below which density and pressure are
/// not allowed to fall.
///
/// Chosen to sit well above the round-off of the pressure reconstruction, which
/// is around `eps * E / p` relative and reaches `1e-14` or so at high Mach
/// number, while remaining a clip no picture could show.
pub const DEFAULT_RELATIVE_FLOOR: f64 = 1e-10;

impl<'a, const N: usize> PositivityLimiter<'a, N> {
    /// The limiter at [`DEFAULT_RELATIVE_FLOOR`].
    pub fn new(reference: &'a ReferenceElement) -> Self {
        Self::with_relative_floor(reference, DEFAULT_RELATIVE_FLOOR)
    }

    /// # Panics
    /// If `relative_floor` is not in `(0, 1)`. At 1 the floor is the mean
    /// itself, which admits only a constant state.
    pub fn with_relative_floor(reference: &'a ReferenceElement, relative_floor: f64) -> Self {
        assert!(
            relative_floor > 0.0 && relative_floor < 1.0,
            "the positivity floor is a fraction of the cell mean and must lie in (0, 1), \
             got {relative_floor}"
        );
        PositivityLimiter {
            reference,
            constant_mode: reference.vertex_basis(0)[0],
            relative_floor,
            unrecoverable: 0,
        }
    }

    /// Elements whose cell average was itself inadmissible on the last
    /// application. A non-zero count means the run is already lost.
    pub fn unrecoverable(&self) -> usize {
        self.unrecoverable
    }

    /// The points a flux is evaluated at, which are the points that have to be
    /// admissible: the volume rule, and both endpoints' rules on all three
    /// edges.
    fn test_bases(&self) -> impl Iterator<Item = &[f64]> {
        (0..self.reference.n_volume_points())
            .map(move |point| self.reference.volume_basis(point))
            .chain((0..3).flat_map(move |edge| {
                (0..self.reference.n_face_points())
                    .map(move |point| self.reference.face_basis(edge, point))
            }))
    }

    pub fn apply<P: Positivity<N>>(&mut self, coefficients: &mut [f64], physics: &P) {
        let n_modes = self.reference.n_modes();
        if n_modes < 2 {
            return;
        }
        let n_elements = coefficients.len() / (n_modes * N);
        self.unrecoverable = 0;

        for element in 0..n_elements {
            let mut average = [0.0; N];
            for (variable, component) in average.iter_mut().enumerate() {
                *component = coefficients
                    [solution_index::<N>(n_modes, element, 0, variable)]
                    * self.constant_mode;
            }

            let mean_density = physics.density(&average);
            let mean_pressure = physics.pressure(&average);
            if !(mean_density > 0.0) || !(mean_pressure > 0.0) {
                self.unrecoverable += 1;
                continue;
            }

            let floors = Floors {
                density: self.relative_floor * mean_density,
                pressure: self.relative_floor * mean_pressure,
            };

            let density =
                self.density_factor(coefficients, n_modes, element, &average, physics, &floors);
            if density < 1.0 {
                scale_modes::<N>(coefficients, n_modes, element, density);
            }

            let pressure =
                self.pressure_factor(coefficients, n_modes, element, &average, physics, &floors);
            if pressure < 1.0 {
                scale_modes::<N>(coefficients, n_modes, element, pressure);
            }
        }
    }

    /// Density is linear in the state, so the factor is exact: the point where
    /// the segment from the average to the reconstruction crosses the floor.
    fn density_factor<P: Positivity<N>>(
        &self,
        coefficients: &[f64],
        n_modes: usize,
        element: usize,
        average: &[f64; N],
        physics: &P,
        floors: &Floors,
    ) -> f64 {
        let mean = physics.density(average);
        let mut factor = 1.0f64;

        for basis in self.test_bases() {
            let state = trace::<N>(coefficients, n_modes, element, basis);
            let here = physics.density(&state);
            if here < floors.density {
                factor = factor.min(((mean - floors.density) / (mean - here)).clamp(0.0, 1.0));
            }
        }
        factor
    }

    /// Pressure is concave in the state, not linear, so the crossing is found by
    /// bisection rather than written down. Concavity is what makes bisection
    /// valid: the admissible set of `theta` is an interval containing zero, so
    /// there is exactly one crossing to find.
    fn pressure_factor<P: Positivity<N>>(
        &self,
        coefficients: &[f64],
        n_modes: usize,
        element: usize,
        average: &[f64; N],
        physics: &P,
        floors: &Floors,
    ) -> f64 {
        let mut factor = 1.0f64;

        for basis in self.test_bases() {
            let state = trace::<N>(coefficients, n_modes, element, basis);
            if physics.pressure(&state) >= floors.pressure {
                continue;
            }

            // theta = 0 is the average, which is admissible; theta = 1 is this
            // point, which is not. Fifty halvings put the answer within 1e-15.
            let (mut admissible, mut rejected) = (0.0f64, 1.0f64);
            for _ in 0..50 {
                let middle = 0.5 * (admissible + rejected);
                let mut blended = [0.0; N];
                for variable in 0..N {
                    blended[variable] =
                        average[variable] + middle * (state[variable] - average[variable]);
                }
                if physics.pressure(&blended) >= floors.pressure
                    && physics.density(&blended) >= floors.density
                {
                    admissible = middle;
                } else {
                    rejected = middle;
                }
            }
            factor = factor.min(admissible);
        }
        factor
    }
}

/// This element's absolute floors, derived once from its cell mean.
struct Floors {
    density: f64,
    pressure: f64,
}

/// Scales every mode above the constant one, which is what leaves the cell
/// average -- and so the conservation -- untouched.
#[inline]
fn scale_modes<const N: usize>(
    coefficients: &mut [f64],
    n_modes: usize,
    element: usize,
    factor: f64,
) {
    for mode in 1..n_modes {
        for variable in 0..N {
            coefficients[solution_index::<N>(n_modes, element, mode, variable)] *= factor;
        }
    }
}

#[cfg(test)]
mod limiting {
    use super::*;
    use crate::mesh::dg_mesh::structured_rectangle;
    use crate::solver::solution::Solution;

    /// The whole limiter rests on reading the cell average off the constant
    /// mode. Checked against an independent route to the same number -- the
    /// integral of the field over the element, divided by its area -- so a wrong
    /// normalisation cannot pass.
    #[test]
    fn the_cell_average_is_the_constant_mode_scaled_by_the_basis_value() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
        let reference = ReferenceElement::new(2);
        let field = |[x, y]: [f64; 2]| [1.0 + 2.0 * x - 0.5 * y + x * y];
        let solution = Solution::<1>::project(&mesh, &reference, field);

        let mut limiter = SlopeLimiter::<1>::new(&mesh, &reference, 0.0);
        // It is the square root of two, and stating that here is what makes the
        // test a pin rather than a tautology against the implementation.
        assert!((limiter.constant_mode - 2.0f64.sqrt()).abs() < 1e-15);

        let mut coefficients = solution.coefficients().to_vec();
        limiter.apply(&mut coefficients);

        for element in 0..mesh.n_elements() {
            // Independent: the integral of the field over the element, over the
            // element's area.
            let geometry = mesh.geometry(element);
            let area = geometry.det_jacobian / 2.0;
            let mut integral = 0.0;
            for point in 0..reference.n_volume_points() {
                let weight = reference.volume_weights()[point] * geometry.det_jacobian;
                integral += weight
                    * solution.evaluate_at_volume_point(element, &reference, point)[0];
            }

            let expected = integral / area;
            assert!(
                (limiter.average(element, 0) - expected).abs() < 1e-13,
                "element {element}: limiter says {}, integration says {expected}",
                limiter.average(element, 0)
            );
        }
    }

    /// The constant mode has to be constant, or reading the average off it means
    /// nothing. Checked at all three corners at every degree.
    #[test]
    fn the_first_mode_takes_the_same_value_at_every_corner() {
        for degree in 0..=4 {
            let reference = ReferenceElement::new(degree);
            let first = reference.vertex_basis(0)[0];
            for corner in 1..3 {
                assert!(
                    (reference.vertex_basis(corner)[0] - first).abs() < 1e-15,
                    "p = {degree}: mode 0 differs between corners"
                );
            }
        }
    }

    /// Conservation, exactly. Scaling only the modes above the constant one
    /// cannot move the element's mass, whatever the factor turns out to be, so
    /// this holds even when the bracket is wrong.
    #[test]
    fn limiting_leaves_every_cell_average_untouched() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let reference = ReferenceElement::new(3);
        // Steep enough that the limiter certainly engages somewhere.
        let field = |[x, _]: [f64; 2]| [if x < 0.5 { 1.0 } else { -1.0 }];
        let solution = Solution::<1>::project(&mesh, &reference, field);

        let before = solution.integral(&mesh, &reference)[0];
        let mut coefficients = solution.coefficients().to_vec();

        let mut limiter = SlopeLimiter::<1>::new(&mesh, &reference, 0.0);
        limiter.apply(&mut coefficients);

        let after = Solution::<1>::from_coefficients(
            mesh.n_elements(),
            reference.n_modes(),
            coefficients.clone(),
        )
        .integral(&mesh, &reference)[0];

        assert!(
            (after - before).abs() < 1e-14,
            "total mass moved from {before} to {after}"
        );

        // And elementwise, on the coefficient that carries it.
        let n_modes = reference.n_modes();
        for element in 0..mesh.n_elements() {
            let index = solution_index::<1>(n_modes, element, 0, 0);
            assert_eq!(
                coefficients[index],
                solution.coefficients()[index],
                "element {element}'s constant mode moved"
            );
        }
    }

    /// Linearity preservation, which is what makes this a limiter rather than a
    /// reversion to first order: a linear field lies inside its neighbours'
    /// range at every corner, so it must come back **bit for bit** unchanged. A
    /// limiter that quietly scaled by slightly less than one would pass any
    /// tolerance-based check while capping the scheme at first order.
    ///
    /// Asserted on elements whose whole vertex ring is present. On a boundary
    /// element the ring is open and a corner can lie outside the hull of the
    /// surrounding centroids, so clipping there is a property of this family of
    /// limiters rather than a fault -- see the module documentation.
    #[test]
    fn a_linear_field_is_preserved_exactly_on_interior_elements() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 6, 6);
        let reference = ReferenceElement::new(1);
        let n_modes = reference.n_modes();
        let solution =
            Solution::<1>::project(&mesh, &reference, |[x, y]| [2.0 * x + 3.0 * y]);

        let mut coefficients = solution.coefficients().to_vec();
        let mut limiter = SlopeLimiter::<1>::new(&mesh, &reference, 0.0);
        limiter.apply(&mut coefficients);

        let interior: Vec<usize> = interior_elements(&mesh);
        assert!(
            interior.len() > mesh.n_elements() / 3,
            "only {} of {} elements are interior; the test would prove little",
            interior.len(),
            mesh.n_elements()
        );

        for &element in &interior {
            for mode in 0..n_modes {
                let index = solution_index::<1>(n_modes, element, mode, 0);
                assert_eq!(
                    coefficients[index],
                    solution.coefficients()[index],
                    "element {element}, mode {mode}: a linear field was limited"
                );
            }
        }
    }

    /// A constant field must stay constant. Its modes above the first are at
    /// round-off, and with no threshold the limiter zeroes them -- the bracket
    /// is a single point, so any deviation at all is an overshoot. That is the
    /// limiter behaving correctly, and it is why the assertion is about the
    /// field being constant rather than about the coefficients being untouched.
    #[test]
    fn a_constant_field_stays_constant() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let reference = ReferenceElement::new(2);
        let solution = Solution::<1>::project(&mesh, &reference, |_| [7.25]);

        let mut coefficients = solution.coefficients().to_vec();
        SlopeLimiter::<1>::new(&mesh, &reference, 0.0).apply(&mut coefficients);

        let limited =
            Solution::<1>::from_coefficients(mesh.n_elements(), reference.n_modes(), coefficients);
        let error = limited.l2_error(&mesh, &reference, |_| [7.25]);
        assert!(error < 1e-14, "a constant field moved by {error}");
    }

    /// Elements every one of whose vertices is interior to the mesh.
    fn interior_elements(mesh: &crate::mesh::dg_mesh::DgMesh) -> Vec<usize> {
        let mut on_boundary = vec![false; mesh.n_vertices()];
        for &face in mesh.boundary_faces() {
            let face = &mesh.faces()[face];
            let corners = mesh.elements()[face.left as usize];
            let (from, to) = crate::mesh::faces::LOCAL_EDGES[face.left_edge as usize];
            on_boundary[corners[from] as usize] = true;
            on_boundary[corners[to] as usize] = true;
        }
        (0..mesh.n_elements())
            .filter(|&element| {
                mesh.elements()[element]
                    .iter()
                    .all(|&corner| !on_boundary[corner as usize])
            })
            .collect()
    }

    /// One element pushed well outside its neighbours' range is pulled back
    /// inside it.
    #[test]
    fn a_single_overshooting_cell_is_pulled_inside_its_neighbours_range() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let reference = ReferenceElement::new(1);
        let n_modes = reference.n_modes();

        // Flat everywhere, then a large slope injected into one element. Its
        // average is unchanged, so every neighbour still reads 1.0 and the
        // bracket is the single point 1.0 -- the reconstruction must come back
        // to flat.
        let mut solution = Solution::<1>::project(&mesh, &reference, |_| [1.0]);
        let target = 10;
        for mode in 1..n_modes {
            solution.coefficients_mut()[solution_index::<1>(n_modes, target, mode, 0)] = 5.0;
        }

        let mut coefficients = solution.coefficients().to_vec();
        SlopeLimiter::<1>::new(&mesh, &reference, 0.0).apply(&mut coefficients);

        for mode in 1..n_modes {
            let value = coefficients[solution_index::<1>(n_modes, target, mode, 0)];
            assert!(
                value.abs() < 1e-14,
                "mode {mode} survived limiting at {value}"
            );
        }
    }

    /// A boundary element brackets against the neighbours it has rather than
    /// being skipped. Skipping them would leave the inflow wall -- where a
    /// profile is injected and where oscillation starts -- unlimited.
    #[test]
    fn an_element_with_fewer_neighbours_is_still_limited() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let reference = ReferenceElement::new(1);
        let n_modes = reference.n_modes();
        let limiter = SlopeLimiter::<1>::new(&mesh, &reference, 0.0);

        let fullest = (0..mesh.n_elements())
            .map(|element| limiter.neighbours[element].len())
            .max()
            .expect("a non-empty mesh");
        let boundary = (0..mesh.n_elements())
            .find(|&element| limiter.neighbours[element].len() < fullest)
            .expect("a tiling has elements with a partial vertex ring");

        let mut solution = Solution::<1>::project(&mesh, &reference, |_| [2.0]);
        for mode in 1..n_modes {
            solution.coefficients_mut()[solution_index::<1>(n_modes, boundary, mode, 0)] = 4.0;
        }

        let mut coefficients = solution.coefficients().to_vec();
        SlopeLimiter::<1>::new(&mesh, &reference, 0.0).apply(&mut coefficients);

        for mode in 1..n_modes {
            let value = coefficients[solution_index::<1>(n_modes, boundary, mode, 0)];
            assert!(value.abs() < 1e-14, "boundary element went unlimited: {value}");
        }
    }

    /// A positive threshold leaves a smooth field alone. This is the test that
    /// fails first when the threshold is mis-scaled, and mis-scaling it is what
    /// silently caps the convergence rate at two.
    #[test]
    fn a_smooth_field_is_not_limited_once_the_threshold_admits_its_curvature() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 8, 8);
        let reference = ReferenceElement::new(2);
        // A smooth peak in the interior: every neighbour's average is below the
        // peak element's, so with no threshold it reads as an overshoot.
        let smooth = |[x, y]: [f64; 2]| {
            [((x - 0.5).powi(2) + (y - 0.5).powi(2) * -1.0).exp() * (x * 3.0).cos()]
        };
        let solution = Solution::<1>::project(&mesh, &reference, smooth);

        let unlimited = {
            let mut coefficients = solution.coefficients().to_vec();
            SlopeLimiter::<1>::new(&mesh, &reference, 0.0).apply(&mut coefficients);
            coefficients
        };
        assert_ne!(
            unlimited,
            solution.coefficients(),
            "with no threshold, a smooth peak should be clipped"
        );

        // Generous enough to admit this field's curvature everywhere.
        let mut coefficients = solution.coefficients().to_vec();
        SlopeLimiter::<1>::new(&mesh, &reference, 50.0).apply(&mut coefficients);
        assert_eq!(
            coefficients,
            solution.coefficients(),
            "the threshold did not spare a smooth field"
        );
    }

    /// Limiting twice must do no more than limiting once: the first pass leaves
    /// the reconstruction inside the bracket, and the averages the bracket is
    /// built from never move.
    #[test]
    fn limiting_is_idempotent() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 5, 5);
        let reference = ReferenceElement::new(2);
        let solution = Solution::<1>::project(&mesh, &reference, |[x, _]| {
            [if x < 0.5 { 1.0 } else { 0.0 }]
        });

        let mut once = solution.coefficients().to_vec();
        let mut limiter = SlopeLimiter::<1>::new(&mesh, &reference, 0.0);
        limiter.apply(&mut once);

        let mut twice = once.clone();
        limiter.apply(&mut twice);

        let worst = once
            .iter()
            .zip(&twice)
            .fold(0.0f64, |worst, (a, b)| worst.max((a - b).abs()));
        assert!(worst < 1e-15, "a second pass moved the field by {worst}");
    }

    /// Variables are limited independently, so a steep one does not flatten a
    /// smooth one sharing its element.
    #[test]
    fn variables_are_limited_independently() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let reference = ReferenceElement::new(1);
        let n_modes = reference.n_modes();

        // Variable 0 is linear and must survive; variable 1 is flat with an
        // injected slope on one element and must be flattened.
        let mut solution =
            Solution::<2>::project(&mesh, &reference, |[x, y]| [2.0 * x + 3.0 * y, 1.0]);
        let target = 10;
        for mode in 1..n_modes {
            solution.coefficients_mut()[solution_index::<2>(n_modes, target, mode, 1)] = 5.0;
        }

        let mut coefficients = solution.coefficients().to_vec();
        SlopeLimiter::<2>::new(&mesh, &reference, 0.0).apply(&mut coefficients);

        // Interior only, for the same reason as the linearity test: a boundary
        // element's vertex ring is open, so its linear reconstruction may
        // legitimately be clipped whatever the other variable is doing.
        for element in interior_elements(&mesh) {
            for mode in 0..n_modes {
                let index = solution_index::<2>(n_modes, element, mode, 0);
                assert_eq!(
                    coefficients[index],
                    solution.coefficients()[index],
                    "the linear variable was limited on element {element}"
                );
            }
        }
        for mode in 1..n_modes {
            let value = coefficients[solution_index::<2>(n_modes, target, mode, 1)];
            assert!(value.abs() < 1e-14, "the steep variable survived at {value}");
        }
    }

    #[test]
    #[should_panic(expected = "TVB constant must be finite and non-negative")]
    fn a_negative_threshold_is_rejected() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
        let reference = ReferenceElement::new(1);
        SlopeLimiter::<1>::new(&mesh, &reference, -1.0);
    }
}

#[cfg(test)]
mod positivity {
    use super::*;
    use crate::equation::euler::Primitive;
    use crate::mesh::dg_mesh::structured_rectangle;
    use crate::solver::solution::Solution;

    /// Deliberately looser than the default, so the assertions have room to
    /// distinguish "the limiter worked" from the round-off of the pressure
    /// reconstruction.
    const RELATIVE_FLOOR: f64 = 1e-8;

    /// The worst density and pressure over every point a flux is evaluated at,
    /// which is the set the limiter is required to make admissible.
    fn worst(
        limiter: &PositivityLimiter<'_, 4>,
        gas: &Euler,
        coefficients: &[f64],
        n_modes: usize,
        n_elements: usize,
    ) -> (f64, f64) {
        let (mut density, mut pressure) = (f64::INFINITY, f64::INFINITY);
        for element in 0..n_elements {
            for basis in limiter.test_bases() {
                let state = trace::<4>(coefficients, n_modes, element, basis);
                density = density.min(state[0]);
                pressure = pressure.min(gas.pressure(&state));
            }
        }
        (density, pressure)
    }

    /// A field already admissible everywhere must come back bit for bit. The
    /// positivity pass runs on every element of every stage, and one that
    /// scaled a healthy field even slightly would quietly damp the whole
    /// solution.
    #[test]
    fn an_admissible_field_is_left_alone() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let reference = ReferenceElement::new(2);
        let gas = Euler::air();

        let solution = Solution::<4>::project(&mesh, &reference, |[x, y]| {
            gas.conserved(&Primitive {
                density: 1.0 + 0.1 * x,
                velocity: [0.2 * y, -0.1 * x],
                pressure: 1.0 + 0.05 * y,
            })
        });

        let mut coefficients = solution.coefficients().to_vec();
        let mut limiter = PositivityLimiter::<4>::with_relative_floor(&reference, RELATIVE_FLOOR);
        limiter.apply(&mut coefficients, &gas);

        assert_eq!(coefficients, solution.coefficients());
        assert_eq!(limiter.unrecoverable(), 0);
    }

    /// A reconstruction driven to negative density is pulled back above the
    /// floor at every flux point -- and only by scaling, so its cell average is
    /// untouched.
    #[test]
    fn a_negative_density_is_pulled_back_above_the_floor() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
        let reference = ReferenceElement::new(2);
        let n_modes = reference.n_modes();
        let gas = Euler::air();

        let mut solution = Solution::<4>::project(&mesh, &reference, |_| {
            gas.conserved(&Primitive::at_rest(1.0, 1.0))
        });
        // A density slope far larger than the mean, so the reconstruction goes
        // well negative over part of every element.
        for element in 0..mesh.n_elements() {
            solution.coefficients_mut()[solution_index::<4>(n_modes, element, 1, 0)] = 20.0;
        }

        let mut coefficients = solution.coefficients().to_vec();
        let mut limiter = PositivityLimiter::<4>::with_relative_floor(&reference, RELATIVE_FLOOR);

        let (before, _) = worst(&limiter, &gas, &coefficients, n_modes, mesh.n_elements());
        assert!(before < 0.0, "the test state was meant to be inadmissible");

        limiter.apply(&mut coefficients, &gas);

        let (after, pressure) = worst(&limiter, &gas, &coefficients, n_modes, mesh.n_elements());
        assert!(after > 0.0, "density is still {after} after limiting");
        assert!(pressure > 0.0, "pressure is {pressure} after limiting");
        assert_eq!(limiter.unrecoverable(), 0);

        for element in 0..mesh.n_elements() {
            for variable in 0..4 {
                let index = solution_index::<4>(n_modes, element, 0, variable);
                assert_eq!(coefficients[index], solution.coefficients()[index]);
            }
        }
    }

    /// Pressure is the harder half: it is concave in the state rather than
    /// linear, so the factor cannot be written down and is bisected for. This
    /// drives the energy down until the pressure goes negative while leaving the
    /// density perfectly healthy, so only the second pass can save it.
    #[test]
    fn a_negative_pressure_is_pulled_back_above_the_floor() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
        let reference = ReferenceElement::new(2);
        let n_modes = reference.n_modes();
        let gas = Euler::air();

        let mut solution = Solution::<4>::project(&mesh, &reference, |_| {
            gas.conserved(&Primitive::at_rest(1.0, 1.0))
        });
        for element in 0..mesh.n_elements() {
            // Energy alone, so density stays exactly 1 everywhere.
            solution.coefficients_mut()[solution_index::<4>(n_modes, element, 1, 3)] = 15.0;
        }

        let mut coefficients = solution.coefficients().to_vec();
        let mut limiter = PositivityLimiter::<4>::with_relative_floor(&reference, RELATIVE_FLOOR);

        let (density_before, pressure_before) =
            worst(&limiter, &gas, &coefficients, n_modes, mesh.n_elements());
        assert!(density_before > 0.5, "density should not have been the problem");
        assert!(pressure_before < 0.0, "the test state was meant to be inadmissible");

        limiter.apply(&mut coefficients, &gas);

        let (_, pressure_after) = worst(&limiter, &gas, &coefficients, n_modes, mesh.n_elements());
        assert!(
            pressure_after > 0.0,
            "pressure is still {pressure_after} after limiting"
        );
    }

    /// Even at a pressure ratio of a thousand -- a strong blast, and the case
    /// the whole pass exists for -- the reconstruction comes back admissible.
    #[test]
    fn a_strong_blast_is_made_admissible_at_every_flux_point() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 6, 6);
        let reference = ReferenceElement::new(3);
        let n_modes = reference.n_modes();
        let gas = Euler::air();

        let solution = Solution::<4>::project(&mesh, &reference, |[x, y]| {
            let inside = (x - 0.5).hypot(y - 0.5) < 0.2;
            gas.conserved(&if inside {
                Primitive::at_rest(10.0, 1000.0)
            } else {
                Primitive::at_rest(1.0, 1.0)
            })
        });

        let mut coefficients = solution.coefficients().to_vec();
        let mut limiter = PositivityLimiter::<4>::with_relative_floor(&reference, RELATIVE_FLOOR);

        let (density_before, pressure_before) =
            worst(&limiter, &gas, &coefficients, n_modes, mesh.n_elements());
        assert!(
            density_before < 0.0 || pressure_before < 0.0,
            "projecting a 1000:1 jump at p = 3 was expected to overshoot into inadmissibility; \
             got density {density_before}, pressure {pressure_before}"
        );

        limiter.apply(&mut coefficients, &gas);

        let (density, pressure) = worst(&limiter, &gas, &coefficients, n_modes, mesh.n_elements());
        assert!(density > 0.0, "density {density}");
        assert!(pressure > 0.0, "pressure {pressure}");
        assert_eq!(limiter.unrecoverable(), 0);
    }

    /// If the cell *average* is inadmissible the limiter cannot help -- every
    /// blend of it with anything else is inadmissible too. That is a failure of
    /// the scheme upstream, and it is counted and reported rather than passed
    /// over silently, because the field it returns is not a solution.
    #[test]
    fn an_element_whose_average_is_already_inadmissible_is_counted() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 2, 2);
        let reference = ReferenceElement::new(1);
        let n_modes = reference.n_modes();
        let gas = Euler::air();

        let mut solution = Solution::<4>::project(&mesh, &reference, |_| {
            gas.conserved(&Primitive::at_rest(1.0, 1.0))
        });
        // Drive one element's mean density negative.
        solution.coefficients_mut()[solution_index::<4>(n_modes, 1, 0, 0)] = -5.0;

        let mut coefficients = solution.coefficients().to_vec();
        let mut limiter = PositivityLimiter::<4>::with_relative_floor(&reference, RELATIVE_FLOOR);
        limiter.apply(&mut coefficients, &gas);

        assert_eq!(limiter.unrecoverable(), 1);
    }

    #[test]
    #[should_panic(expected = "fraction of the cell mean")]
    fn a_zero_floor_is_rejected() {
        let reference = ReferenceElement::new(1);
        PositivityLimiter::<4>::with_relative_floor(&reference, 0.0);
    }

    /// The floor scales with the element's own mean, so the limiter behaves the
    /// same on a problem stated in pascals as on the same problem stated in
    /// bars. An absolute floor would be far too strict at one scale and, at the
    /// other, below the round-off of the pressure reconstruction itself.
    #[test]
    fn the_limiter_is_indifferent_to_the_scale_of_the_problem() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let reference = ReferenceElement::new(2);
        let n_modes = reference.n_modes();
        let gas = Euler::air();

        // The same problem at two scales five orders of magnitude apart. The
        // factor the limiter applies is dimensionless, so it must agree.
        let limited_at = |scale: f64| {
            let mut solution = Solution::<4>::project(&mesh, &reference, |_| {
                gas.conserved(&Primitive::at_rest(scale, scale))
            });
            for element in 0..mesh.n_elements() {
                solution.coefficients_mut()[solution_index::<4>(n_modes, element, 1, 0)] =
                    20.0 * scale;
            }
            let mut coefficients = solution.coefficients().to_vec();
            PositivityLimiter::<4>::new(&reference).apply(&mut coefficients, &gas);

            let index = solution_index::<4>(n_modes, 0, 1, 0);
            coefficients[index] / solution.coefficients()[index]
        };

        let small = limited_at(1.0);
        let large = limited_at(1e5);
        assert!(small < 1.0, "nothing was limited at unit scale");
        assert!(
            (small - large).abs() < 1e-9,
            "the same problem was limited by {small} at one scale and {large} at another"
        );
    }
}
