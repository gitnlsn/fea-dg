//! The orthonormal modal basis on the reference triangle.
//!
//! On the unit right triangle `That`, the Dubiner basis is
//!
//! ```text
//! phi_ij(r, s) = sqrt(8) * P_i^{(0,0)}(a) * (1 - b)^i * P_j^{(2i+1, 0)}(b)
//! ```
//!
//! in the collapsed coordinates `a = 2r/(1-s) - 1`, `b = 2s - 1`, where both
//! `P`s are the orthonormal Jacobi polynomials from [`super::jacobi`]. It
//! satisfies
//!
//! ```text
//! int_That phi_m phi_n dr ds = delta_mn
//! ```
//!
//! which is the property the entire solver is built on: on an affine element the
//! mass matrix is then `detJ * I`, so inverting it is a scalar divide and no
//! linear algebra library is needed anywhere in this crate.
//!
//! The `sqrt(8)` is not folded in from a reference. It follows from the same
//! collapse Jacobian the quadrature uses: the `a` integral is unity by
//! orthonormality, and the `b` integral contributes `(1/8) * 4^-i` once the
//! `(1-b)^i` factors are absorbed into the `(2i+1, 0)` weight -- so the
//! normalising constant is `sqrt(8 * 4^i) = sqrt(8) * 2^i`, and the `2^i`
//! cancels against writing `((1-b)/2)^i` as `(1-b)^i`.
//!
//! ## The gradient singularity
//!
//! `da/dr = 4/(1-b)` blows up at the collapsed vertex, and a naive chain rule
//! inherits it. It is removable, not real. Differentiating,
//!
//! ```text
//! dphi/dr = 4 sqrt(8) * P_i'(a) * (1-b)^{i-1} * P_j(b)
//! dphi/ds = (1+a)/2 * dphi/dr
//!         + 2 sqrt(8) * P_i(a) * [ (1-b)^i P_j'(b) - i (1-b)^{i-1} P_j(b) ]
//! ```
//!
//! Every occurrence of the negative power is multiplied by either `P_i'` or `i`,
//! both of which vanish at `i = 0` -- the only case where the power is negative.
//! Branching on `i == 0` therefore removes the singularity exactly, with no
//! tolerance and no special-cased quadrature point.
//!
//! ## Mode ordering
//!
//! Modes are ordered by total degree first, then by `i`:
//! `(0,0), (0,1), (1,0), (0,2), (1,1), (2,0), ...`. This makes the degree-`q`
//! basis a *prefix* of the degree-`p` basis for every `q < p`, so a coefficient
//! vector can be truncated to a lower order by dropping its tail. Nothing here
//! depends on that yet; it costs nothing and p-adaptivity would need it.

use crate::reference::jacobi::{jacobi_all, jacobi_derivative};

/// The orthonormal modal basis of a given polynomial degree.
#[derive(Debug, Clone)]
pub struct Dubiner {
    degree: usize,
    /// Tensor indices `(i, j)` with `i + j <= degree`, in canonical order.
    modes: Vec<(usize, usize)>,
}

/// Number of modes of a degree-`p` basis on a triangle: `(p+1)(p+2)/2`.
pub fn mode_count(degree: usize) -> usize {
    (degree + 1) * (degree + 2) / 2
}

/// Below this distance from the collapsed vertex, `a` is undefined -- `r` and
/// `1 - s` both vanish and their ratio has no limit independent of the direction
/// of approach. Evaluation there returns the value along `r = 0`.
///
/// No quadrature point in this crate is affected: the volume rule is strictly
/// interior, and both edge rules touching the vertex place their points strictly
/// between endpoints. The guard exists so that evaluating the basis at a mesh
/// vertex for output or debugging returns a finite number instead of a NaN.
const COLLAPSE_TOLERANCE: f64 = 1e-14;

impl Dubiner {
    pub fn new(degree: usize) -> Self {
        let mut modes = Vec::with_capacity(mode_count(degree));
        for total in 0..=degree {
            for i in 0..=total {
                modes.push((i, total - i));
            }
        }
        Dubiner { degree, modes }
    }

    pub fn degree(&self) -> usize {
        self.degree
    }

    pub fn len(&self) -> usize {
        self.modes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modes.is_empty()
    }

    /// The `(i, j)` tensor index of each mode, in the order every other method
    /// here writes its output.
    pub fn modes(&self) -> &[(usize, usize)] {
        &self.modes
    }

    /// All basis functions at `(r, s)`, written into `out`.
    ///
    /// # Panics
    /// If `out.len() != self.len()`.
    pub fn evaluate(&self, r: f64, s: f64, out: &mut [f64]) {
        assert_eq!(out.len(), self.len(), "output slice must hold every mode");
        let (a, b) = collapse(r, s);

        let mut ladder_a = vec![0.0; self.degree + 1];
        jacobi_all(self.degree, 0.0, 0.0, a, &mut ladder_a);

        // The b-ladder's weight depends on i, so it is rebuilt per i rather than
        // once per point. Both loops are bounded by the degree, and this runs
        // only while building the reference tables.
        let mut ladder_b = vec![0.0; self.degree + 1];
        let mut current_i = usize::MAX;

        for (mode, &(i, j)) in self.modes.iter().enumerate() {
            if i != current_i {
                jacobi_all(self.degree - i, 2.0 * i as f64 + 1.0, 0.0, b, &mut ladder_b[..=self.degree - i]);
                current_i = i;
            }
            out[mode] = ROOT_EIGHT * ladder_a[i] * (1.0 - b).powi(i as i32) * ladder_b[j];
        }
    }

    /// Reference gradients `dphi/dr` and `dphi/ds` at `(r, s)`.
    ///
    /// # Panics
    /// If either output slice has the wrong length.
    pub fn gradient(&self, r: f64, s: f64, out_dr: &mut [f64], out_ds: &mut [f64]) {
        assert_eq!(out_dr.len(), self.len(), "dr slice must hold every mode");
        assert_eq!(out_ds.len(), self.len(), "ds slice must hold every mode");
        let (a, b) = collapse(r, s);

        let mut ladder_a = vec![0.0; self.degree + 1];
        jacobi_all(self.degree, 0.0, 0.0, a, &mut ladder_a);

        let mut ladder_b = vec![0.0; self.degree + 1];
        let mut current_i = usize::MAX;

        for (mode, &(i, j)) in self.modes.iter().enumerate() {
            if i != current_i {
                jacobi_all(self.degree - i, 2.0 * i as f64 + 1.0, 0.0, b, &mut ladder_b[..=self.degree - i]);
                current_i = i;
            }

            let alpha = 2.0 * i as f64 + 1.0;
            let derivative_a = jacobi_derivative(i, 0.0, 0.0, a);
            let derivative_b = jacobi_derivative(j, alpha, 0.0, b);

            // (1-b)^{i-1} appears only where it is multiplied by P_i' or by i,
            // and both vanish at i = 0 -- the sole case where the power is
            // negative. Branching removes the singularity exactly.
            let (lowered, i_times_lowered) = if i == 0 {
                (0.0, 0.0)
            } else {
                let lowered = (1.0 - b).powi(i as i32 - 1);
                (lowered, i as f64 * lowered)
            };

            let dr = 4.0 * ROOT_EIGHT * derivative_a * lowered * ladder_b[j];
            let ds = (1.0 + a) / 2.0 * dr
                + 2.0
                    * ROOT_EIGHT
                    * ladder_a[i]
                    * ((1.0 - b).powi(i as i32) * derivative_b - i_times_lowered * ladder_b[j]);

            out_dr[mode] = dr;
            out_ds[mode] = ds;
        }
    }
}

/// `sqrt(8)`, the normalising constant derived in the module preamble.
const ROOT_EIGHT: f64 = 2.0 * std::f64::consts::SQRT_2;

/// Cartesian `(r, s)` on the reference triangle to collapsed `(a, b)`.
fn collapse(r: f64, s: f64) -> (f64, f64) {
    let height = 1.0 - s;
    let a = if height.abs() < COLLAPSE_TOLERANCE {
        -1.0
    } else {
        2.0 * r / height - 1.0
    };
    (a, 2.0 * s - 1.0)
}

#[cfg(test)]
mod orthonormality {
    use super::*;
    use crate::reference::quadrature::triangle;

    /// The defining property, and the assumption every later module makes when
    /// it divides by `detJ` instead of solving a mass system.
    #[test]
    fn the_reference_mass_matrix_is_the_identity() {
        for degree in 0..=5 {
            let basis = Dubiner::new(degree);
            let rule = triangle(2 * degree + 2);

            let mut values = vec![0.0; basis.len()];
            let mut mass = vec![0.0; basis.len() * basis.len()];

            for (&[r, s], &weight) in rule.points.iter().zip(&rule.weights) {
                basis.evaluate(r, s, &mut values);
                for m in 0..basis.len() {
                    for n in 0..basis.len() {
                        mass[m * basis.len() + n] += weight * values[m] * values[n];
                    }
                }
            }

            for m in 0..basis.len() {
                for n in 0..basis.len() {
                    let expected = if m == n { 1.0 } else { 0.0 };
                    let entry = mass[m * basis.len() + n];
                    assert!(
                        (entry - expected).abs() < 1e-12,
                        "p = {degree}: M[{m}][{n}] = {entry}, expected {expected}"
                    );
                }
            }
        }
    }

    /// The constant mode must be `sqrt(2)`, since the triangle has area `1/2`
    /// and the mode has unit norm. An independent anchor on the normalising
    /// constant, which the mass-matrix test alone would not localise.
    #[test]
    fn the_first_mode_is_the_normalised_constant() {
        let basis = Dubiner::new(3);
        let mut values = vec![0.0; basis.len()];
        for &[r, s] in &[[0.1, 0.2], [0.5, 0.25], [0.05, 0.9], [1.0 / 3.0, 1.0 / 3.0]] {
            basis.evaluate(r, s, &mut values);
            assert!(
                (values[0] - std::f64::consts::SQRT_2).abs() < 1e-14,
                "phi_0({r}, {s}) = {}",
                values[0]
            );
        }
    }

    #[test]
    fn the_mode_count_follows_the_triangular_number() {
        for degree in 0..=8 {
            assert_eq!(Dubiner::new(degree).len(), mode_count(degree));
            assert_eq!(mode_count(degree), (degree + 1) * (degree + 2) / 2);
        }
    }

    /// Ordering by total degree makes a lower-order basis a prefix of a
    /// higher-order one. Asserted because later p-adaptivity would silently
    /// depend on it.
    #[test]
    fn a_lower_degree_basis_is_a_prefix_of_a_higher_one() {
        let high = Dubiner::new(6);
        for degree in 0..=6 {
            let low = Dubiner::new(degree);
            assert_eq!(low.modes(), &high.modes()[..low.len()]);
        }
    }
}

#[cfg(test)]
mod completeness {
    use super::*;
    use crate::reference::quadrature::triangle;

    /// A degree-`p` basis must span every polynomial of degree at most `p`.
    /// Projecting a monomial and reconstructing it recovers it exactly, which
    /// tests orthonormality and completeness together -- an orthonormal set that
    /// missed a direction would pass the mass-matrix test and fail this one.
    #[test]
    fn projecting_and_reconstructing_a_monomial_recovers_it_exactly() {
        for degree in 1..=5 {
            let basis = Dubiner::new(degree);
            let rule = triangle(2 * degree + 2);
            let mut values = vec![0.0; basis.len()];

            for m in 0..=degree as i32 {
                for k in 0..=(degree as i32 - m) {
                    let mut coefficients = vec![0.0; basis.len()];
                    for (&[r, s], &weight) in rule.points.iter().zip(&rule.weights) {
                        basis.evaluate(r, s, &mut values);
                        let monomial = r.powi(m) * s.powi(k);
                        for mode in 0..basis.len() {
                            coefficients[mode] += weight * monomial * values[mode];
                        }
                    }

                    for &[r, s] in &[[0.17, 0.23], [0.6, 0.1], [0.05, 0.8], [0.3, 0.3]] {
                        basis.evaluate(r, s, &mut values);
                        let reconstructed: f64 = coefficients
                            .iter()
                            .zip(&values)
                            .map(|(c, v)| c * v)
                            .sum();
                        let exact = r.powi(m) * s.powi(k);
                        assert!(
                            (reconstructed - exact).abs() < 1e-13,
                            "p = {degree}, r^{m} s^{k} at ({r}, {s}): {reconstructed} vs {exact}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod gradients {
    use super::*;

    #[test]
    fn reference_gradients_match_central_differences() {
        let step = 1e-6;
        for degree in 0..=5 {
            let basis = Dubiner::new(degree);
            let mut analytic_dr = vec![0.0; basis.len()];
            let mut analytic_ds = vec![0.0; basis.len()];
            let mut plus = vec![0.0; basis.len()];
            let mut minus = vec![0.0; basis.len()];

            // Kept well clear of the collapsed vertex, where the differencing
            // stencil itself -- not the gradient -- would lose meaning.
            for &[r, s] in &[[0.2, 0.3], [0.5, 0.2], [0.1, 0.6], [0.3, 0.3], [0.05, 0.15]] {
                basis.gradient(r, s, &mut analytic_dr, &mut analytic_ds);

                basis.evaluate(r + step, s, &mut plus);
                basis.evaluate(r - step, s, &mut minus);
                for mode in 0..basis.len() {
                    let numeric = (plus[mode] - minus[mode]) / (2.0 * step);
                    assert!(
                        (analytic_dr[mode] - numeric).abs() < 1e-5 * (1.0 + numeric.abs()),
                        "p = {degree} mode {mode} at ({r}, {s}): dr {} vs {numeric}",
                        analytic_dr[mode]
                    );
                }

                basis.evaluate(r, s + step, &mut plus);
                basis.evaluate(r, s - step, &mut minus);
                for mode in 0..basis.len() {
                    let numeric = (plus[mode] - minus[mode]) / (2.0 * step);
                    assert!(
                        (analytic_ds[mode] - numeric).abs() < 1e-5 * (1.0 + numeric.abs()),
                        "p = {degree} mode {mode} at ({r}, {s}): ds {} vs {numeric}",
                        analytic_ds[mode]
                    );
                }
            }
        }
    }

    /// The constant mode has zero gradient, and the two linear modes have
    /// constant ones. Central differences would not catch a gradient that was
    /// systematically scaled, since it scales the difference quotient too --
    /// this pins the absolute values.
    #[test]
    fn the_constant_mode_has_no_gradient_and_linear_modes_have_constant_ones() {
        let basis = Dubiner::new(2);
        let mut dr = vec![0.0; basis.len()];
        let mut ds = vec![0.0; basis.len()];

        let mut linear_dr = None;
        let mut linear_ds = None;

        for &[r, s] in &[[0.2, 0.3], [0.6, 0.1], [0.1, 0.7]] {
            basis.gradient(r, s, &mut dr, &mut ds);
            assert!(dr[0].abs() < 1e-14 && ds[0].abs() < 1e-14);

            let observed = ([dr[1], dr[2]], [ds[1], ds[2]]);
            match (linear_dr, linear_ds) {
                (None, None) => {
                    linear_dr = Some(observed.0);
                    linear_ds = Some(observed.1);
                }
                (Some(first_dr), Some(first_ds)) => {
                    for mode in 0..2 {
                        assert!((observed.0[mode] - first_dr[mode]).abs() < 1e-13);
                        assert!((observed.1[mode] - first_ds[mode]).abs() < 1e-13);
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    /// Gradients stay finite arbitrarily close to the collapsed vertex, which is
    /// the whole point of removing the `1/(1-b)` algebraically rather than
    /// clamping it.
    #[test]
    fn gradients_stay_finite_approaching_the_collapsed_vertex() {
        let basis = Dubiner::new(4);
        let mut dr = vec![0.0; basis.len()];
        let mut ds = vec![0.0; basis.len()];

        for exponent in 1..=15 {
            let s = 1.0 - 10f64.powi(-exponent);
            basis.gradient(0.0, s, &mut dr, &mut ds);
            assert!(
                dr.iter().chain(ds.iter()).all(|value| value.is_finite()),
                "non-finite gradient at s = {s}"
            );
        }
    }
}
