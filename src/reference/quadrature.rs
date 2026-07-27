//! Quadrature on the reference triangle and its edges.
//!
//! The reference triangle is the unit right triangle
//!
//! ```text
//! That = { (r, s) : r >= 0, s >= 0, r + s <= 1 },   area 1/2
//! ```
//!
//! with vertices `V0 = (0,0)`, `V1 = (1,0)`, `V2 = (0,1)`.
//!
//! The volume rule is a **collapsed-coordinate tensor product**, not a symmetric
//! table. Mapping the square `[-1,1]^2` onto the triangle by
//!
//! ```text
//! r = (1 + a)(1 - b) / 4,     s = (1 + b) / 2
//! ```
//!
//! collapses the `a` edge at `b = 1` onto the vertex `V2`, and carries a
//! Jacobian of `(1 - b) / 8`. That `(1 - b)` is precisely the Gauss-Jacobi
//! weight with `alpha = 1, beta = 0`, so the map's singularity is absorbed into
//! the quadrature rather than evaluated: an `n`-point Gauss-Legendre rule in `a`
//! crossed with an `n`-point Gauss-Jacobi(1,0) rule in `b` is exact for every
//! polynomial of total degree `2n - 1` on the triangle.
//!
//! The alternative -- Dunavant or Xiao-Gimbutas tables -- means transcribing
//! hundreds of hard-coded constants, one table per degree, with no way to check
//! a typo other than the exactness test itself. The tensor rule is generated
//! from the recurrence at any order, costs `n^2` points instead of the table's
//! roughly `n^2/2`, and that difference never appears in a profile because the
//! reference tables are built once per solve.
//!
//! Edge rules carry no length factor. `ds = (L_physical / 2) dt` on a straight
//! edge, and `L_physical` belongs to the mesh, not to the reference element, so
//! what is stored here is the reference position of each point and the plain
//! Gauss-Legendre weights.

use crate::reference::jacobi::{gauss_jacobi, gauss_legendre};

/// A rule on the reference triangle. Weights sum to the triangle's area, `1/2`.
#[derive(Debug, Clone)]
pub struct TriangleRule {
    /// Points as `(r, s)`, strictly inside the triangle.
    pub points: Vec<[f64; 2]>,
    /// Weights, all positive, summing to `1/2`.
    pub weights: Vec<f64>,
}

/// A rule on the reference triangle's three edges.
///
/// One set of weights serves all three edges; only the positions differ. A
/// caller integrating over a physical edge multiplies by `length / 2`.
#[derive(Debug, Clone)]
pub struct EdgeRule {
    /// `points[e][q]` is the `(r, s)` position of point `q` on local edge `e`.
    pub points: [Vec<[f64; 2]>; 3],
    /// Gauss-Legendre weights on `[-1, 1]`, summing to `2`.
    pub weights: Vec<f64>,
}

impl TriangleRule {
    pub fn len(&self) -> usize {
        self.points.len()
    }

    pub fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

impl EdgeRule {
    /// Points per edge.
    pub fn len(&self) -> usize {
        self.weights.len()
    }

    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }
}

/// Points needed per direction to be exact for polynomials of total degree
/// `degree`.
///
/// A Gauss rule of `n` points is exact to `2n - 1`, so `n` is the smallest
/// integer with `2n - 1 >= degree`.
fn points_for(degree: usize) -> usize {
    degree / 2 + 1
}

/// A rule on the reference triangle, exact for polynomials of total degree
/// `degree`.
pub fn triangle(degree: usize) -> TriangleRule {
    let n = points_for(degree);
    let horizontal = gauss_legendre(n);
    // alpha = 1 absorbs the collapse Jacobian's (1 - b) factor exactly, so the
    // integrand this rule is handed is a plain polynomial with no singularity.
    let vertical = gauss_jacobi(n, 1.0, 0.0);

    let mut points = Vec::with_capacity(n * n);
    let mut weights = Vec::with_capacity(n * n);

    for (&b, &weight_b) in vertical.nodes.iter().zip(&vertical.weights) {
        for (&a, &weight_a) in horizontal.nodes.iter().zip(&horizontal.weights) {
            points.push([(1.0 + a) * (1.0 - b) / 4.0, (1.0 + b) / 2.0]);
            // The remaining 1/8 of the Jacobian; the (1 - b) part is already
            // inside `weight_b`.
            weights.push(weight_a * weight_b / 8.0);
        }
    }

    TriangleRule { points, weights }
}

/// Rules on the three edges of the reference triangle, exact for polynomials of
/// degree `degree` along each edge.
///
/// Local edges follow the convention `e0 = (V0, V1)`, `e1 = (V1, V2)`,
/// `e2 = (V2, V0)`, matching `Triangle::inner_edges` in the mesher so the two
/// crates describe the same edge by the same index.
pub fn edges(degree: usize) -> EdgeRule {
    const VERTICES: [[f64; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    const ENDPOINTS: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];

    let rule = gauss_legendre(points_for(degree));

    let points = std::array::from_fn(|edge| {
        let (from, to) = ENDPOINTS[edge];
        rule.nodes
            .iter()
            .map(|&t| {
                // t in [-1, 1] maps to the fraction (t + 1) / 2 along the edge,
                // travelled from `from` to `to`. The direction matters: it is
                // what makes a face's two sides traverse their shared edge in
                // opposite orders.
                let fraction = (t + 1.0) / 2.0;
                [
                    VERTICES[from][0] + fraction * (VERTICES[to][0] - VERTICES[from][0]),
                    VERTICES[from][1] + fraction * (VERTICES[to][1] - VERTICES[from][1]),
                ]
            })
            .collect()
    });

    EdgeRule {
        points,
        weights: rule.weights,
    }
}

#[cfg(test)]
mod triangle_rule {
    use super::*;

    /// `int_That r^m s^k dr ds = m! k! / (m + k + 2)!`
    fn exact_monomial(m: u32, k: u32) -> f64 {
        let factorial = |n: u32| (1..=n).map(f64::from).product::<f64>();
        factorial(m) * factorial(k) / factorial(m + k + 2)
    }

    #[test]
    fn weights_sum_to_the_area_of_the_reference_triangle() {
        for degree in 0..=12 {
            let rule = triangle(degree);
            let total: f64 = rule.weights.iter().sum();
            assert!(
                (total - 0.5).abs() < 1e-14,
                "degree {degree}: weights sum to {total}, not 1/2"
            );
        }
    }

    #[test]
    fn every_point_lies_strictly_inside_the_triangle() {
        for degree in 0..=12 {
            let rule = triangle(degree);
            for &[r, s] in &rule.points {
                assert!(
                    r > 0.0 && s > 0.0 && r + s < 1.0,
                    "degree {degree}: point ({r}, {s}) is outside That"
                );
            }
            assert!(rule.weights.iter().all(|&w| w > 0.0));
        }
    }

    #[test]
    fn the_rule_integrates_every_monomial_up_to_its_stated_degree() {
        for degree in 0..=10 {
            let rule = triangle(degree);
            for m in 0..=degree as u32 {
                for k in 0..=(degree as u32 - m) {
                    let quadrature: f64 = rule
                        .points
                        .iter()
                        .zip(&rule.weights)
                        .map(|(&[r, s], &w)| w * r.powi(m as i32) * s.powi(k as i32))
                        .sum();
                    let exact = exact_monomial(m, k);
                    assert!(
                        (quadrature - exact).abs() < 1e-14,
                        "degree {degree} rule missed r^{m} s^{k}: {quadrature} vs {exact}"
                    );
                }
            }
        }
    }

    /// The companion to the exactness test. A rule requested for degree `d` is
    /// built from `d/2 + 1` points per direction, which reaches `2(d/2 + 1) - 1`
    /// -- one degree past `d` when `d` is even. So the first degree it must fail
    /// at is `d + 2` for even `d`, and `d + 1` for odd. Without this, a rule that
    /// silently used far more points than requested would pass every other test
    /// here.
    #[test]
    fn the_rule_is_not_exact_beyond_the_degree_its_point_count_supports() {
        for degree in 0..=8 {
            let rule = triangle(degree);
            let reach = 2 * points_for(degree) - 1;
            let beyond = (reach + 1) as u32;
            let quadrature: f64 = rule
                .points
                .iter()
                .zip(&rule.weights)
                .map(|(&[r, _], &w)| w * r.powi(beyond as i32))
                .sum();
            let exact = exact_monomial(beyond, 0);
            assert!(
                (quadrature - exact).abs() > 1e-12,
                "degree {degree} rule was exact at r^{beyond}, which its {} points cannot support",
                rule.len()
            );
        }
    }
}

#[cfg(test)]
mod edge_rule {
    use super::*;

    #[test]
    fn weights_sum_to_the_length_of_the_reference_interval() {
        for degree in 0..=10 {
            let total: f64 = edges(degree).weights.iter().sum();
            assert!((total - 2.0).abs() < 1e-14, "degree {degree}: {total}");
        }
    }

    #[test]
    fn every_point_lies_on_the_edge_it_belongs_to() {
        for degree in 0..=10 {
            let rule = edges(degree);
            for &[r, s] in &rule.points[0] {
                assert!(s.abs() < 1e-15, "edge 0 is s = 0, got s = {s}");
                assert!(r > 0.0 && r < 1.0);
            }
            for &[r, s] in &rule.points[1] {
                assert!((r + s - 1.0).abs() < 1e-15, "edge 1 is r + s = 1");
                assert!(r > 0.0 && s > 0.0);
            }
            for &[r, s] in &rule.points[2] {
                assert!(r.abs() < 1e-15, "edge 2 is r = 0, got r = {r}");
                assert!(s > 0.0 && s < 1.0);
            }
        }
    }

    /// Local edges run `V0 -> V1 -> V2 -> V0`. Traversal direction is not
    /// cosmetic: the face pairing relies on two neighbouring elements walking
    /// their shared edge in opposite orders, so that pairing quadrature point
    /// `q` on one side with `n - 1 - q` on the other lands on the same physical
    /// point.
    #[test]
    fn points_are_ordered_along_the_edge_from_its_first_vertex() {
        let rule = edges(6);
        assert!(rule.points[0].windows(2).all(|w| w[0][0] < w[1][0]));
        assert!(rule.points[1].windows(2).all(|w| w[0][0] > w[1][0]));
        assert!(rule.points[2].windows(2).all(|w| w[0][1] > w[1][1]));
    }

    /// Integrating along edge 0, whose reference length is 1, against the
    /// `length / 2` convention the mesh applies.
    #[test]
    fn the_rule_integrates_along_an_edge_to_its_stated_degree() {
        for degree in 0..=10 {
            let rule = edges(degree);
            for power in 0..=degree as i32 {
                let quadrature: f64 = rule.points[0]
                    .iter()
                    .zip(&rule.weights)
                    .map(|(&[r, _], &w)| w * r.powi(power))
                    .sum::<f64>()
                    * 0.5;
                let exact = 1.0 / (power as f64 + 1.0);
                assert!(
                    (quadrature - exact).abs() < 1e-14,
                    "degree {degree} missed r^{power}: {quadrature} vs {exact}"
                );
            }
        }
    }
}
