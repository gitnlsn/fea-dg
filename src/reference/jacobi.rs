//! Jacobi polynomials and Gauss-Jacobi quadrature on `[-1, 1]`.
//!
//! Everything the reference element needs is built from one family. The Dubiner
//! basis is a product of Jacobi polynomials in collapsed coordinates; the
//! triangle quadrature is a Gauss-Legendre rule crossed with a Gauss-Jacobi(1,0)
//! rule, which is Gauss-Jacobi at `alpha = beta = 0` and `alpha = 1, beta = 0`
//! respectively. So this module has one polynomial routine and one node routine,
//! both parameterised by `(alpha, beta)`.
//!
//! The polynomials returned are **orthonormal**, not the classical
//! normalisation:
//!
//! ```text
//! int_{-1}^{1} (1-x)^alpha (1+x)^beta P_n P_m dx = delta_nm
//! ```
//!
//! That is what makes the DG mass matrix the identity, which is the property the
//! whole solver is built on. Carrying the normalisation inside the recurrence is
//! also better conditioned than computing classical polynomials and dividing by a
//! norm that grows exponentially in `n`.
//!
//! Two deliberate choices in the quadrature:
//!
//! * **Nodes by Newton iteration with deflation**, not by eigenvalues of the
//!   Jacobi matrix. The eigenvalue route needs a symmetric tridiagonal QL solver
//!   -- about ninety lines of index-heavy numerics -- to produce something the
//!   analytic derivative already gives directly in twenty.
//! * **Weights from the Christoffel function**, `w_i = 1 / sum_k P_k(x_i)^2`.
//!   This holds for any orthonormal family, so it needs no separate formula per
//!   `(alpha, beta)` and no gamma functions beyond the single leading constant.
//!
//! `alpha` and `beta` are restricted to non-negative integers. Every use in this
//! crate satisfies that, and it lets the leading constant be computed exactly
//! from a binomial coefficient instead of through a Lanczos gamma approximation.

/// Nodes and weights of a quadrature rule on `[-1, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GaussRule {
    /// Abscissae, strictly increasing and strictly inside `(-1, 1)`.
    pub nodes: Vec<f64>,
    /// Weights, all positive, summing to the integral of the weight function.
    pub weights: Vec<f64>,
}

impl GaussRule {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// `gamma_0`: the integral of the weight function, and the squared norm of the
/// constant polynomial.
///
/// `int_{-1}^{1} (1-x)^a (1+x)^b dx = 2^{a+b+1} / ((a+b+1) * C(a+b, a))`.
/// Written this way it is a product of small integers -- exact in `f64` for any
/// order this crate will ever use -- rather than a ratio of gamma functions.
fn gamma_zero(alpha: f64, beta: f64) -> f64 {
    let (a, b) = (integer_of(alpha), integer_of(beta));
    let mut binomial = 1.0f64;
    // C(a+b, a), built multiplicatively so every partial product is an integer.
    for k in 0..a {
        binomial = binomial * ((a + b - k) as f64) / ((k + 1) as f64);
    }
    2f64.powi((a + b + 1) as i32) / (((a + b + 1) as f64) * binomial)
}

/// Jacobi parameters are restricted to non-negative integers; see the module
/// preamble. Panics rather than silently returning a wrong constant, because a
/// half-integer parameter would produce plausible-looking garbage.
fn integer_of(value: f64) -> u32 {
    debug_assert!(
        value >= 0.0 && value.fract() == 0.0,
        "Jacobi parameters must be non-negative integers, got {value}"
    );
    value as u32
}

/// Orthonormal Jacobi polynomials `P_0 ..= P_n` evaluated at `x`, written into
/// `out`.
///
/// Filling the whole ladder at once is not a convenience: the three-term
/// recurrence produces them all on the way to the last one, and both callers
/// (the Christoffel weights and the Dubiner basis) want the whole ladder anyway.
///
/// # Panics
/// If `out.len() != n + 1`.
pub fn jacobi_all(n: usize, alpha: f64, beta: f64, x: f64, out: &mut [f64]) {
    assert_eq!(out.len(), n + 1, "output slice must hold P_0 ..= P_n");

    let gamma0 = gamma_zero(alpha, beta);
    out[0] = 1.0 / gamma0.sqrt();
    if n == 0 {
        return;
    }

    let gamma1 = (alpha + 1.0) * (beta + 1.0) / (alpha + beta + 3.0) * gamma0;
    out[1] = ((alpha + beta + 2.0) * x / 2.0 + (alpha - beta) / 2.0) / gamma1.sqrt();
    if n == 1 {
        return;
    }

    // The recurrence is a_{i+1} P_{i+1} = (x - b_i) P_i - a_i P_{i-1}, with the
    // coefficients carrying the normalisation. `a_old` is the a_i produced by
    // the previous step; the i = 1 case has no previous step, so it is seeded
    // from the closed form.
    let mut a_old = 2.0 / (2.0 + alpha + beta)
        * ((alpha + 1.0) * (beta + 1.0) / (alpha + beta + 3.0)).sqrt();

    for i in 1..n {
        let index = i as f64;
        let h1 = 2.0 * index + alpha + beta;
        let a_new = 2.0 / (h1 + 2.0)
            * ((index + 1.0)
                * (index + 1.0 + alpha + beta)
                * (index + 1.0 + alpha)
                * (index + 1.0 + beta)
                / (h1 + 1.0)
                / (h1 + 3.0))
                .sqrt();
        let b_new = -(alpha * alpha - beta * beta) / h1 / (h1 + 2.0);
        out[i + 1] = ((x - b_new) * out[i] - a_old * out[i - 1]) / a_new;
        a_old = a_new;
    }
}

/// The orthonormal Jacobi polynomial `P_n^{(alpha, beta)}(x)`.
pub fn jacobi(n: usize, alpha: f64, beta: f64, x: f64) -> f64 {
    let mut ladder = vec![0.0; n + 1];
    jacobi_all(n, alpha, beta, x, &mut ladder);
    ladder[n]
}

/// `d/dx` of the orthonormal Jacobi polynomial.
///
/// The derivative of an orthonormal Jacobi polynomial is a *different*
/// orthonormal Jacobi polynomial, one degree lower with both parameters raised:
/// `P_n^{(a,b)}' = sqrt(n (n+a+b+1)) P_{n-1}^{(a+1,b+1)}`. No separate
/// recurrence is needed.
pub fn jacobi_derivative(n: usize, alpha: f64, beta: f64, x: f64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    let scale = ((n as f64) * (n as f64 + alpha + beta + 1.0)).sqrt();
    scale * jacobi(n - 1, alpha + 1.0, beta + 1.0, x)
}

/// The `n`-point Gauss-Jacobi rule: exact for polynomials of degree `2n - 1`
/// against the weight `(1-x)^alpha (1+x)^beta`.
///
/// # Panics
/// If `n == 0`. A zero-point rule integrates nothing and every call site treats
/// it as a programming error rather than an empty result.
pub fn gauss_jacobi(n: usize, alpha: f64, beta: f64) -> GaussRule {
    assert!(n > 0, "a quadrature rule needs at least one point");

    let nodes = jacobi_roots(n, alpha, beta);

    // Christoffel function: for any orthonormal family, the Gauss weight at a
    // node is the reciprocal of the sum of squared polynomials below the degree
    // of the rule. This is exact, positive by construction, and independent of
    // (alpha, beta).
    let mut ladder = vec![0.0; n];
    let weights = nodes
        .iter()
        .map(|&x| {
            jacobi_all(n - 1, alpha, beta, x, &mut ladder);
            1.0 / ladder.iter().map(|p| p * p).sum::<f64>()
        })
        .collect();

    GaussRule { nodes, weights }
}

/// The `n`-point Gauss-Legendre rule on `[-1, 1]`.
pub fn gauss_legendre(n: usize) -> GaussRule {
    gauss_jacobi(n, 0.0, 0.0)
}

/// The `n` roots of `P_n^{(alpha, beta)}`, in increasing order.
///
/// Newton with deflation. The deflation term `sum 1/(r - z_j)` over roots
/// already found is what stops the iteration falling back onto a root it has
/// already converged to -- without it, the Chebyshev starting guesses for
/// neighbouring roots are close enough that several would collapse onto the
/// same value.
fn jacobi_roots(n: usize, alpha: f64, beta: f64) -> Vec<f64> {
    /// Converged when the Newton step stops moving the root. Roots live in
    /// (-1, 1), so an absolute tolerance is also a relative one.
    const TOLERANCE: f64 = 1e-15;
    /// Newton converges quadratically here and is observed to take under ten
    /// steps at every order this crate uses. The cap only catches non-progress.
    const MAX_ITERATIONS: usize = 100;

    let mut roots: Vec<f64> = Vec::with_capacity(n);

    for k in 0..n {
        // Chebyshev points approximate Jacobi roots well and are ordered the
        // same way, so root k starts near its own final position. Averaging with
        // the previous root pulls the guess to the correct side of it, which
        // matters most at the crowded ends of the interval.
        let mut root = -((2.0 * k as f64 + 1.0) * std::f64::consts::PI / (2.0 * n as f64)).cos();
        if k > 0 {
            root = 0.5 * (root + roots[k - 1]);
        }

        for _ in 0..MAX_ITERATIONS {
            let value = jacobi(n, alpha, beta, root);
            let slope = jacobi_derivative(n, alpha, beta, root);
            let deflation: f64 = roots.iter().map(|z| 1.0 / (root - z)).sum();
            let step = -value / (slope - deflation * value);
            root += step;
            if step.abs() < TOLERANCE {
                break;
            }
        }

        roots.push(root);
    }

    roots
}

#[cfg(test)]
mod orthonormal_values {
    use super::*;

    /// The first three Legendre polynomials in the orthonormal scaling, written
    /// out by hand. Everything else in this module is a recurrence, so it needs
    /// at least one anchor that is not itself a recurrence.
    #[test]
    fn the_low_legendre_polynomials_match_their_closed_forms() {
        let x = 0.37;
        assert!((jacobi(0, 0.0, 0.0, x) - (0.5f64).sqrt()).abs() < 1e-15);
        assert!((jacobi(1, 0.0, 0.0, x) - x * (1.5f64).sqrt()).abs() < 1e-15);
        let expected = (2.5f64).sqrt() * (3.0 * x * x - 1.0) / 2.0;
        assert!((jacobi(2, 0.0, 0.0, x) - expected).abs() < 1e-14);
    }

    /// The defining property: unit norm and mutual orthogonality against the
    /// weight. Integrated with a rule of far higher order than the integrand so
    /// the quadrature error cannot be mistaken for a basis error.
    #[test]
    fn polynomials_are_orthonormal_against_their_weight() {
        for &(alpha, beta) in &[(0.0, 0.0), (1.0, 0.0), (2.0, 1.0), (5.0, 0.0)] {
            let rule = gauss_jacobi(24, alpha, beta);
            for i in 0..8 {
                for j in 0..8 {
                    let integral: f64 = rule
                        .nodes
                        .iter()
                        .zip(&rule.weights)
                        .map(|(&x, &w)| w * jacobi(i, alpha, beta, x) * jacobi(j, alpha, beta, x))
                        .sum();
                    let expected = if i == j { 1.0 } else { 0.0 };
                    assert!(
                        (integral - expected).abs() < 1e-12,
                        "<P{i}, P{j}> = {integral} for (alpha, beta) = ({alpha}, {beta})"
                    );
                }
            }
        }
    }

    #[test]
    fn the_derivative_matches_central_differences() {
        let step = 1e-6;
        for &(alpha, beta) in &[(0.0, 0.0), (1.0, 0.0), (3.0, 2.0)] {
            for n in 0..7 {
                for &x in &[-0.83, -0.21, 0.0, 0.44, 0.91] {
                    let analytic = jacobi_derivative(n, alpha, beta, x);
                    let numeric = (jacobi(n, alpha, beta, x + step)
                        - jacobi(n, alpha, beta, x - step))
                        / (2.0 * step);
                    assert!(
                        (analytic - numeric).abs() < 1e-5 * (1.0 + analytic.abs()),
                        "P{n}'({x}) = {analytic}, differences say {numeric}"
                    );
                }
            }
        }
    }
}

#[cfg(test)]
mod gauss_rules {
    use super::*;

    /// Textbook Gauss-Legendre rules, to pin the node routine against values
    /// that do not come from this crate.
    #[test]
    fn low_order_gauss_legendre_matches_its_textbook_values() {
        let two = gauss_legendre(2);
        assert!((two.nodes[0] + 1.0 / 3f64.sqrt()).abs() < 1e-15);
        assert!((two.nodes[1] - 1.0 / 3f64.sqrt()).abs() < 1e-15);
        assert!((two.weights[0] - 1.0).abs() < 1e-15);
        assert!((two.weights[1] - 1.0).abs() < 1e-15);

        let three = gauss_legendre(3);
        assert!((three.nodes[0] + (0.6f64).sqrt()).abs() < 1e-15);
        assert!(three.nodes[1].abs() < 1e-15);
        assert!((three.nodes[2] - (0.6f64).sqrt()).abs() < 1e-15);
        assert!((three.weights[0] - 5.0 / 9.0).abs() < 1e-15);
        assert!((three.weights[1] - 8.0 / 9.0).abs() < 1e-15);
        assert!((three.weights[2] - 5.0 / 9.0).abs() < 1e-15);
    }

    /// An `n`-point rule must integrate degree `2n-1` exactly and is not
    /// expected to manage `2n`. Asserting the second half matters as much as the
    /// first: a rule that looks exact at every degree tested is usually a sign
    /// the test is integrating something the rule was built from.
    #[test]
    fn rules_are_exact_to_degree_two_n_minus_one_and_no_further() {
        for n in 1..=10 {
            let rule = gauss_legendre(n);
            for degree in 0..=(2 * n - 1) {
                let quadrature: f64 = rule
                    .nodes
                    .iter()
                    .zip(&rule.weights)
                    .map(|(&x, &w)| w * x.powi(degree as i32))
                    .sum();
                // int_{-1}^{1} x^k dx is 2/(k+1) for even k, zero for odd.
                let exact = if degree % 2 == 0 {
                    2.0 / (degree as f64 + 1.0)
                } else {
                    0.0
                };
                assert!(
                    (quadrature - exact).abs() < 1e-13,
                    "{n}-point rule missed degree {degree}: {quadrature} vs {exact}"
                );
            }

            let degree = 2 * n;
            let quadrature: f64 = rule
                .nodes
                .iter()
                .zip(&rule.weights)
                .map(|(&x, &w)| w * x.powi(degree as i32))
                .sum();
            let exact = 2.0 / (degree as f64 + 1.0);
            assert!(
                (quadrature - exact).abs() > 1e-9,
                "{n}-point rule was exact at degree {degree}, which it should not be"
            );
        }
    }

    /// The weight function's own integral, which the Christoffel weights must
    /// reproduce for every parameter pair.
    #[test]
    fn weights_sum_to_the_integral_of_the_weight_function() {
        for &(alpha, beta) in &[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 1.0)] {
            for n in 1..=8 {
                let rule = gauss_jacobi(n, alpha, beta);
                let total: f64 = rule.weights.iter().sum();
                assert!(
                    (total - gamma_zero(alpha, beta)).abs() < 1e-13,
                    "({alpha}, {beta}) at n = {n}: weights sum to {total}"
                );
            }
        }
    }

    /// Gauss-Jacobi(1,0) is the rule the collapsed triangle quadrature leans on,
    /// so its exactness is checked directly against the analytic moments of its
    /// own weight rather than only through the triangle rule built on top.
    #[test]
    fn gauss_jacobi_one_zero_integrates_its_moments_exactly() {
        for n in 1..=8 {
            let rule = gauss_jacobi(n, 1.0, 0.0);
            for degree in 0..=(2 * n - 1) {
                let quadrature: f64 = rule
                    .nodes
                    .iter()
                    .zip(&rule.weights)
                    .map(|(&x, &w)| w * x.powi(degree as i32))
                    .sum();
                // int_{-1}^{1} (1-x) x^k dx = [2/(k+1) if k even else 0] - [0 if
                // k+1 odd else 2/(k+2)], i.e. the k-th moment minus the (k+1)-th.
                let moment = |k: usize| {
                    if k % 2 == 0 {
                        2.0 / (k as f64 + 1.0)
                    } else {
                        0.0
                    }
                };
                let exact = moment(degree) - moment(degree + 1);
                assert!(
                    (quadrature - exact).abs() < 1e-13,
                    "GJ(1,0) n = {n} missed degree {degree}: {quadrature} vs {exact}"
                );
            }
        }
    }

    #[test]
    fn nodes_are_ordered_and_strictly_inside_the_interval() {
        for &(alpha, beta) in &[(0.0, 0.0), (1.0, 0.0), (4.0, 2.0)] {
            for n in 1..=12 {
                let rule = gauss_jacobi(n, alpha, beta);
                for window in rule.nodes.windows(2) {
                    assert!(window[0] < window[1], "nodes out of order at n = {n}");
                }
                assert!(rule.nodes[0] > -1.0 && rule.nodes[n - 1] < 1.0);
                assert!(rule.weights.iter().all(|&w| w > 0.0));
            }
        }
    }
}
