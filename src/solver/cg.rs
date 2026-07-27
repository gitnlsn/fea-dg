//! Matrix-free preconditioned conjugate gradient.
//!
//! The LDG operator for pure diffusion is symmetric and positive definite, so
//! the steady problem can be solved by CG applying the operator rather than
//! forming it. No sparse matrix is ever built: no assembly, no index bookkeeping,
//! no storage growing with `p^4`, and no dependency on a linear algebra crate.
//! The cost is one operator application per iteration, which is exactly the
//! routine the transient path will use as its residual.
//!
//! Symmetry is an assumption CG makes silently -- given a non-symmetric operator
//! it converges to something, just not the solution -- so it is asserted directly
//! in `tests/operator_axioms.rs` rather than inferred from the solution looking
//! reasonable.
//!
//! ## Preconditioning
//!
//! The DG diffusion operator has condition number growing like `p^4 / h^2`, so
//! unpreconditioned CG slows sharply as either the mesh or the order refines.
//! [`BlockJacobi`] inverts each element's own block, which is where most of that
//! growth sits.
//!
//! That block is *approximated*, not extracted. Extracting the true block
//! matrix-free would need a distance-two colouring of the mesh -- LDG's primal
//! stencil reaches an element's neighbours' neighbours, because `q` is itself
//! recovered from neighbouring traces -- and one operator application per colour
//! per mode. The approximation used here, the element's own stiffness plus its
//! face penalties, is local, costs nothing to build, and is a legitimate
//! preconditioner because a preconditioner only has to be symmetric positive
//! definite and roughly right. It is not a claim about the operator.

/// A symmetric positive definite approximate inverse.
pub trait Preconditioner {
    /// `out = M^-1 residual`.
    fn apply(&self, residual: &[f64], out: &mut [f64]);
}

/// No preconditioning.
#[derive(Debug, Clone, Copy, Default)]
pub struct Identity;

impl Preconditioner for Identity {
    fn apply(&self, residual: &[f64], out: &mut [f64]) {
        out.copy_from_slice(residual);
    }
}

/// How a conjugate gradient solve ended.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CgReport {
    pub iterations: usize,
    /// Euclidean norm of `b - A x` at the last iterate.
    pub residual_norm: f64,
    /// Norm of `b`, the scale the tolerance is relative to.
    pub initial_norm: f64,
    /// Whether the relative tolerance was reached within the iteration cap.
    pub converged: bool,
}

/// A direction to remove from both the right-hand side and every iterate.
///
/// A pure Neumann problem determines its solution only up to a constant, so the
/// operator is singular and CG has no unique answer to converge to. Projecting
/// the null direction out of the residual at every step keeps the iteration in
/// the orthogonal complement, where the operator *is* definite, and pins the
/// answer to the zero-mean representative.
#[derive(Debug, Clone)]
pub struct NullSpace {
    /// Normalised null vector.
    direction: Vec<f64>,
}

impl NullSpace {
    /// The global constant function, in modal coefficients.
    ///
    /// On every element only the constant mode is populated, and the value is
    /// the same everywhere because the basis is orthonormal on the *reference*
    /// element -- the physical scaling cancels.
    pub fn constant<const N: usize>(n_elements: usize, n_modes: usize, variable: usize) -> Self {
        let mut direction = vec![0.0; n_elements * n_modes * N];
        for element in 0..n_elements {
            direction[(element * n_modes) * N + variable] = 1.0;
        }
        let norm = (direction.iter().map(|value| value * value).sum::<f64>()).sqrt();
        for value in &mut direction {
            *value /= norm;
        }
        NullSpace { direction }
    }

    /// Removes the null component from `vector`.
    pub fn project_out(&self, vector: &mut [f64]) {
        let overlap: f64 = self
            .direction
            .iter()
            .zip(vector.iter())
            .map(|(d, v)| d * v)
            .sum();
        for (value, component) in vector.iter_mut().zip(&self.direction) {
            *value -= overlap * component;
        }
    }
}

/// Solves `A x = b` by preconditioned conjugate gradient.
///
/// `apply` computes `A p` into its second argument. `solution` is used as the
/// initial guess and receives the answer.
///
/// Stops when `|b - A x| <= tolerance * |b|`, or after `max_iterations`.
pub fn solve<A, P>(
    mut apply: A,
    right_hand_side: &[f64],
    solution: &mut [f64],
    preconditioner: &P,
    null_space: Option<&NullSpace>,
    tolerance: f64,
    max_iterations: usize,
) -> CgReport
where
    A: FnMut(&[f64], &mut [f64]),
    P: Preconditioner + ?Sized,
{
    let n = right_hand_side.len();
    assert_eq!(solution.len(), n, "initial guess has the wrong length");

    let mut residual = vec![0.0; n];
    let mut direction = vec![0.0; n];
    let mut preconditioned = vec![0.0; n];
    let mut operated = vec![0.0; n];

    let mut target = right_hand_side.to_vec();
    if let Some(null) = null_space {
        // A singular operator cannot represent any component of `b` along its
        // null direction, so leaving it in would stall the iteration against a
        // residual it can never reduce.
        null.project_out(&mut target);
        null.project_out(solution);
    }

    apply(solution, &mut operated);
    for index in 0..n {
        residual[index] = target[index] - operated[index];
    }
    if let Some(null) = null_space {
        null.project_out(&mut residual);
    }

    let initial_norm = norm(&target);
    let threshold = tolerance * initial_norm;

    // A zero right-hand side has a zero solution; without this the relative
    // tolerance would be zero and the loop would run to its cap.
    if initial_norm == 0.0 {
        solution.fill(0.0);
        return CgReport {
            iterations: 0,
            residual_norm: 0.0,
            initial_norm: 0.0,
            converged: true,
        };
    }

    preconditioner.apply(&residual, &mut preconditioned);
    if let Some(null) = null_space {
        null.project_out(&mut preconditioned);
    }
    direction.copy_from_slice(&preconditioned);
    let mut residual_dot = dot(&residual, &preconditioned);

    let mut iterations = 0;
    let mut residual_norm = norm(&residual);

    while iterations < max_iterations && residual_norm > threshold {
        apply(&direction, &mut operated);
        if let Some(null) = null_space {
            null.project_out(&mut operated);
        }

        let curvature = dot(&direction, &operated);
        if curvature <= 0.0 {
            // A non-positive curvature means the operator is not positive
            // definite along this direction, so CG's step is not a descent and
            // the assumption the method rests on has failed. Stopping and
            // reporting is the honest response; continuing would produce
            // numbers that look like a solution.
            break;
        }

        let step = residual_dot / curvature;
        for index in 0..n {
            solution[index] += step * direction[index];
            residual[index] -= step * operated[index];
        }

        preconditioner.apply(&residual, &mut preconditioned);
        if let Some(null) = null_space {
            null.project_out(&mut preconditioned);
        }

        let next_dot = dot(&residual, &preconditioned);
        let beta = next_dot / residual_dot;
        residual_dot = next_dot;

        for index in 0..n {
            direction[index] = preconditioned[index] + beta * direction[index];
        }

        residual_norm = norm(&residual);
        iterations += 1;
    }

    CgReport {
        iterations,
        residual_norm,
        initial_norm,
        converged: residual_norm <= threshold,
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// An element-local approximate inverse.
///
/// Each element's block is factorised once by Cholesky and applied by
/// forward/back substitution. Blocks are `n_modes` square and independent per
/// variable, which is exact for an equation whose flux does not mix variables --
/// the diffusive case this increment implements.
#[derive(Debug, Clone)]
pub struct BlockJacobi {
    n_elements: usize,
    n_modes: usize,
    n_variables: usize,
    /// Lower Cholesky factors, `n_modes^2` per element, row-major.
    factors: Vec<f64>,
}

impl BlockJacobi {
    /// Builds the preconditioner from per-element blocks.
    ///
    /// `block(element, out)` must write the element's `n_modes` by `n_modes`
    /// symmetric positive definite block, row-major.
    ///
    /// # Panics
    /// If any block fails to factorise, which means it was not positive
    /// definite -- a bug in whatever produced it, not a recoverable condition.
    pub fn new<F>(n_elements: usize, n_modes: usize, n_variables: usize, mut block: F) -> Self
    where
        F: FnMut(usize, &mut [f64]),
    {
        let mut factors = vec![0.0; n_elements * n_modes * n_modes];
        let mut scratch = vec![0.0; n_modes * n_modes];

        for element in 0..n_elements {
            scratch.fill(0.0);
            block(element, &mut scratch);
            let target = &mut factors[element * n_modes * n_modes..(element + 1) * n_modes * n_modes];
            target.copy_from_slice(&scratch);
            assert!(
                cholesky_in_place(target, n_modes),
                "element {element} produced a block that is not positive definite"
            );
        }

        BlockJacobi {
            n_elements,
            n_modes,
            n_variables,
            factors,
        }
    }
}

impl Preconditioner for BlockJacobi {
    fn apply(&self, residual: &[f64], out: &mut [f64]) {
        let stride = self.n_modes * self.n_variables;
        let mut rhs = vec![0.0; self.n_modes];

        for element in 0..self.n_elements {
            let factor =
                &self.factors[element * self.n_modes * self.n_modes..(element + 1) * self.n_modes * self.n_modes];

            for variable in 0..self.n_variables {
                for mode in 0..self.n_modes {
                    rhs[mode] = residual[element * stride + mode * self.n_variables + variable];
                }
                cholesky_solve(factor, self.n_modes, &mut rhs);
                for mode in 0..self.n_modes {
                    out[element * stride + mode * self.n_variables + variable] = rhs[mode];
                }
            }
        }
    }
}

/// In-place Cholesky, overwriting the lower triangle. Returns false if the
/// matrix is not positive definite.
fn cholesky_in_place(matrix: &mut [f64], n: usize) -> bool {
    for row in 0..n {
        for column in 0..=row {
            let mut sum = matrix[row * n + column];
            for k in 0..column {
                sum -= matrix[row * n + k] * matrix[column * n + k];
            }
            if row == column {
                if sum <= 0.0 {
                    return false;
                }
                matrix[row * n + column] = sum.sqrt();
            } else {
                matrix[row * n + column] = sum / matrix[column * n + column];
            }
        }
    }
    true
}

/// Solves `L L^T x = b` in place, given the lower factor.
fn cholesky_solve(factor: &[f64], n: usize, vector: &mut [f64]) {
    for row in 0..n {
        let mut sum = vector[row];
        for k in 0..row {
            sum -= factor[row * n + k] * vector[k];
        }
        vector[row] = sum / factor[row * n + row];
    }
    for row in (0..n).rev() {
        let mut sum = vector[row];
        for k in (row + 1)..n {
            sum -= factor[k * n + row] * vector[k];
        }
        vector[row] = sum / factor[row * n + row];
    }
}

#[cfg(test)]
mod conjugate_gradient {
    use super::*;

    /// A small dense SPD system with a known answer, so the iteration itself is
    /// tested apart from anything to do with DG.
    #[test]
    fn it_solves_a_small_dense_system_exactly() {
        // [[4, 1, 0], [1, 3, 1], [0, 1, 2]]
        let matrix = [4.0, 1.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.0, 2.0];
        let apply = |x: &[f64], out: &mut [f64]| {
            for row in 0..3 {
                out[row] = (0..3).map(|column| matrix[row * 3 + column] * x[column]).sum();
            }
        };

        let expected = [1.0, -2.0, 3.0];
        let mut right_hand_side = vec![0.0; 3];
        apply(&expected, &mut right_hand_side);

        let mut solution = vec![0.0; 3];
        let report = solve(
            apply,
            &right_hand_side,
            &mut solution,
            &Identity,
            None,
            1e-14,
            50,
        );

        assert!(report.converged, "{report:?}");
        // CG on an n by n system is exact in at most n steps in exact
        // arithmetic; anything more means the recurrences are wrong.
        assert!(report.iterations <= 3, "took {} iterations", report.iterations);
        for index in 0..3 {
            assert!((solution[index] - expected[index]).abs() < 1e-12);
        }
    }

    #[test]
    fn a_zero_right_hand_side_gives_a_zero_solution_without_iterating() {
        let apply = |x: &[f64], out: &mut [f64]| out.copy_from_slice(x);
        let mut solution = vec![7.0, -3.0];
        let report = solve(apply, &[0.0, 0.0], &mut solution, &Identity, None, 1e-12, 10);
        assert_eq!(report.iterations, 0);
        assert!(report.converged);
        assert_eq!(solution, vec![0.0, 0.0]);
    }

    /// A singular operator with a known null direction: CG must still converge,
    /// to the representative orthogonal to that direction.
    #[test]
    fn a_singular_operator_converges_once_its_null_space_is_projected_out() {
        // Diagonal with a zero, so `e1` spans the null space.
        let apply = |x: &[f64], out: &mut [f64]| {
            out[0] = 2.0 * x[0];
            out[1] = 0.0;
            out[2] = 5.0 * x[2];
        };
        let null = NullSpace {
            direction: vec![0.0, 1.0, 0.0],
        };

        let mut solution = vec![0.0; 3];
        // The right-hand side deliberately has a component along the null
        // direction, which must be discarded rather than chased.
        let report = solve(
            apply,
            &[4.0, 9.0, 10.0],
            &mut solution,
            &Identity,
            Some(&null),
            1e-13,
            50,
        );

        assert!(report.converged, "{report:?}");
        assert!((solution[0] - 2.0).abs() < 1e-12);
        assert!(solution[1].abs() < 1e-12, "null component survived");
        assert!((solution[2] - 2.0).abs() < 1e-12);
    }

    /// Reported when the operator is not positive definite, rather than
    /// returning numbers that look like a solution.
    #[test]
    fn a_non_positive_definite_operator_stops_instead_of_returning_nonsense() {
        let apply = |x: &[f64], out: &mut [f64]| {
            out[0] = -x[0];
            out[1] = -x[1];
        };
        let mut solution = vec![0.0; 2];
        let report = solve(apply, &[1.0, 1.0], &mut solution, &Identity, None, 1e-12, 50);
        assert!(!report.converged);
        assert_eq!(report.iterations, 0);
    }
}

#[cfg(test)]
mod block_jacobi {
    use super::*;

    #[test]
    fn each_block_is_inverted_exactly() {
        // Two elements, two modes each, one variable.
        let blocks = [[4.0, 1.0, 1.0, 3.0], [9.0, -2.0, -2.0, 5.0]];
        let preconditioner = BlockJacobi::new(2, 2, 1, |element, out| {
            out.copy_from_slice(&blocks[element]);
        });

        let residual = vec![1.0, 2.0, 3.0, 4.0];
        let mut out = vec![0.0; 4];
        preconditioner.apply(&residual, &mut out);

        // Multiplying back must recover the residual.
        for element in 0..2 {
            let block = &blocks[element];
            for row in 0..2 {
                let product: f64 = (0..2).map(|k| block[row * 2 + k] * out[element * 2 + k]).sum();
                assert!(
                    (product - residual[element * 2 + row]).abs() < 1e-12,
                    "block {element} row {row}: {product}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "not positive definite")]
    fn an_indefinite_block_is_rejected() {
        BlockJacobi::new(1, 2, 1, |_, out| {
            out.copy_from_slice(&[1.0, 2.0, 2.0, 1.0]);
        });
    }

    #[test]
    fn variables_are_preconditioned_independently() {
        let block = [2.0, 0.0, 0.0, 8.0];
        let preconditioner = BlockJacobi::new(1, 2, 2, |_, out| out.copy_from_slice(&block));

        // One element, two modes, two variables: [m0v0, m0v1, m1v0, m1v1].
        let residual = vec![2.0, 6.0, 8.0, 16.0];
        let mut out = vec![0.0; 4];
        preconditioner.apply(&residual, &mut out);

        assert!((out[0] - 1.0).abs() < 1e-12);
        assert!((out[1] - 3.0).abs() < 1e-12);
        assert!((out[2] - 1.0).abs() < 1e-12);
        assert!((out[3] - 2.0).abs() < 1e-12);
    }
}
