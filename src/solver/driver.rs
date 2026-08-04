//! Driving a steady solve end to end.
//!
//! Assembles the right-hand side, builds a preconditioner from the operator's
//! local blocks, detects a singular (pure Neumann) problem, and runs conjugate
//! gradient. Nothing here is numerics -- it is the wiring that keeps the three
//! pieces from having to know about each other.

use crate::equation::equation::Equation;
use crate::mesh::dg_mesh::DgMesh;
use crate::reference::element::ReferenceElement;
use crate::solver::cg::{self, BlockJacobi, CgReport, Identity, NullSpace, Preconditioner};
use crate::solver::residual::LdgOperator;
use crate::solver::solution::Solution;

/// How hard to work at a steady solve.
#[derive(Debug, Clone, Copy)]
pub struct SteadyOptions {
    /// Stop when the residual falls to this fraction of the right-hand side.
    pub tolerance: f64,
    /// Iteration cap.
    pub max_iterations: usize,
    /// Whether to precondition with the operator's local blocks.
    ///
    /// Worth turning off only to measure what it buys, or for an equation whose
    /// flux mixes variables, where the block approximation stops resembling the
    /// operator.
    pub preconditioned: bool,
}

impl Default for SteadyOptions {
    fn default() -> Self {
        SteadyOptions {
            // Well below the discretisation error at every order and mesh size
            // this crate is tested at, so a benchmark measures the scheme rather
            // than how early the iteration was stopped.
            tolerance: 1e-12,
            // Generous: the DG diffusion operator's condition number grows like
            // p^4 / h^2, so a fine high-order mesh legitimately needs thousands
            // of iterations even preconditioned.
            max_iterations: 20_000,
            preconditioned: true,
        }
    }
}

/// Solves the steady problem `A u = b`.
///
/// Returns the solution and a report; the report's `converged` flag must be
/// checked, since a solve that hit the iteration cap still returns its best
/// iterate.
pub fn solve_steady<const N: usize, E: Equation<N>>(
    operator: &mut LdgOperator<'_, N, E>,
    options: &SteadyOptions,
) -> (Solution<N>, CgReport) {
    let n_elements = operator.mesh().n_elements();
    let n_modes = operator.reference().n_modes();

    // The null space is a property of the boundary conditions, so it is decided
    // before any iteration rather than inferred from one stalling.
    //
    // The constant of variable zero is the *scalar* answer, and it is the only
    // one this signature can give: `is_singular` reads the condition table,
    // which cannot see a per-variable null direction, and the rigid-body modes a
    // solid needs are not derivable from `N` alone. A caller solving a system
    // whose null space is larger passes it in through
    // [`solve_steady_with_null_space`].
    let null_space = operator
        .is_singular()
        .then(|| NullSpace::constant::<N>(n_elements, n_modes, 0));

    solve_steady_with_null_space(operator, options, null_space.as_ref())
}

/// The three rigid-body motions of a two-dimensional solid, in modal
/// coefficients: translation along `x`, translation along `y`, and rotation
/// about the origin.
///
/// Together they span the null space of the elastic operator under pure traction
/// data. Note the consequence for the *data*: such a problem has a solution only
/// if the applied loads are self-equilibrated in all three, which is to say
/// `sum F = 0` and `sum M = 0`. Conjugate gradient given inconsistent data
/// converges to the least-squares answer without complaint, so this projecting
/// the operator's null space out does not excuse checking the loads.
///
/// Projected rather than written out by hand: both translations are constants
/// and the rotation is affine, so all three lie in the discrete space at every
/// degree the solver offers and the projection reproduces them exactly. Writing
/// the coefficients directly would have to know the value of the constant
/// Dubiner mode, which is a fact about the basis this module has no business
/// carrying.
pub fn rigid_body_modes(mesh: &DgMesh, reference: &ReferenceElement) -> NullSpace {
    NullSpace::from_directions(vec![
        Solution::<2>::project(mesh, reference, |_| [1.0, 0.0]).into_coefficients(),
        Solution::<2>::project(mesh, reference, |_| [0.0, 1.0]).into_coefficients(),
        Solution::<2>::project(mesh, reference, |[x, y]| [-y, x]).into_coefficients(),
    ])
}

/// [`solve_steady`], with the null space supplied rather than inferred.
///
/// Exists because the dimension of the null space is a property of the equation
/// and its boundary conditions together, and the driver can read neither. A
/// solid under pure traction data is undetermined in three directions; passing
/// [`rigid_body_modes`] here is what makes such a problem solvable.
pub fn solve_steady_with_null_space<const N: usize, E: Equation<N>>(
    operator: &mut LdgOperator<'_, N, E>,
    options: &SteadyOptions,
    null_space: Option<&NullSpace>,
) -> (Solution<N>, CgReport) {
    let n_elements = operator.mesh().n_elements();
    let n_modes = operator.reference().n_modes();

    let mut right_hand_side = vec![0.0; operator.len()];
    operator.right_hand_side(&mut right_hand_side);

    let preconditioner: Box<dyn Preconditioner> = if options.preconditioned {
        Box::new(BlockJacobi::new(n_elements, n_modes, N, |element, block| {
            operator.local_block(element, block)
        }))
    } else {
        Box::new(Identity)
    };

    let mut coefficients = vec![0.0; operator.len()];
    let report = cg::solve(
        |input, output| operator.apply(input, output),
        &right_hand_side,
        &mut coefficients,
        preconditioner.as_ref(),
        null_space,
        options.tolerance,
        options.max_iterations,
    );

    (
        Solution::from_coefficients(n_elements, n_modes, coefficients),
        report,
    )
}
