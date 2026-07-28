//! Boundary conditions, and how faces are assigned to them.
//!
//! All three conditions are written as one relation,
//!
//! ```text
//! alpha * u + beta * (J . n) = value
//! ```
//!
//! so the residual has a single boundary path instead of three. Dirichlet is
//! `beta = 0`, Neumann is `alpha = 0`, and anything else is Robin. Writing them
//! separately would have meant three code paths that must each independently get
//! the sign of the penalty term right, and the sign of a boundary penalty is
//! precisely the thing that is hardest to notice being wrong: it still converges,
//! just not to the right answer.
//!
//! ## `J` in that relation is the *diffusive* flux
//!
//! Read literally the relation constrains the total flux, and for a purely
//! diffusive equation the two readings coincide -- which is the only case that
//! existed when it was written. They stop coinciding as soon as an equation has
//! an advective part, and taking the relation literally then double-counts it:
//! the residual imposes the relation by *replacing* the whole numerical flux, so
//! a scheme that also upwinds the advective part imposes `total = advective +
//! total`.
//!
//! So `beta` scales the diffusive normal flux only. The advective flux is never
//! prescribed here, because on a hyperbolic problem it is not free to be: it is
//! whatever the characteristics crossing the boundary carry, which is what
//! [`BoundaryCondition::exterior`] states instead.
//!
//! ## Hyperbolic conditions are ghost states, not coefficients
//!
//! `alpha u + beta (J . n) = g` cannot express a reflecting wall, and no choice
//! of coefficients makes it. What a hyperbolic boundary needs is the state on
//! the far side of the face -- the *ghost* -- which then goes through the same
//! numerical flux an interior face uses, so information leaves along outgoing
//! characteristics and enters along incoming ones without anything having to
//! work out which is which.
//!
//! [`BoundaryCondition::exterior`] supplies it, and its default derives the
//! ghost from the coefficients: the prescribed value where the condition fixes
//! `u`, the interior trace where it does not. That default is what makes
//! Dirichlet data behave as inflow data and a flux condition behave as an
//! outflow, so the three existing conditions gain hyperbolic behaviour without
//! restating anything. A wall overrides it.
//!
//! ## Tags, not closures
//!
//! Faces are not handed a condition directly. A classifier runs once, producing
//! a tag per boundary face, and the solver looks that tag up in a table of
//! conditions. The indirection buys two things. It keeps the per-face data a
//! plain `Vec<u16>` rather than a vector of trait objects, and -- the reason it
//! is worth having -- the classifier is then the *only* thing that changes if the
//! mesher ever grows real boundary markers. Today `FlatMesh` carries none, and
//! the Gmsh writer in the web app admits its own tags are placeholders, so
//! geometry is the only signal available. That is a property of the mesher, not
//! of the solver, and the solver should not be rebuilt when it changes.

use crate::mesh::dg_mesh::DgMesh;

/// A boundary condition of the form `alpha * u + beta * (J . n) = value`.
pub trait BoundaryCondition<const N: usize> {
    /// `(alpha, beta)`, per variable. Constant along the boundary segment; only
    /// `value` may vary with position.
    fn coefficients(&self) -> ([f64; N], [f64; N]);

    /// The right-hand side at a physical point on the boundary.
    ///
    /// The outward normal is passed as well as the position because a condition
    /// on the *flux* usually cannot be written without it: prescribing
    /// `grad u . n` from a known solution needs to know which way `n` points, and
    /// on an unstructured mesh the caller has no other way to find out.
    fn value(&self, x: [f64; 2], normal: [f64; 2], t: f64) -> [f64; N];

    /// The state just outside the boundary face -- the ghost -- which feeds the
    /// advective numerical flux.
    ///
    /// `prescribed` is this condition's own [`value`](Self::value), already
    /// evaluated. It is passed in rather than recomputed because the residual
    /// zeroes it when it needs a linear operator rather than an affine one, and
    /// a ghost built from data the caller has just suppressed would put that
    /// data back.
    ///
    /// The default derives the ghost from the coefficients: where the condition
    /// fixes `u` it is the prescribed value, and where it fixes a flux it is the
    /// interior trace. For a scalar advective flux with an exact wave speed that
    /// is exactly right at both ends -- the numerical flux then reduces to the
    /// prescribed value at inflow and to the interior trace at outflow, so an
    /// outflow face is transparent and an inflow face carries the data, with no
    /// test on the direction of the flow anywhere.
    ///
    /// A condition whose whole content is a ghost -- a reflecting wall -- has no
    /// useful coefficients and overrides this instead.
    fn exterior(
        &self,
        interior: &[f64; N],
        prescribed: &[f64; N],
        _normal: [f64; 2],
    ) -> [f64; N] {
        let (alpha, beta) = self.coefficients();
        let mut ghost = *interior;
        for variable in 0..N {
            if beta[variable] == 0.0 {
                ghost[variable] = prescribed[variable] / alpha[variable];
            }
        }
        ghost
    }
}

/// Prescribed solution: `u = g`.
#[derive(Debug, Clone, Copy)]
pub struct Dirichlet<F>(pub F);

impl<F, const N: usize> BoundaryCondition<N> for Dirichlet<F>
where
    F: Fn([f64; 2], [f64; 2], f64) -> [f64; N],
{
    fn coefficients(&self) -> ([f64; N], [f64; N]) {
        ([1.0; N], [0.0; N])
    }

    fn value(&self, x: [f64; 2], normal: [f64; 2], t: f64) -> [f64; N] {
        (self.0)(x, normal, t)
    }
}

/// Prescribed normal flux: `J . n = g`.
///
/// For Poisson, where `J = -k grad u`, this prescribes `-k du/dn`, so the
/// outward *flux* rather than the outward derivative. The sign convention is
/// worth stating because the two differ by a minus and both are called "the
/// Neumann condition" in different texts.
#[derive(Debug, Clone, Copy)]
pub struct Neumann<F>(pub F);

impl<F, const N: usize> BoundaryCondition<N> for Neumann<F>
where
    F: Fn([f64; 2], [f64; 2], f64) -> [f64; N],
{
    fn coefficients(&self) -> ([f64; N], [f64; N]) {
        ([0.0; N], [1.0; N])
    }

    fn value(&self, x: [f64; 2], normal: [f64; 2], t: f64) -> [f64; N] {
        (self.0)(x, normal, t)
    }
}

/// The general relation `alpha * u + beta * (J . n) = g`.
///
/// **The sign convention has a trap in it.** The operator picks up
/// `-(alpha / beta) * integral of u v` over the boundary, so it stays positive
/// definite only when `alpha / beta` is *negative*. That reads backwards until
/// one remembers that `J` is the flux, not the derivative: for Poisson,
/// `J . n = -k du/dn`, so the textbook dissipative condition
///
/// ```text
/// k du/dn + c u = g,   c > 0
/// ```
///
/// becomes `c u - (J . n) = g` -- coefficients of opposite sign. Prefer
/// [`Robin::absorbing`], which states it in the units the textbook uses and
/// cannot be got backwards. The raw constructor stays available because the
/// general relation is genuinely more expressive, and a caller who wants a
/// boundary that feeds energy in should be able to say so deliberately.
#[derive(Debug, Clone, Copy)]
pub struct Robin<F, const N: usize> {
    pub alpha: [f64; N],
    pub beta: [f64; N],
    pub value: F,
}

impl<F, const N: usize> Robin<F, N> {
    /// # Panics
    /// If any variable has both coefficients zero, which states nothing about
    /// the boundary and leaves the problem under-determined.
    pub fn new(alpha: [f64; N], beta: [f64; N], value: F) -> Self {
        for variable in 0..N {
            assert!(
                alpha[variable] != 0.0 || beta[variable] != 0.0,
                "variable {variable} has no boundary condition: alpha and beta are both zero"
            );
        }
        Robin { alpha, beta, value }
    }

    /// The dissipative condition `k du/dn + c u = g`, with `c = coefficient`.
    ///
    /// Equivalent to `Robin::new(coefficient, [-1.0; N], value)`, which is the
    /// combination that keeps the operator positive definite.
    ///
    /// # Panics
    /// If any coefficient is not strictly positive; a non-positive `c` is the
    /// anti-dissipative case, and asking for it should go through
    /// [`Robin::new`] where the signs are written out.
    pub fn absorbing(coefficient: [f64; N], value: F) -> Self {
        for variable in 0..N {
            assert!(
                coefficient[variable] > 0.0,
                "an absorbing condition needs a positive coefficient, \
                 variable {variable} has {}",
                coefficient[variable]
            );
        }
        Robin {
            alpha: coefficient,
            beta: [-1.0; N],
            value,
        }
    }
}

impl<F, const N: usize> BoundaryCondition<N> for Robin<F, N>
where
    F: Fn([f64; 2], [f64; 2], f64) -> [f64; N],
{
    fn coefficients(&self) -> ([f64; N], [f64; N]) {
        (self.alpha, self.beta)
    }

    fn value(&self, x: [f64; 2], normal: [f64; 2], t: f64) -> [f64; N] {
        (self.value)(x, normal, t)
    }
}

/// An open boundary: whatever reaches it leaves, and nothing comes back.
///
/// The ghost is the interior trace, so the numerical flux takes everything from
/// inside the domain and the face is transparent. That is the correct treatment
/// wherever every characteristic is outgoing -- a supersonic outflow, or the
/// downstream end of a shock tube.
///
/// It is *not* correct where a characteristic comes in, and on a subsonic
/// outflow one does: the acoustic wave running upstream needs a condition, and
/// this gives it none. The consequence is a partial reflection at the boundary
/// rather than an instability, so it looks like a weak wave coming back off an
/// open end. Naming that here because the picture is the only warning.
#[derive(Debug, Clone, Copy, Default)]
pub struct Transmissive;

impl<const N: usize> BoundaryCondition<N> for Transmissive {
    fn coefficients(&self) -> ([f64; N], [f64; N]) {
        ([0.0; N], [1.0; N])
    }

    fn value(&self, _x: [f64; 2], _normal: [f64; 2], _t: f64) -> [f64; N] {
        [0.0; N]
    }
}

/// A boundary where every characteristic points inward, so the whole state is
/// prescribed.
///
/// Correct only where the inflow is supersonic. At a subsonic inflow one
/// characteristic runs back out of the domain and fixing all `N` variables
/// over-determines the problem; the scheme stays stable and the solution near
/// the boundary is not the one that was asked for.
///
/// Mechanically this is [`Dirichlet`] with a constant value, and it is a
/// separate type because the two say different things: `Dirichlet` names how the
/// condition is imposed, this names when it is valid.
#[derive(Debug, Clone, Copy)]
pub struct SupersonicInflow<const N: usize> {
    pub state: [f64; N],
}

impl<const N: usize> SupersonicInflow<N> {
    pub fn new(state: [f64; N]) -> Self {
        SupersonicInflow { state }
    }
}

impl<const N: usize> BoundaryCondition<N> for SupersonicInflow<N> {
    fn coefficients(&self) -> ([f64; N], [f64; N]) {
        ([1.0; N], [0.0; N])
    }

    fn value(&self, _x: [f64; 2], _normal: [f64; 2], _t: f64) -> [f64; N] {
        self.state
    }
}

/// Which condition applies to each boundary face.
///
/// Indexed the same way as [`DgMesh::boundary_faces`], so entry `i` describes
/// the face `mesh.faces()[mesh.boundary_faces()[i]]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryMap {
    tags: Vec<u16>,
}

impl BoundaryMap {
    /// Assigns a tag to every boundary face from its midpoint and outward
    /// normal.
    ///
    /// The normal is passed as well as the position because it is often the
    /// cleaner discriminator: on a polygon, "the faces whose normal points left"
    /// names a side without needing a tolerance on a coordinate.
    pub fn classify<F>(mesh: &DgMesh, mut classifier: F) -> Self
    where
        F: FnMut([f64; 2], [f64; 2]) -> u16,
    {
        let tags = mesh
            .boundary_faces()
            .iter()
            .map(|&face| {
                let midpoint = mesh.face_midpoint(face);
                classifier(midpoint, mesh.faces()[face].normal)
            })
            .collect();
        BoundaryMap { tags }
    }

    /// The same condition everywhere -- the common case for a benchmark, where
    /// the exact solution supplies Dirichlet data on the whole boundary.
    pub fn uniform(mesh: &DgMesh, tag: u16) -> Self {
        BoundaryMap {
            tags: vec![tag; mesh.boundary_faces().len()],
        }
    }

    pub fn tags(&self) -> &[u16] {
        &self.tags
    }

    pub fn len(&self) -> usize {
        self.tags.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }

    /// The tag of the `index`-th boundary face.
    pub fn tag(&self, index: usize) -> u16 {
        self.tags[index]
    }

    /// The largest tag used, or `None` when there are no boundary faces. A
    /// caller sizing a condition table needs `highest_tag() + 1` entries.
    pub fn highest_tag(&self) -> Option<u16> {
        self.tags.iter().copied().max()
    }
}

#[cfg(test)]
mod classification {
    use super::*;
    use crate::mesh::dg_mesh::structured_rectangle;

    /// Tagging the four sides of a square by normal direction, the pattern every
    /// benchmark uses. Each side of an `n` by `n` split square carries `n`
    /// boundary edges.
    #[test]
    fn the_four_sides_of_a_square_are_tagged_by_their_normal() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 4, 4);
        let map = BoundaryMap::classify(&mesh, |_, normal| {
            if normal[0] < -0.5 {
                0
            } else if normal[0] > 0.5 {
                1
            } else if normal[1] < -0.5 {
                2
            } else {
                3
            }
        });

        assert_eq!(map.len(), mesh.boundary_faces().len());
        for tag in 0..4u16 {
            let count = map.tags().iter().filter(|&&t| t == tag).count();
            assert_eq!(count, 4, "side {tag} should carry 4 edges, carries {count}");
        }
        assert_eq!(map.highest_tag(), Some(3));
    }

    #[test]
    fn a_uniform_map_tags_every_boundary_face_the_same() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 2);
        let map = BoundaryMap::uniform(&mesh, 7);
        assert_eq!(map.len(), mesh.boundary_faces().len());
        assert!(map.tags().iter().all(|&tag| tag == 7));
    }

    #[test]
    fn classification_only_visits_boundary_faces() {
        let mesh = structured_rectangle([0.0, 0.0], [1.0, 1.0], 3, 3);
        let mut visits = 0;
        BoundaryMap::classify(&mesh, |_, _| {
            visits += 1;
            0
        });
        assert_eq!(visits, mesh.boundary_faces().len());
        assert!(visits < mesh.faces().len(), "interior faces were classified");
    }
}

#[cfg(test)]
mod conditions {
    use super::*;

    #[test]
    fn dirichlet_and_neumann_are_the_degenerate_cases_of_robin() {
        let dirichlet = Dirichlet(|[x, _]: [f64; 2], _: [f64; 2], _: f64| [x * 2.0]);
        assert_eq!(
            BoundaryCondition::<1>::coefficients(&dirichlet),
            ([1.0], [0.0])
        );
        assert_eq!(dirichlet.value([3.0, 0.0], [1.0, 0.0], 0.0), [6.0]);

        let neumann = Neumann(|_: [f64; 2], _: [f64; 2], _: f64| [4.0]);
        assert_eq!(
            BoundaryCondition::<1>::coefficients(&neumann),
            ([0.0], [1.0])
        );
        assert_eq!(neumann.value([0.0, 0.0], [1.0, 0.0], 0.0), [4.0]);
    }

    #[test]
    #[should_panic(expected = "has no boundary condition")]
    fn a_robin_condition_with_both_coefficients_zero_is_rejected() {
        Robin::new([0.0], [0.0], |_: [f64; 2], _: [f64; 2], _: f64| [0.0]);
    }

    /// A condition that fixes `u` is an inflow condition: its ghost is the value
    /// it prescribes, divided through by `alpha` so that a scaled Dirichlet
    /// condition still names the same state.
    #[test]
    fn a_condition_that_fixes_the_solution_puts_the_prescribed_value_in_the_ghost() {
        let dirichlet = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [5.0]);
        assert_eq!(dirichlet.exterior(&[1.0], &[5.0], [1.0, 0.0]), [5.0]);

        // alpha = 2 states 2u = g, so the ghost is g/2.
        let scaled = Robin::new([2.0], [0.0], |_: [f64; 2], _: [f64; 2], _: f64| [5.0]);
        assert_eq!(scaled.exterior(&[1.0], &[5.0], [1.0, 0.0]), [2.5]);
    }

    /// A condition that fixes a flux says nothing about the state, so its ghost
    /// is the interior trace and the face is transparent to whatever the flow
    /// carries out through it.
    #[test]
    fn a_condition_that_fixes_a_flux_puts_the_interior_trace_in_the_ghost() {
        let neumann = Neumann(|_: [f64; 2], _: [f64; 2], _: f64| [9.0]);
        assert_eq!(neumann.exterior(&[1.75], &[9.0], [1.0, 0.0]), [1.75]);

        let robin = Robin::absorbing([3.0], |_: [f64; 2], _: [f64; 2], _: f64| [9.0]);
        assert_eq!(robin.exterior(&[1.75], &[9.0], [1.0, 0.0]), [1.75]);
    }

    /// The residual zeroes the prescribed data when it wants a linear operator
    /// rather than an affine one. The ghost has to follow, or the data it just
    /// suppressed comes back in through the advective flux.
    #[test]
    fn suppressing_the_prescribed_data_suppresses_it_in_the_ghost_too() {
        let dirichlet = Dirichlet(|_: [f64; 2], _: [f64; 2], _: f64| [5.0]);
        assert_eq!(dirichlet.exterior(&[1.0], &[0.0], [1.0, 0.0]), [0.0]);
    }

    /// Variables are independent: a system may fix some components and leave
    /// others to the flow, and each takes its own branch.
    #[test]
    fn each_variable_gets_its_own_ghost() {
        let mixed = Robin::new(
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            |_: [f64; 2], _: [f64; 2], _: f64| [7.0, 8.0, 9.0],
        );
        assert_eq!(
            mixed.exterior(&[1.0, 2.0, 3.0], &[7.0, 8.0, 9.0], [1.0, 0.0]),
            [7.0, 2.0, 9.0]
        );
    }
}
