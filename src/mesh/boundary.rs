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
}
