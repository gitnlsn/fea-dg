//! Local Discontinuous Galerkin solver for a generic conservation equation.
//!
//! The equation solved is
//!
//! ```text
//! du/dt + div J(u, grad u, x) = s(x, t)
//! ```
//!
//! where `J` is supplied by the caller. Choosing it recovers the equations of
//! interest: `J = a*u` is advection, `J = -grad u` is the heat equation, and the
//! steady state of the latter is Poisson. The framework applies one weak form,
//! the same for every choice:
//!
//! ```text
//! d/dt int_K u phi_m  +  oint_dK phi_m Jhat . n  =  int_K J . grad phi_m  +  int_K s phi_m
//! ```
//!
//! Three choices shape everything below.
//!
//! 1. **LDG** for the diffusive part. The auxiliary variable `q = grad u` is
//!    recovered by the *same* weak form as `u`, so advective and diffusive
//!    fluxes go down one code path. Interior penalty would have needed a
//!    separate, non-generic path for diffusion.
//! 2. **A modal, orthonormal (Dubiner) basis** on straight-sided triangles. The
//!    mass matrix is then `detJ * I`, so inverting it -- twice per operator
//!    application, once for `q` and once for `u` -- is a scalar divide. That is
//!    why this crate needs no linear algebra library, which matters because the
//!    workspace deliberately removed `nalgebra` and the library half must keep
//!    building for `wasm32-unknown-unknown`.
//! 3. **Affine elements.** The geometric Jacobian is constant per element, so a
//!    single reference-element table of basis values and gradients at quadrature
//!    points serves every element in the mesh.
//!
//! This first increment solves the steady case only. Transient time stepping and
//! solid stress-strain are later additions to the same [`Equation`] trait, not
//! rewrites of it.

pub mod reference {
    pub mod dubiner;
    pub mod element;
    pub mod jacobi;
    pub mod quadrature;
}

pub mod mesh {
    pub mod boundary;
    pub mod dg_mesh;
    pub mod faces;
    pub mod flat_mesh;
}

pub mod equation {
    pub mod equation;
    pub mod poisson;
}

pub mod solver {
    pub mod cg;
    pub mod driver;
    pub mod gradient;
    pub mod residual;
    pub mod solution;
}

pub use crate::solver::{
    cg::CgReport,
    driver::{solve_steady, SteadyOptions},
    residual::LdgOperator,
    solution::Solution,
};

pub use crate::equation::{
    equation::Equation,
    poisson::{Laplace, Poisson},
};
pub use crate::mesh::{
    boundary::{BoundaryCondition, BoundaryMap, Dirichlet, Neumann, Robin},
    dg_mesh::{DgMesh, ElementGeometry, MeshError},
    faces::Face,
};
pub use crate::reference::element::ReferenceElement;
