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
//! Transient time stepping and solid stress-strain were later additions to the
//! same [`Equation`] trait rather than rewrites of it, which is the claim the
//! design was making and the only way to check it was to make them: the
//! hyperbolic path added a numerical flux and a time integrator, and
//! [`LinearElasticity`] added nothing at all beyond a flux -- it is the first
//! equation whose flux couples its variables, and the assembly did not notice.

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
    pub mod advection;
    pub mod elasticity;
    pub mod equation;
    pub mod euler;
    pub mod poisson;
}

pub mod solver {
    pub mod cg;
    pub mod driver;
    pub mod gradient;
    pub mod limiter;
    pub mod residual;
    pub mod solution;
    pub mod transient;
}

pub use crate::solver::{
    cg::{CgReport, NullSpace},
    driver::{rigid_body_modes, solve_steady, solve_steady_with_null_space, SteadyOptions},
    residual::LdgOperator,
    limiter::{Positivity, PositivityLimiter, SlopeLimiter},
    solution::Solution,
    transient::{
        no_limiting, solve_transient, stable_time_step, TransientOptions, TransientReport,
    },
};

pub use crate::equation::{
    advection::{LinearAdvection, Transport},
    elasticity::{free_surface, roller, LinearElasticity, PlaneState, Traction},
    euler::{Euler, Inflow, Outflow, Primitive, Regime, SlipWall, SteadyInflow},
    equation::Equation,
    poisson::{Laplace, Poisson},
};
pub use crate::mesh::{
    boundary::{
        BoundaryCondition, BoundaryMap, Dirichlet, Neumann, Robin, SupersonicInflow, Transmissive,
    },
    dg_mesh::{DgMesh, ElementGeometry, MeshError},
    faces::Face,
};
pub use crate::reference::element::ReferenceElement;
