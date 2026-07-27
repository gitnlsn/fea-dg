//! The equation the solver is generic over.
//!
//! Everything this crate discretises has the form
//!
//! ```text
//! du/dt + div J(u, grad u, x) = s(x, t)
//! ```
//!
//! and the only thing an equation supplies is `J`. That is the whole
//! abstraction: choosing `J = a u` gives advection, `J = -k grad u` gives
//! diffusion, `J = a u - k grad u` gives advection-diffusion, and the steady
//! state of the diffusive case is Poisson.
//!
//! `grad u` reaches the flux as the LDG auxiliary variable `q`, which is
//! recovered by the *same* weak form as `u` itself. That is why a diffusive flux
//! needs no separate machinery here: by the time `flux` is called, `q` is just
//! another value at a quadrature point.
//!
//! The number of conserved variables is a const generic rather than a runtime
//! length. States are then `[f64; N]` on the stack, monomorphised per equation,
//! with no allocation and no bounds checks in the inner loop. It also makes a
//! wrong-sized state a compile error rather than a panic.

/// A conservation equation with `N` conserved variables.
pub trait Equation<const N: usize> {
    /// The flux `J`. Row `v` is the vector flux of variable `v`; `q[v]` is that
    /// variable's gradient.
    fn flux(&self, u: &[f64; N], q: &[[f64; 2]; N], x: [f64; 2]) -> [[f64; 2]; N];

    /// The source `s`. Defaults to zero, which is what a pure transport or a
    /// harmonic problem wants.
    fn source(&self, _x: [f64; 2], _t: f64) -> [f64; N] {
        [0.0; N]
    }

    /// Diffusive scale, used to size the LDG interface penalty.
    ///
    /// The penalty must dominate the diffusive flux to keep the operator
    /// positive definite, and it scales with the same coefficient. An equation
    /// with no diffusive part returns zero and gets no penalty, since penalising
    /// jumps in a purely hyperbolic problem would add dissipation the scheme did
    /// not ask for.
    fn diffusivity(&self) -> f64;

    /// Whether `flux` reads `q` at all.
    ///
    /// When it does not, the auxiliary solve is pure cost -- an extra `2N`
    /// fields recovered, stored, and thrown away -- so the residual skips it.
    /// Defaults to the diffusive case, since that is what this increment
    /// implements; a purely advective equation overrides it.
    fn needs_gradient(&self) -> bool {
        true
    }
}
