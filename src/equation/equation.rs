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
//! ## Why the flux is stated in two halves
//!
//! The volume term integrates the total flux and does not care where it came
//! from. The *face* term does: the two halves need different numerical fluxes.
//! A diffusive flux is taken wholly from one side -- the LDG alternating choice,
//! which is what makes it stable with a compact stencil -- while an advective
//! flux must be upwinded, because information along a characteristic only
//! travels one way and averaging it is unconditionally unstable.
//!
//! So an equation states `advective_flux` and `diffusive_flux` separately, and
//! [`Equation::flux`] is provided as their sum for the volume term. An equation
//! with only one of the two leaves the other at its zero default and pays
//! nothing for it.
//!
//! The number of conserved variables is a const generic rather than a runtime
//! length. States are then `[f64; N]` on the stack, monomorphised per equation,
//! with no allocation and no bounds checks in the inner loop. It also makes a
//! wrong-sized state a compile error rather than a panic.

/// A conservation equation with `N` conserved variables.
pub trait Equation<const N: usize> {
    /// The advective part of `J`: the part that depends on `u` and never on
    /// `grad u`. Row `v` is the vector flux of variable `v`.
    ///
    /// Defaults to zero, which is what a purely diffusive equation wants.
    fn advective_flux(&self, _u: &[f64; N], _x: [f64; 2]) -> [[f64; 2]; N] {
        [[0.0; 2]; N]
    }

    /// The diffusive part of `J`: the part that reads the gradient. `q[v]` is
    /// variable `v`'s gradient, recovered as the LDG auxiliary variable.
    ///
    /// Defaults to zero, which is what a purely hyperbolic equation wants.
    fn diffusive_flux(&self, _u: &[f64; N], _q: &[[f64; 2]; N], _x: [f64; 2]) -> [[f64; 2]; N] {
        [[0.0; 2]; N]
    }

    /// The total flux `J`, which is what the volume term integrates.
    ///
    /// Provided, and not intended to be overridden: the face term relies on the
    /// two halves being separable, and an override that returned something other
    /// than their sum would make the volume and face terms disagree about which
    /// equation is being solved.
    fn flux(&self, u: &[f64; N], q: &[[f64; 2]; N], x: [f64; 2]) -> [[f64; 2]; N] {
        let advective = self.advective_flux(u, x);
        let diffusive = self.diffusive_flux(u, q, x);
        let mut total = [[0.0; 2]; N];
        for variable in 0..N {
            total[variable][0] = advective[variable][0] + diffusive[variable][0];
            total[variable][1] = advective[variable][1] + diffusive[variable][1];
        }
        total
    }

    /// The largest speed at which information crosses a face with unit normal
    /// `n`, in the state `u`: `|d(J_adv . n)/du|`.
    ///
    /// This sizes the jump term of the advective numerical flux, and it must be
    /// **exactly** that derivative, not a convenient bound over it. Two reasons,
    /// and the second is the one that bites.
    ///
    /// It must be the flux Jacobian's spectral radius *projected on the normal*,
    /// never the unprojected speed: for linear advection that is `|a . n|` and
    /// not `|a|`, and the two differ everywhere except on faces square to the
    /// flow.
    ///
    /// And it must not be inflated for safety. With the exact value, the
    /// Lax-Friedrichs flux against a boundary ghost state collapses to pure
    /// upwinding -- prescribed data at inflow, the interior trace at outflow --
    /// so an outflow boundary is transparent with no branch anywhere. Any excess
    /// leaves a residue of `(lambda - |dJ.n/du|)(u_interior - u_ghost) / 2`,
    /// which is identically zero on a face whose ghost is its own interior, and
    /// an order-one spurious flux dragging the trace toward the data on a face
    /// where a value was prescribed. That is not a loss of accuracy, it is a
    /// different boundary condition than the one that was asked for.
    ///
    /// It must also exclude any diffusive contribution: the diffusive part gets
    /// its own dissipation, sized from [`diffusivity`](Self::diffusivity).
    ///
    /// Defaults to zero, which disables the advective jump term entirely.
    fn max_wave_speed(&self, _u: &[f64; N], _normal: [f64; 2], _x: [f64; 2]) -> f64 {
        0.0
    }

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
