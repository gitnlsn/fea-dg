//! The Poisson equation, as an instance of the generic flux.
//!
//! ```text
//! -div (k grad u) = s
//! ```
//!
//! is the steady state of `du/dt + div J = s` with `J = -k grad u`, so it needs
//! no special case in the framework -- only a flux that returns the negated
//! gradient. The conductivity `k` is constant; a spatially varying one would be
//! a different implementation of the same trait, and the solver would not
//! notice.

use crate::equation::equation::Equation;

/// `-div (k grad u) = s`, with the source supplied as a closure.
///
/// The source is a closure rather than a stored field because the benchmark
/// problems state it analytically -- `2 pi^2 sin(pi x) sin(pi y)` -- and
/// sampling it at quadrature points directly avoids the projection error that
/// storing it modally would introduce into the very rate the benchmark measures.
#[derive(Debug, Clone, Copy)]
pub struct Poisson<S> {
    /// The diffusion coefficient `k`. Must be positive; a zero or negative
    /// conductivity makes the operator indefinite and the problem ill-posed.
    pub conductivity: f64,
    /// `s(x)`.
    pub source: S,
}

impl<S> Poisson<S>
where
    S: Fn([f64; 2]) -> f64,
{
    /// Unit conductivity, the form every benchmark in this crate uses.
    pub fn new(source: S) -> Self {
        Poisson {
            conductivity: 1.0,
            source,
        }
    }

    /// An explicit conductivity.
    ///
    /// # Panics
    /// If `conductivity` is not strictly positive.
    pub fn with_conductivity(conductivity: f64, source: S) -> Self {
        assert!(
            conductivity > 0.0,
            "conductivity must be positive, got {conductivity}"
        );
        Poisson {
            conductivity,
            source,
        }
    }
}

impl<S> Equation<1> for Poisson<S>
where
    S: Fn([f64; 2]) -> f64,
{
    fn diffusive_flux(&self, _u: &[f64; 1], q: &[[f64; 2]; 1], _x: [f64; 2]) -> [[f64; 2]; 1] {
        [[-self.conductivity * q[0][0], -self.conductivity * q[0][1]]]
    }

    fn source(&self, x: [f64; 2], _t: f64) -> [f64; 1] {
        [(self.source)(x)]
    }

    fn diffusivity(&self) -> f64 {
        self.conductivity
    }
}

/// Laplace's equation: Poisson with no source.
///
/// Named separately because the L-shaped benchmark is harmonic, and writing
/// `Laplace::new()` states that where a closure returning zero would only imply
/// it.
#[derive(Debug, Clone, Copy)]
pub struct Laplace {
    pub conductivity: f64,
}

impl Laplace {
    pub fn new() -> Self {
        Laplace { conductivity: 1.0 }
    }
}

/// Written out rather than derived: a derived `Default` would give a zero
/// conductivity, which is not a weaker version of this equation but a different
/// and degenerate one -- the operator loses its definiteness entirely.
impl Default for Laplace {
    fn default() -> Self {
        Laplace::new()
    }
}

impl Equation<1> for Laplace {
    fn diffusive_flux(&self, _u: &[f64; 1], q: &[[f64; 2]; 1], _x: [f64; 2]) -> [[f64; 2]; 1] {
        [[-self.conductivity * q[0][0], -self.conductivity * q[0][1]]]
    }

    fn diffusivity(&self) -> f64 {
        self.conductivity
    }
}

#[cfg(test)]
mod flux {
    use super::*;

    #[test]
    fn the_poisson_flux_is_the_negated_gradient() {
        let equation = Poisson::new(|_| 0.0);
        let flux = equation.flux(&[3.0], &[[2.0, -5.0]], [0.0, 0.0]);
        assert_eq!(flux, [[-2.0, 5.0]]);
    }

    #[test]
    fn conductivity_scales_the_flux_and_the_penalty_scale_together() {
        let equation = Poisson::with_conductivity(7.0, |_| 0.0);
        assert_eq!(equation.flux(&[0.0], &[[1.0, 0.0]], [0.0, 0.0]), [[-7.0, 0.0]]);
        assert_eq!(equation.diffusivity(), 7.0);
    }

    #[test]
    fn the_source_closure_is_sampled_in_physical_coordinates() {
        let equation = Poisson::new(|[x, y]| x * 10.0 + y);
        assert_eq!(equation.source([2.0, 3.0], 0.0), [23.0]);
    }

    #[test]
    fn laplace_has_no_source() {
        assert_eq!(Laplace::new().source([1.0, 2.0], 0.0), [0.0]);
    }

    /// A diffusive equation leaves the advective half at its default, so the
    /// total flux the volume term integrates is exactly the diffusive one. This
    /// is what makes the split a refactor rather than a change of equation.
    #[test]
    fn the_total_flux_of_a_purely_diffusive_equation_is_its_diffusive_flux() {
        let equation = Poisson::with_conductivity(3.0, |_| 0.0);
        let q = [[2.0, -5.0]];
        assert_eq!(
            equation.flux(&[1.5], &q, [0.3, 0.7]),
            equation.diffusive_flux(&[1.5], &q, [0.3, 0.7])
        );
        assert_eq!(equation.advective_flux(&[1.5], [0.3, 0.7]), [[0.0, 0.0]]);
    }

    /// No advective flux means no characteristic to upwind along, so the
    /// numerical flux gets no jump term. A non-zero speed here would add
    /// dissipation to an equation that never asked for any.
    #[test]
    fn a_diffusive_equation_carries_no_advective_wave_speed() {
        let equation = Poisson::new(|_| 0.0);
        assert_eq!(equation.max_wave_speed(&[1.0], [0.6, -0.8], [0.0, 0.0]), 0.0);
        assert_eq!(Laplace::new().max_wave_speed(&[1.0], [1.0, 0.0], [0.0, 0.0]), 0.0);
    }

    #[test]
    #[should_panic(expected = "conductivity must be positive")]
    fn a_non_positive_conductivity_is_rejected() {
        Poisson::with_conductivity(0.0, |_| 0.0);
    }
}
