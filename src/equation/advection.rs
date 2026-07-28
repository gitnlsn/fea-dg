//! Linear advection, as an instance of the generic flux.
//!
//! ```text
//! du/dt + div (a u) = s
//! ```
//!
//! is `du/dt + div J = s` with `J = a u`, so like Poisson it needs no special
//! case in the framework -- only a flux, which here is the solution scaled by a
//! constant velocity.
//!
//! It is the simplest equation with a *direction*, and that is what it is for.
//! Every mechanism the hyperbolic path needs -- the upwind numerical flux, the
//! Runge-Kutta stepper, the CFL condition, the slope limiter -- can be checked
//! against it and against an exact solution, because a profile transported by a
//! constant velocity is just that profile translated. Once those are known good,
//! a nonlinear system reuses them and only its flux is new.

use crate::equation::equation::Equation;

/// `du/dt + div (a u) = s`, with the source supplied as a closure of position
/// and time.
///
/// The source takes `t` where [`Poisson`](crate::Poisson)'s does not, because a
/// transient equation has no reason not to and a manufactured solution usually
/// needs it.
#[derive(Debug, Clone, Copy)]
pub struct LinearAdvection<S> {
    /// The transport velocity `a`. Constant; a spatially varying one would be a
    /// different implementation of the same trait, and nothing above would
    /// notice -- though a divergence-free one would be the only kind for which
    /// this conservative form and the advective form `du/dt + a . grad u` agree.
    pub velocity: [f64; 2],
    /// `s(x, t)`.
    pub source: S,
}

/// Transport with no source, which is what every benchmark here uses.
///
/// Named as its own type for the same reason [`Laplace`](crate::Laplace) is:
/// `Transport::new(a)` states that there is no source, where a closure returning
/// zero would only imply it.
pub type Transport = LinearAdvection<fn([f64; 2], f64) -> f64>;

impl Transport {
    /// # Panics
    /// If either velocity component is not finite. A non-finite velocity makes
    /// every wave speed, and with it every time step, non-finite -- and the run
    /// then produces `NaN` everywhere rather than failing.
    pub fn new(velocity: [f64; 2]) -> Self {
        LinearAdvection::with_source(velocity, |_, _| 0.0)
    }
}

impl<S> LinearAdvection<S>
where
    S: Fn([f64; 2], f64) -> f64,
{
    /// # Panics
    /// If either velocity component is not finite.
    pub fn with_source(velocity: [f64; 2], source: S) -> Self {
        assert!(
            velocity[0].is_finite() && velocity[1].is_finite(),
            "the transport velocity must be finite, got {velocity:?}"
        );
        LinearAdvection { velocity, source }
    }

    /// `|a|`, the fastest the profile moves in any direction.
    ///
    /// Not what the numerical flux wants -- that is the *normal* speed, which is
    /// this projected onto a face and is smaller everywhere except on faces
    /// square to the flow. It is what a global time-step estimate wants, since a
    /// bound over every face has to hold on the one most square to the flow.
    pub fn speed(&self) -> f64 {
        self.velocity[0].hypot(self.velocity[1])
    }
}

impl<S> Equation<1> for LinearAdvection<S>
where
    S: Fn([f64; 2], f64) -> f64,
{
    fn advective_flux(&self, u: &[f64; 1], _x: [f64; 2]) -> [[f64; 2]; 1] {
        [[self.velocity[0] * u[0], self.velocity[1] * u[0]]]
    }

    fn source(&self, x: [f64; 2], t: f64) -> [f64; 1] {
        [(self.source)(x, t)]
    }

    /// `|a . n|`: the flux is `a u`, so `d(J . n)/du` is `a . n`.
    ///
    /// The projection is the whole point. `|a|` would be a perfectly valid
    /// *bound* on the wave speed and would give a stable, convergent scheme --
    /// and would silently impose the wrong condition on any outflow boundary
    /// carrying prescribed data, because the excess over `|a . n|` multiplies
    /// the difference between the interior trace and that data.
    fn max_wave_speed(&self, _u: &[f64; 1], normal: [f64; 2], _x: [f64; 2]) -> f64 {
        (self.velocity[0] * normal[0] + self.velocity[1] * normal[1]).abs()
    }

    /// Zero: there is no diffusive flux, so there is nothing for an interface
    /// penalty to dominate. A penalty here would be pure added dissipation, and
    /// `LdgOperator` sizes it from this, so returning zero switches it off.
    fn diffusivity(&self) -> f64 {
        0.0
    }

    /// The flux never reads `q`, so the auxiliary solve is pure cost.
    fn needs_gradient(&self) -> bool {
        false
    }
}

#[cfg(test)]
mod flux {
    use super::*;

    #[test]
    fn the_advective_flux_is_the_velocity_scaled_by_the_solution() {
        let equation = Transport::new([2.0, -3.0]);
        assert_eq!(equation.advective_flux(&[4.0], [0.0, 0.0]), [[8.0, -12.0]]);
    }

    #[test]
    fn the_total_flux_is_the_advective_flux_since_there_is_no_diffusive_one() {
        let equation = Transport::new([2.0, -3.0]);
        assert_eq!(
            equation.flux(&[4.0], &[[9.0, 9.0]], [0.0, 0.0]),
            [[8.0, -12.0]]
        );
        assert_eq!(
            equation.diffusive_flux(&[4.0], &[[9.0, 9.0]], [0.0, 0.0]),
            [[0.0, 0.0]]
        );
    }

    /// The contract that keeps an outflow boundary transparent. Checked on a
    /// normal deliberately not aligned with the velocity, where `|a . n|` and
    /// `|a|` differ -- with an aligned normal the two agree and the test would
    /// pass against the wrong implementation.
    #[test]
    fn the_normal_wave_speed_is_the_velocity_projected_on_the_normal_not_its_magnitude() {
        let equation = Transport::new([3.0, 4.0]);
        assert_eq!(equation.speed(), 5.0);

        // n = (1, 0): a . n = 3, well short of |a| = 5.
        assert_eq!(equation.max_wave_speed(&[1.0], [1.0, 0.0], [0.0, 0.0]), 3.0);
        // n = (0, -1): a . n = -4, and the speed is its magnitude.
        assert_eq!(equation.max_wave_speed(&[1.0], [0.0, -1.0], [0.0, 0.0]), 4.0);
        // A normal square to the flow carries nothing across.
        let across = [-4.0 / 5.0, 3.0 / 5.0];
        assert!(equation.max_wave_speed(&[1.0], across, [0.0, 0.0]).abs() < 1e-15);
    }

    /// The speed cannot depend on the state -- the flux is linear in it -- and a
    /// scheme that let it would size its jump term differently on the two sides
    /// of a face for no reason.
    #[test]
    fn the_wave_speed_does_not_depend_on_the_state() {
        let equation = Transport::new([1.0, 2.0]);
        let normal = [0.6, -0.8];
        let first = equation.max_wave_speed(&[0.0], normal, [0.0, 0.0]);
        let second = equation.max_wave_speed(&[1e6], normal, [0.0, 0.0]);
        assert_eq!(first, second);
    }

    #[test]
    fn transport_has_no_source_and_no_diffusivity() {
        let equation = Transport::new([1.0, 1.0]);
        assert_eq!(equation.source([3.0, 4.0], 7.0), [0.0]);
        assert_eq!(equation.diffusivity(), 0.0);
        assert!(!equation.needs_gradient());
    }

    #[test]
    fn the_source_closure_is_sampled_in_physical_coordinates_and_time() {
        let equation = LinearAdvection::with_source([1.0, 0.0], |[x, y], t| x * 10.0 + y + 100.0 * t);
        assert_eq!(equation.source([2.0, 3.0], 0.5), [73.0]);
    }

    #[test]
    #[should_panic(expected = "velocity must be finite")]
    fn a_non_finite_velocity_is_rejected() {
        Transport::new([f64::NAN, 0.0]);
    }
}
