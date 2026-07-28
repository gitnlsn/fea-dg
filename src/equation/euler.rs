//! The compressible Euler equations: air, and what a shock in it does.
//!
//! ```text
//! d/dt (rho, rho u, rho v, E) + div F = 0
//! ```
//!
//! with
//!
//! ```text
//! F = [ rho u          , rho v           ]
//!     [ rho u^2 + p    , rho u v         ]
//!     [ rho u v        , rho v^2 + p     ]
//!     [ u (E + p)      , v (E + p)       ]
//! ```
//!
//! and the ideal-gas closure `p = (gamma - 1)(E - rho |v|^2 / 2)`. There is no
//! diffusive part at all, so the auxiliary solve is skipped and the interface
//! penalty is switched off; the whole numerical content is the flux and the
//! upwinding of it.
//!
//! ## Conserved, not primitive
//!
//! The state carried is `(rho, rho u, rho v, E)`, never `(rho, u, v, p)`, and
//! that is not a matter of taste. A conservation law's weak form is only a
//! conservation law in the conserved variables: integrating the primitive form
//! across a shock gives the wrong jump conditions, so a scheme written in
//! primitive variables converges smoothly and confidently to a shock moving at
//! the wrong speed.
//!
//! Primitive variables are how a *user* states a problem, so they are what
//! [`Primitive`] is for, and the conversion happens once at the boundary of this
//! module rather than anywhere inside the loop.
//!
//! ## The wave speed
//!
//! `|v . n| + c`, with `c = sqrt(gamma p / rho)` the sound speed. Unlike linear
//! advection this genuinely varies with the state, which is what makes the
//! numerical flux *local* Lax-Friedrichs: the two sides of a face can disagree
//! about how fast information is travelling, and across a shock they disagree by
//! a lot.
//!
//! It is also why the time step is recomputed every step rather than once.

use crate::equation::equation::Equation;
use crate::mesh::boundary::BoundaryCondition;

/// The ratio of specific heats for dry air at ordinary temperatures.
pub const AIR: f64 = 1.4;

/// A floor on density and pressure.
///
/// Not a physical quantity -- it is the smallest value the arithmetic can carry
/// without the sound speed losing all its significant digits. States are kept
/// above it by the positivity limiter, and reaching it means the solution has
/// already gone wrong.
pub const VACUUM: f64 = 1e-13;

/// A gas state as a person would state it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Primitive {
    pub density: f64,
    pub velocity: [f64; 2],
    pub pressure: f64,
}

impl Primitive {
    pub fn at_rest(density: f64, pressure: f64) -> Self {
        Primitive {
            density,
            velocity: [0.0, 0.0],
            pressure,
        }
    }

    /// Whether this state is physically meaningful. A solver that reaches a
    /// state failing this has already failed.
    pub fn is_admissible(&self) -> bool {
        self.density > 0.0
            && self.pressure > 0.0
            && self.density.is_finite()
            && self.pressure.is_finite()
            && self.velocity.iter().all(|component| component.is_finite())
    }
}

/// `d/dt U + div F(U) = 0` for an ideal gas.
#[derive(Debug, Clone, Copy)]
pub struct Euler {
    /// Ratio of specific heats. Must exceed 1; at `gamma = 1` the pressure
    /// vanishes identically and the system stops being hyperbolic.
    pub gamma: f64,
}

impl Default for Euler {
    fn default() -> Self {
        Euler::air()
    }
}

impl Euler {
    /// Air.
    pub fn air() -> Self {
        Euler { gamma: AIR }
    }

    /// # Panics
    /// If `gamma` is not finite or does not exceed 1.
    pub fn new(gamma: f64) -> Self {
        assert!(
            gamma > 1.0 && gamma.is_finite(),
            "the ratio of specific heats must be finite and exceed 1, got {gamma}"
        );
        Euler { gamma }
    }

    /// Velocity, from momentum and density.
    #[inline]
    pub fn velocity(&self, state: &[f64; 4]) -> [f64; 2] {
        [state[1] / state[0], state[2] / state[0]]
    }

    /// `p = (gamma - 1)(E - rho |v|^2 / 2)`.
    ///
    /// Computed from the momentum directly rather than from the velocity, so it
    /// takes one divide rather than two and does not lose precision squaring a
    /// quotient.
    #[inline]
    pub fn pressure(&self, state: &[f64; 4]) -> f64 {
        let kinetic = 0.5 * (state[1] * state[1] + state[2] * state[2]) / state[0];
        (self.gamma - 1.0) * (state[3] - kinetic)
    }

    /// `c = sqrt(gamma p / rho)`.
    ///
    /// Returns `NaN` on an inadmissible state rather than clamping. Clamping
    /// would let a solver that had already produced negative pressure carry on
    /// producing plausible-looking numbers, which is the one outcome worse than
    /// stopping.
    #[inline]
    pub fn sound_speed(&self, state: &[f64; 4]) -> f64 {
        (self.gamma * self.pressure(state) / state[0]).sqrt()
    }

    /// Total energy per unit volume from a primitive state.
    #[inline]
    pub fn energy(&self, primitive: &Primitive) -> f64 {
        let speed_squared =
            primitive.velocity[0] * primitive.velocity[0] + primitive.velocity[1] * primitive.velocity[1];
        primitive.pressure / (self.gamma - 1.0) + 0.5 * primitive.density * speed_squared
    }

    /// Conserved variables from primitive ones.
    pub fn conserved(&self, primitive: &Primitive) -> [f64; 4] {
        [
            primitive.density,
            primitive.density * primitive.velocity[0],
            primitive.density * primitive.velocity[1],
            self.energy(primitive),
        ]
    }

    /// Primitive variables from conserved ones.
    pub fn primitive(&self, state: &[f64; 4]) -> Primitive {
        Primitive {
            density: state[0],
            velocity: self.velocity(state),
            pressure: self.pressure(state),
        }
    }

    /// Mach number, `|v| / c`. What a shock picture is usually read in.
    pub fn mach(&self, state: &[f64; 4]) -> f64 {
        let [u, v] = self.velocity(state);
        u.hypot(v) / self.sound_speed(state)
    }

    /// Whether a conserved state is physically meaningful.
    pub fn is_admissible(&self, state: &[f64; 4]) -> bool {
        state[0] > 0.0
            && state.iter().all(|value| value.is_finite())
            && self.pressure(state) > 0.0
    }
}

impl Equation<4> for Euler {
    fn advective_flux(&self, state: &[f64; 4], _x: [f64; 2]) -> [[f64; 2]; 4] {
        let [u, v] = self.velocity(state);
        let pressure = self.pressure(state);
        let enthalpy_flow = state[3] + pressure;

        [
            [state[1], state[2]],
            [state[1] * u + pressure, state[1] * v],
            [state[2] * u, state[2] * v + pressure],
            [enthalpy_flow * u, enthalpy_flow * v],
        ]
    }

    /// `|v . n| + c`: the fastest of the three characteristic speeds
    /// `v . n - c`, `v . n` and `v . n + c`, in magnitude.
    fn max_wave_speed(&self, state: &[f64; 4], normal: [f64; 2], _x: [f64; 2]) -> f64 {
        let [u, v] = self.velocity(state);
        (u * normal[0] + v * normal[1]).abs() + self.sound_speed(state)
    }

    /// No diffusive flux, so no interface penalty. `LdgOperator` sizes the
    /// penalty from this, and a penalty on a purely hyperbolic problem is
    /// dissipation the scheme never asked for.
    fn diffusivity(&self) -> f64 {
        0.0
    }

    fn needs_gradient(&self) -> bool {
        false
    }
}

/// A reflecting wall: gas does not pass through it and does not stick to it.
///
/// The ghost is the interior state with its **normal** velocity reversed and
/// everything else kept -- density, pressure, and the tangential velocity. The
/// numerical flux across such a pair then carries no mass and no energy, and
/// carries momentum only through the pressure, which is exactly what a wall
/// does.
///
/// Stating it as a ghost rather than as a constraint is what makes it work at
/// all. `alpha u + beta (J . n) = g` cannot express reflection: the condition is
/// on the *relation between* components of the state, and that form has no way
/// to say so. The coefficients here are the inert ones -- they make the
/// diffusive branch of the boundary flux contribute exactly zero, which for an
/// equation with no diffusive flux it does anyway.
#[derive(Debug, Clone, Copy, Default)]
pub struct SlipWall;

impl BoundaryCondition<4> for SlipWall {
    fn coefficients(&self) -> ([f64; 4], [f64; 4]) {
        ([0.0; 4], [1.0; 4])
    }

    fn value(&self, _x: [f64; 2], _normal: [f64; 2], _t: f64) -> [f64; 4] {
        [0.0; 4]
    }

    fn exterior(&self, interior: &[f64; 4], _prescribed: &[f64; 4], normal: [f64; 2]) -> [f64; 4] {
        // Reflect the momentum about the wall: m -> m - 2 (m . n) n. The speed
        // is unchanged, so the kinetic energy is too, so the pressure implied by
        // the unchanged total energy is also unchanged -- which is why only the
        // two momentum components move.
        let normal_momentum = interior[1] * normal[0] + interior[2] * normal[1];
        [
            interior[0],
            interior[1] - 2.0 * normal_momentum * normal[0],
            interior[2] - 2.0 * normal_momentum * normal[1],
            interior[3],
        ]
    }
}

/// How many characteristics cross a boundary face, and which way.
///
/// A hyperbolic boundary is well posed exactly when the number of conditions
/// imposed equals the number of characteristics *entering* the domain. For 2D
/// Euler the four speeds are `u_n - c`, `u_n`, `u_n` and `u_n + c`, so the count
/// depends on where `u_n` sits relative to `±c` -- and that is a property of the
/// flow, not of the boundary, so it can change during a run and is decided per
/// face at every evaluation rather than once by the user.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Regime {
    /// Every characteristic enters: the whole state is prescribed.
    SupersonicInflow,
    /// Three enter, one leaves: three components prescribed, one from inside.
    SubsonicInflow,
    /// One enters, three leave: one component prescribed, three from inside.
    SubsonicOutflow,
    /// Every characteristic leaves: nothing may be prescribed.
    SupersonicOutflow,
}

impl Euler {
    /// Which regime a face is in, from the interior state and the outward normal.
    pub fn regime(&self, interior: &[f64; 4], normal: [f64; 2]) -> Regime {
        let [u, v] = self.velocity(interior);
        let normal_speed = u * normal[0] + v * normal[1];
        let sound = self.sound_speed(interior);

        if normal_speed <= -sound {
            Regime::SupersonicInflow
        } else if normal_speed < 0.0 {
            Regime::SubsonicInflow
        } else if normal_speed < sound {
            Regime::SubsonicOutflow
        } else {
            Regime::SupersonicOutflow
        }
    }
}

/// Gas entering the domain, at a state that may vary with time.
///
/// One condition covering both inflow regimes, because which one applies is
/// decided by the flow rather than by the person stating the problem -- and a
/// user who has to pick correctly between "supersonic inflow" and "subsonic
/// inflow" is being asked to know the answer before the run.
///
/// * **Supersonic** (`u_n <= -c`): every characteristic enters, so the whole
///   target state is taken.
/// * **Subsonic** (`-c < u_n < 0`): one characteristic leaves, so only three
///   components may be prescribed. Density and velocity are taken from the
///   target and **pressure from the interior**. Prescribing pressure as well
///   would over-determine the boundary; the scheme would stay stable and the
///   solution near it would not be the one that was asked for.
///
/// The coefficients are Dirichlet-shaped so that `value` carries the target and
/// the residual's diffusive branch contributes exactly zero -- which for an
/// equation with no diffusive flux and no interface penalty it does anyway.
///
/// Time dependence needs nothing new: [`BoundaryCondition::value`] already takes
/// `t`, the residual advances its clock once per Runge-Kutta stage, and
/// `exterior` receives the value already evaluated at that stage's time.
pub struct Inflow<F> {
    pub gas: Euler,
    /// The state to admit, as a function of position, outward normal and time.
    pub target: F,
}

impl<F> Inflow<F>
where
    F: Fn([f64; 2], [f64; 2], f64) -> Primitive,
{
    pub fn new(gas: Euler, target: F) -> Self {
        Inflow { gas, target }
    }
}

/// A steady inflow, which is what most problems want.
pub type SteadyInflow = Inflow<fn([f64; 2], [f64; 2], f64) -> Primitive>;

impl<F> BoundaryCondition<4> for Inflow<F>
where
    F: Fn([f64; 2], [f64; 2], f64) -> Primitive,
{
    fn coefficients(&self) -> ([f64; 4], [f64; 4]) {
        ([1.0; 4], [0.0; 4])
    }

    fn value(&self, x: [f64; 2], normal: [f64; 2], t: f64) -> [f64; 4] {
        self.gas.conserved(&(self.target)(x, normal, t))
    }

    fn exterior(&self, interior: &[f64; 4], prescribed: &[f64; 4], normal: [f64; 2]) -> [f64; 4] {
        match self.gas.regime(interior, normal) {
            // Everything enters, so everything is stated.
            Regime::SupersonicInflow => *prescribed,

            // One characteristic leaves and carries the pressure out with it.
            Regime::SubsonicInflow | Regime::SubsonicOutflow => {
                let target = self.gas.primitive(prescribed);
                self.gas.conserved(&Primitive {
                    density: target.density,
                    velocity: target.velocity,
                    pressure: self.gas.pressure(interior),
                })
            }

            // The flow is leaving faster than sound through a face that was
            // called an inflow. Nothing may be imposed, and imposing anything
            // would be a wrong condition rather than an inaccurate one.
            Regime::SupersonicOutflow => *interior,
        }
    }
}

/// Gas leaving the domain, against a prescribed back pressure.
///
/// The condition [`Transmissive`](crate::mesh::boundary::Transmissive) should
/// have been, and the reason it exists. Extrapolating every component is exact
/// only where the flow leaves faster than sound; below that one characteristic
/// runs back into the domain, receives no condition, and the mismatch reflects
/// off the "open" edge as a wave travelling back in.
///
/// * **Supersonic** (`u_n >= c`): nothing may be prescribed, so the ghost is the
///   interior trace and this is exactly `Transmissive`.
/// * **Subsonic** (`0 <= u_n < c`): one characteristic enters. The ghost is
///   built from three quantities carried *out* along the leaving characteristics
///   -- the entropy, the outgoing Riemann invariant and the tangential velocity
///   -- together with the one prescribed pressure:
///
/// ```text
/// s     = p_int / rho_int^gamma           R+    = u_n_int + 2 c_int / (gamma - 1)
/// rho_g = (p_back / s)^(1/gamma)          c_g   = sqrt(gamma p_back / rho_g)
/// u_n_g = R+ - 2 c_g / (gamma - 1)        v_t_g = v_t_int
/// ```
///
/// Merely overwriting the pressure on an extrapolated state would be the naive
/// version, and it still reflects: it discards `R+`, which is precisely the
/// information the outgoing acoustic wave carries. Carrying it is what makes the
/// boundary non-reflecting to first order.
#[derive(Debug, Clone, Copy)]
pub struct Outflow {
    pub gas: Euler,
    /// The static pressure held just outside the boundary.
    pub pressure: f64,
}

impl Outflow {
    /// # Panics
    /// If the back pressure is not positive and finite. A non-positive pressure
    /// is not a gas, and the ghost construction takes its logarithm by way of a
    /// fractional power.
    pub fn new(gas: Euler, pressure: f64) -> Self {
        assert!(
            pressure > 0.0 && pressure.is_finite(),
            "an outflow needs a positive, finite back pressure, got {pressure}"
        );
        Outflow { gas, pressure }
    }
}

impl BoundaryCondition<4> for Outflow {
    fn coefficients(&self) -> ([f64; 4], [f64; 4]) {
        ([0.0; 4], [1.0; 4])
    }

    fn value(&self, _x: [f64; 2], _normal: [f64; 2], _t: f64) -> [f64; 4] {
        [0.0; 4]
    }

    fn exterior(&self, interior: &[f64; 4], _prescribed: &[f64; 4], normal: [f64; 2]) -> [f64; 4] {
        let gamma = self.gas.gamma;
        let regime = self.gas.regime(interior, normal);

        if matches!(
            regime,
            Regime::SupersonicOutflow | Regime::SupersonicInflow
        ) {
            // Leaving faster than sound: nothing to say. Or entering faster than
            // sound through a face called an outflow, which is a mis-stated
            // problem -- returning the interior keeps the run finite and lets
            // the picture show what happened, rather than inventing a state
            // from a back pressure that cannot apply.
            return *interior;
        }

        let inside = self.gas.primitive(interior);
        let sound = self.gas.sound_speed(interior);
        let normal_speed = inside.velocity[0] * normal[0] + inside.velocity[1] * normal[1];

        // Entropy and the outgoing invariant, both carried out of the domain.
        let entropy = inside.pressure / inside.density.powf(gamma);
        let outgoing = normal_speed + 2.0 * sound / (gamma - 1.0);

        let density = (self.pressure / entropy).powf(1.0 / gamma);
        let ghost_sound = (gamma * self.pressure / density).sqrt();
        let ghost_normal_speed = outgoing - 2.0 * ghost_sound / (gamma - 1.0);

        // Tangential velocity is unchanged: it rides the entropy characteristic,
        // which is also leaving.
        let change = ghost_normal_speed - normal_speed;
        let velocity = [
            inside.velocity[0] + change * normal[0],
            inside.velocity[1] + change * normal[1],
        ];

        self.gas.conserved(&Primitive {
            density,
            velocity,
            pressure: self.pressure,
        })
    }
}

#[cfg(test)]
mod thermodynamics {
    use super::*;

    fn sample() -> (Euler, Primitive) {
        (
            Euler::air(),
            Primitive {
                density: 1.225,
                velocity: [30.0, -12.0],
                pressure: 101_325.0,
            },
        )
    }

    #[test]
    fn primitive_and_conserved_variables_round_trip() {
        let (gas, primitive) = sample();
        let recovered = gas.primitive(&gas.conserved(&primitive));

        assert!((recovered.density - primitive.density).abs() < 1e-12);
        assert!((recovered.velocity[0] - primitive.velocity[0]).abs() < 1e-12);
        assert!((recovered.velocity[1] - primitive.velocity[1]).abs() < 1e-12);
        assert!(
            (recovered.pressure - primitive.pressure).abs() < 1e-8,
            "pressure came back as {} from {}",
            recovered.pressure,
            primitive.pressure
        );
    }

    /// Gas at rest carries no mass flux and no energy flux; the only thing
    /// crossing a face is pressure, and only into the momentum of the direction
    /// that face faces. This is the whole content of a wall boundary, checked on
    /// the flux itself.
    #[test]
    fn the_flux_of_a_state_at_rest_is_pressure_on_the_momentum_diagonal_only() {
        let gas = Euler::air();
        let state = gas.conserved(&Primitive::at_rest(1.2, 3.4));
        let flux = gas.advective_flux(&state, [0.0, 0.0]);

        assert_eq!(flux[0], [0.0, 0.0], "mass flows in a gas at rest");
        assert_eq!(flux[3], [0.0, 0.0], "energy flows in a gas at rest");
        assert!((flux[1][0] - 3.4).abs() < 1e-12);
        assert!((flux[2][1] - 3.4).abs() < 1e-12);
        assert_eq!(flux[1][1], 0.0);
        assert_eq!(flux[2][0], 0.0);
    }

    #[test]
    fn the_wave_speed_is_the_normal_velocity_plus_the_sound_speed() {
        let gas = Euler::air();
        let primitive = Primitive {
            density: 2.0,
            velocity: [3.0, 4.0],
            pressure: 5.0,
        };
        let state = gas.conserved(&primitive);
        let sound = (1.4 * 5.0 / 2.0f64).sqrt();
        assert!((gas.sound_speed(&state) - sound).abs() < 1e-12);

        // n = (1, 0): v . n = 3.
        assert!((gas.max_wave_speed(&state, [1.0, 0.0], [0.0, 0.0]) - (3.0 + sound)).abs() < 1e-12);
        // n = (0, -1): v . n = -4, and the speed uses its magnitude.
        assert!((gas.max_wave_speed(&state, [0.0, -1.0], [0.0, 0.0]) - (4.0 + sound)).abs() < 1e-12);
    }

    /// The flux must be invariant under rotation: rotating the state and the
    /// frame together gives the rotated flux. A transposed momentum row, or an
    /// `x` used where a `y` was meant, breaks this and nothing else here would
    /// catch it.
    #[test]
    fn the_flux_rotates_with_the_frame() {
        let gas = Euler::air();
        let angle = 0.7f64;
        let (cos, sin) = (angle.cos(), angle.sin());

        let primitive = Primitive {
            density: 1.3,
            velocity: [2.0, -0.5],
            pressure: 4.0,
        };
        let state = gas.conserved(&primitive);
        let rotated_state = gas.conserved(&Primitive {
            velocity: [
                cos * primitive.velocity[0] - sin * primitive.velocity[1],
                sin * primitive.velocity[0] + cos * primitive.velocity[1],
            ],
            ..primitive
        });

        let flux = gas.advective_flux(&state, [0.0, 0.0]);
        let rotated_flux = gas.advective_flux(&rotated_state, [0.0, 0.0]);

        // Scalar rows (mass, energy) rotate as vectors.
        for row in [0usize, 3] {
            let expected = [
                cos * flux[row][0] - sin * flux[row][1],
                sin * flux[row][0] + cos * flux[row][1],
            ];
            for axis in 0..2 {
                assert!(
                    (rotated_flux[row][axis] - expected[axis]).abs() < 1e-10,
                    "row {row}, axis {axis}: {} against {}",
                    rotated_flux[row][axis],
                    expected[axis]
                );
            }
        }

        // The momentum block rotates on both indices: R F R^T.
        let block = [[flux[1][0], flux[1][1]], [flux[2][0], flux[2][1]]];
        let rotation = [[cos, -sin], [sin, cos]];
        let mut expected = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for l in 0..2 {
                        expected[i][j] += rotation[i][k] * block[k][l] * rotation[j][l];
                    }
                }
            }
        }
        for i in 0..2 {
            for j in 0..2 {
                let got = if i == 0 { rotated_flux[1][j] } else { rotated_flux[2][j] };
                assert!(
                    (got - expected[i][j]).abs() < 1e-10,
                    "momentum block ({i},{j}): {got} against {}",
                    expected[i][j]
                );
            }
        }
    }

    #[test]
    fn a_gas_has_no_diffusive_flux_and_does_not_ask_for_the_gradient() {
        let gas = Euler::air();
        let state = gas.conserved(&Primitive::at_rest(1.0, 1.0));
        assert_eq!(gas.diffusivity(), 0.0);
        assert!(!gas.needs_gradient());
        assert_eq!(
            gas.diffusive_flux(&state, &[[1.0, 1.0]; 4], [0.0, 0.0]),
            [[0.0, 0.0]; 4]
        );
        // The total flux is therefore the advective one alone.
        assert_eq!(
            gas.flux(&state, &[[1.0, 1.0]; 4], [0.0, 0.0]),
            gas.advective_flux(&state, [0.0, 0.0])
        );
    }

    #[test]
    fn an_inadmissible_state_is_reported_as_such() {
        let gas = Euler::air();
        assert!(gas.is_admissible(&gas.conserved(&Primitive::at_rest(1.0, 1.0))));
        // Negative density.
        assert!(!gas.is_admissible(&[-1.0, 0.0, 0.0, 1.0]));
        // Positive density, but all the energy is kinetic, so no pressure.
        assert!(!gas.is_admissible(&[1.0, 10.0, 0.0, 50.0]));
    }

    #[test]
    #[should_panic(expected = "must be finite and exceed 1")]
    fn a_ratio_of_specific_heats_at_one_is_rejected() {
        Euler::new(1.0);
    }
}

#[cfg(test)]
mod walls {
    use super::*;

    /// The wall reverses the normal momentum and leaves everything else,
    /// including the tangential momentum -- gas slips along a wall rather than
    /// sticking to it, which is what distinguishes an inviscid wall from a
    /// viscous one.
    #[test]
    fn a_slip_wall_reverses_the_normal_momentum_and_keeps_the_tangential() {
        let gas = Euler::air();
        let state = gas.conserved(&Primitive {
            density: 2.0,
            velocity: [3.0, 5.0],
            pressure: 7.0,
        });

        // A wall facing +x: the x momentum flips, the y momentum does not.
        let ghost = SlipWall.exterior(&state, &[0.0; 4], [1.0, 0.0]);
        assert!((ghost[0] - state[0]).abs() < 1e-15);
        assert!((ghost[1] + state[1]).abs() < 1e-15);
        assert!((ghost[2] - state[2]).abs() < 1e-15);
        assert!((ghost[3] - state[3]).abs() < 1e-15);
    }

    /// Reflection preserves the speed, so it preserves the kinetic energy, so it
    /// preserves the pressure implied by the unchanged total energy. A wall that
    /// changed the pressure would do work on the gas.
    #[test]
    fn a_slip_wall_leaves_the_density_and_pressure_alone() {
        let gas = Euler::air();
        let primitive = Primitive {
            density: 1.4,
            velocity: [-2.0, 6.0],
            pressure: 9.0,
        };
        let state = gas.conserved(&primitive);

        for step in 0..16 {
            let angle = std::f64::consts::TAU * step as f64 / 16.0;
            let normal = [angle.cos(), angle.sin()];
            let ghost = SlipWall.exterior(&state, &[0.0; 4], normal);

            assert!((gas.pressure(&ghost) - gas.pressure(&state)).abs() < 1e-10);
            assert!((ghost[0] - state[0]).abs() < 1e-15);

            // The normal velocity is exactly reversed.
            let [u, v] = gas.velocity(&state);
            let [gu, gv] = gas.velocity(&ghost);
            let before = u * normal[0] + v * normal[1];
            let after = gu * normal[0] + gv * normal[1];
            assert!(
                (after + before).abs() < 1e-12,
                "normal velocity went from {before} to {after}"
            );
        }
    }

    /// Reflecting twice is the identity, which is the cleanest statement that
    /// the reflection is a reflection and not merely something that changes a
    /// sign.
    #[test]
    fn reflecting_twice_returns_the_original_state() {
        let gas = Euler::air();
        let state = gas.conserved(&Primitive {
            density: 1.1,
            velocity: [4.0, -3.0],
            pressure: 2.0,
        });
        let normal = [0.6, 0.8];
        let once = SlipWall.exterior(&state, &[0.0; 4], normal);
        let twice = SlipWall.exterior(&once, &[0.0; 4], normal);

        for variable in 0..4 {
            assert!(
                (twice[variable] - state[variable]).abs() < 1e-12,
                "variable {variable} came back as {} from {}",
                twice[variable],
                state[variable]
            );
        }
    }

    /// The coefficients are the inert ones, so the diffusive branch of the
    /// boundary flux contributes exactly zero and the wall's whole content is
    /// its ghost.
    #[test]
    fn a_slip_wall_prescribes_no_flux_of_its_own() {
        let (alpha, beta) = BoundaryCondition::<4>::coefficients(&SlipWall);
        assert_eq!(alpha, [0.0; 4]);
        assert_eq!(beta, [1.0; 4]);
        assert_eq!(SlipWall.value([0.0, 0.0], [1.0, 0.0], 0.0), [0.0; 4]);
    }
}

#[cfg(test)]
mod openings {
    use super::*;

    const OUT: [f64; 2] = [1.0, 0.0];

    /// A state flowing along `+x` at the given Mach number, at unit density and
    /// pressure.
    fn at_mach(gas: &Euler, mach: f64) -> [f64; 4] {
        let ambient = Primitive::at_rest(1.0, 1.0);
        let sound = gas.sound_speed(&gas.conserved(&ambient));
        gas.conserved(&Primitive {
            velocity: [mach * sound, 0.0],
            ..ambient
        })
    }

    /// The four regimes, in the order `u_n` passes through them. Everything else
    /// in this module is a consequence of getting these boundaries right, and
    /// the two that matter sit at `u_n = 0` and at `|u_n| = c`.
    #[test]
    fn the_regime_follows_the_normal_mach_number() {
        let gas = Euler::air();
        for (mach, expected) in [
            (-2.0, Regime::SupersonicInflow),
            (-1.5, Regime::SupersonicInflow),
            (-0.5, Regime::SubsonicInflow),
            (0.5, Regime::SubsonicOutflow),
            (1.5, Regime::SupersonicOutflow),
            (2.0, Regime::SupersonicOutflow),
        ] {
            let state = at_mach(&gas, mach);
            assert_eq!(
                gas.regime(&state, OUT),
                expected,
                "normal Mach {mach} was read as {:?}",
                gas.regime(&state, OUT)
            );
        }
    }

    /// The regime is about the *normal* Mach number, not the speed: a flow
    /// running along a boundary crosses none of it, however fast it goes.
    #[test]
    fn a_flow_parallel_to_the_boundary_is_a_subsonic_outflow() {
        let gas = Euler::air();
        let state = gas.conserved(&Primitive {
            density: 1.0,
            velocity: [50.0, 0.0],
            pressure: 1.0,
        });
        // Normal along y: the flow crosses nothing.
        assert_eq!(gas.regime(&state, [0.0, 1.0]), Regime::SubsonicOutflow);
    }

    /// Where every characteristic enters, the new condition must be exactly the
    /// old one -- the whole prescribed state, unaltered.
    #[test]
    fn a_supersonic_inflow_takes_the_whole_prescribed_state() {
        let gas = Euler::air();
        let target = Primitive {
            density: 2.0,
            velocity: [-4.0, 0.5],
            pressure: 3.0,
        };
        let inflow = Inflow::new(gas, move |_, _, _| target);
        let prescribed = gas.conserved(&target);

        // Interior flowing out at Mach 2 -- but the normal points the other way,
        // so from the boundary's point of view this is supersonic inflow.
        let interior = at_mach(&gas, -2.0);
        assert_eq!(gas.regime(&interior, OUT), Regime::SupersonicInflow);
        assert_eq!(inflow.exterior(&interior, &prescribed, OUT), prescribed);
    }

    /// Where one characteristic leaves, the pressure has to come out with it.
    /// Density and velocity are the target's; pressure is the interior's.
    #[test]
    fn a_subsonic_inflow_takes_its_pressure_from_inside() {
        let gas = Euler::air();
        let target = Primitive {
            density: 2.0,
            velocity: [-0.3, 0.1],
            pressure: 99.0,
        };
        let inflow = Inflow::new(gas, move |_, _, _| target);

        let interior = at_mach(&gas, -0.5);
        assert_eq!(gas.regime(&interior, OUT), Regime::SubsonicInflow);

        let ghost = gas.primitive(&inflow.exterior(&interior, &gas.conserved(&target), OUT));
        assert!((ghost.density - target.density).abs() < 1e-12);
        assert!((ghost.velocity[0] - target.velocity[0]).abs() < 1e-12);
        assert!((ghost.velocity[1] - target.velocity[1]).abs() < 1e-12);
        assert!(
            (ghost.pressure - gas.pressure(&interior)).abs() < 1e-12,
            "pressure came from the target ({}) rather than from inside ({})",
            ghost.pressure,
            gas.pressure(&interior)
        );
    }

    /// Where every characteristic leaves, the new condition must be exactly the
    /// interior trace -- which is exactly what `Transmissive` gives. Asserted by
    /// equality against that condition rather than by restating its rule.
    #[test]
    fn a_supersonic_outflow_is_exactly_the_transmissive_condition() {
        use crate::mesh::boundary::Transmissive;

        let gas = Euler::air();
        let outflow = Outflow::new(gas, 1.0);
        let interior = at_mach(&gas, 2.0);
        assert_eq!(gas.regime(&interior, OUT), Regime::SupersonicOutflow);

        assert_eq!(
            outflow.exterior(&interior, &[0.0; 4], OUT),
            BoundaryCondition::<4>::exterior(&Transmissive, &interior, &[0.0; 4], OUT)
        );
    }

    /// The back pressure is what the ghost is held at -- that is the whole point
    /// of prescribing it.
    #[test]
    fn a_subsonic_outflow_sits_at_the_back_pressure_it_was_given() {
        let gas = Euler::air();
        let back = 0.7;
        let outflow = Outflow::new(gas, back);
        let interior = at_mach(&gas, 0.4);
        assert_eq!(gas.regime(&interior, OUT), Regime::SubsonicOutflow);

        let ghost = gas.primitive(&outflow.exterior(&interior, &[0.0; 4], OUT));
        assert!((ghost.pressure - back).abs() < 1e-12, "pressure is {}", ghost.pressure);
        assert!(gas.is_admissible(&outflow.exterior(&interior, &[0.0; 4], OUT)));
    }

    /// A back pressure equal to what is already there asks for nothing, so the
    /// ghost is the interior. This is the sharpest statement about the Riemann
    /// construction: entropy, the outgoing invariant and the tangential velocity
    /// must reassemble the state they came from, exactly.
    ///
    /// A naive implementation -- extrapolate everything, overwrite the pressure
    /// -- also passes this one. The reflection benchmark is what separates them.
    #[test]
    fn an_outflow_at_the_pressure_already_there_changes_nothing() {
        let gas = Euler::air();
        let interior = at_mach(&gas, 0.4);
        let outflow = Outflow::new(gas, gas.pressure(&interior));

        let ghost = outflow.exterior(&interior, &[0.0; 4], OUT);
        for variable in 0..4 {
            assert!(
                (ghost[variable] - interior[variable]).abs() < 1e-11,
                "variable {variable} moved from {} to {}",
                interior[variable],
                ghost[variable]
            );
        }
    }

    /// The tangential velocity rides a leaving characteristic, so it survives
    /// untouched however far the back pressure is from the interior's.
    #[test]
    fn a_subsonic_outflow_leaves_the_tangential_velocity_alone() {
        let gas = Euler::air();
        let interior = gas.conserved(&Primitive {
            density: 1.3,
            velocity: [0.3, 0.9],
            pressure: 1.0,
        });
        assert_eq!(gas.regime(&interior, OUT), Regime::SubsonicOutflow);

        let ghost = gas.primitive(&Outflow::new(gas, 0.4).exterior(&interior, &[0.0; 4], OUT));
        // The normal is +x, so y is the tangential direction.
        assert!((ghost.velocity[1] - 0.9).abs() < 1e-12, "tangential became {}", ghost.velocity[1]);
        // And the normal component must have changed, or nothing was done.
        assert!((ghost.velocity[0] - 0.3).abs() > 1e-6);
    }

    /// Dropping the back pressure accelerates the outflow and rarefies it, which
    /// is the direction the physics goes. Checked as a monotone trend rather
    /// than against a number, since the number is the construction restated.
    #[test]
    fn lowering_the_back_pressure_speeds_the_outflow_up_and_thins_it() {
        let gas = Euler::air();
        let interior = at_mach(&gas, 0.4);

        let mut previous: Option<Primitive> = None;
        for back in [1.2, 1.0, 0.8, 0.6, 0.4] {
            let ghost = gas.primitive(&Outflow::new(gas, back).exterior(&interior, &[0.0; 4], OUT));
            if let Some(previous) = previous {
                assert!(
                    ghost.velocity[0] > previous.velocity[0],
                    "back pressure {back} did not speed the flow up"
                );
                assert!(
                    ghost.density < previous.density,
                    "back pressure {back} did not thin the gas"
                );
            }
            previous = Some(ghost);
        }
    }

    /// An inflow whose target moves with time reports the state at the time it
    /// was asked about, which is what makes a pulse or a ramp expressible.
    #[test]
    fn an_inflow_target_is_evaluated_at_the_time_it_is_given() {
        let gas = Euler::air();
        let inflow = Inflow::new(gas, |_, _, t: f64| Primitive {
            density: 1.0 + t,
            velocity: [-5.0, 0.0],
            pressure: 1.0,
        });

        for time in [0.0, 0.5, 2.0] {
            let state = gas.primitive(&inflow.value([0.0, 0.0], OUT, time));
            assert!((state.density - (1.0 + time)).abs() < 1e-12);
        }
    }

    #[test]
    #[should_panic(expected = "positive, finite back pressure")]
    fn an_outflow_at_zero_pressure_is_rejected() {
        Outflow::new(Euler::air(), 0.0);
    }
}
