//! Explicit time stepping.
//!
//! The semi-discrete system is `M du/dt = spatial(u) + source`, and the mass
//! matrix is `detJ * I`, so [`LdgOperator::rate`] hands back `du/dt` directly and
//! everything here is an ordinary-differential-equation integrator that happens
//! to be working on a very long vector.
//!
//! ## Why SSP, and why only SSP-RK3
//!
//! A strong-stability-preserving method is one whose every stage is a convex
//! combination of forward-Euler steps. That is a stronger statement than an
//! order condition, and it is the one that matters here: whatever bound a single
//! forward-Euler step respects -- the solution staying between its neighbours,
//! density staying positive -- the whole step inherits, because a convex
//! combination of states inside a convex set is inside it. Without that, a
//! limiter can enforce a bound at every stage and the step can still leave it.
//!
//! Only [`Integrator::Ssp3`] is offered to callers. Forward Euler and SSP-RK2
//! exist because the order test needs something of order one and two to compare
//! against, and are deliberately not reachable from [`TransientOptions`]: a
//! forward-Euler step on an upwind DG discretisation is only marginally stable,
//! since the spatial operator's eigenvalues sit close to the imaginary axis
//! where Euler's stability region merely touches it. The admissible step then
//! scales like `h^2` rather than `h`, and offering that as a menu item is
//! offering a trap that presents as "the solver is slow" rather than as an
//! instability.
//!
//! ## Where the limiter runs
//!
//! After **every stage**, and on the initial condition before the first step.
//! Limiting once per step would void the convex-combination argument entirely,
//! which is the only reason to have paid for an SSP method.

use crate::equation::equation::Equation;
use crate::solver::residual::LdgOperator;
use crate::solver::solution::Solution;

/// How hard to work at a transient solve.
#[derive(Debug, Clone, Copy)]
pub struct TransientOptions {
    /// The time to start from. Non-zero when a run is being continued a frame
    /// at a time, which is how the browser drives it -- and it has to be
    /// carried rather than assumed zero, or boundary data and sources that
    /// depend on time would be resampled from the beginning on every segment.
    pub start_time: f64,
    /// The time to integrate to.
    pub end_time: f64,
    /// Fraction of the stable step to take. At most 1; below it for margin on a
    /// nonlinear problem, whose wave speeds are estimated from the current state
    /// and can grow within the step.
    pub cfl: f64,
    /// Number of times `observe` is called, including once at `t = 0`. Frame
    /// times are uniform over `[0, end_time]`, and the step is shortened to land
    /// on each one exactly -- shortening a step is always stable, and it is what
    /// makes the reported times uniform rather than wherever the CFL condition
    /// happened to leave them.
    pub frames: usize,
    /// Step cap, so a mis-sized problem stops rather than runs for hours.
    pub max_steps: usize,
    /// Overrides the CFL estimate. For tests that need a known step; a value
    /// above the stable one is an instability, not a slower answer.
    pub fixed_step: Option<f64>,
}

impl Default for TransientOptions {
    fn default() -> Self {
        TransientOptions {
            start_time: 0.0,
            end_time: 1.0,
            // Comfortably inside the SSP-RK3 stability limit for the estimate
            // `stable_time_step` computes, leaving room for a wave speed that
            // rises during the step.
            cfl: 0.5,
            frames: 2,
            max_steps: 200_000,
            fixed_step: None,
        }
    }
}

/// What a transient run did.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TransientReport {
    pub steps: usize,
    /// The time actually reached. Below `end_time` when the run stopped early.
    pub time: f64,
    /// The smallest step taken, which is what a re-run should be sized against.
    pub smallest_step: f64,
    /// The state stopped being finite. The returned solution is whatever it was
    /// at that point and means nothing; the flag is the result.
    pub blew_up: bool,
    /// The step cap was reached before `end_time`.
    pub hit_step_cap: bool,
}

impl TransientReport {
    /// Whether the run reached `end_time` with a finite state.
    pub fn completed(&self) -> bool {
        !self.blew_up && !self.hit_step_cap
    }
}

/// A limiter that does nothing, for schemes and tests that want none.
///
/// A named function rather than a bare closure at each call site because
/// `&mut |_: &mut [f64]| {}` needs its argument annotated every time.
pub fn no_limiting() -> impl FnMut(&mut [f64]) {
    |_: &mut [f64]| {}
}

/// Scratch buffers, allocated once per run rather than once per step.
struct Work {
    /// The state at the start of the step, which every SSP stage refers back to.
    previous: Vec<f64>,
    rate: Vec<f64>,
}

impl Work {
    fn new(len: usize) -> Self {
        Work {
            previous: vec![0.0; len],
            rate: vec![0.0; len],
        }
    }
}

/// Which integrator to step with. Only `Ssp3` is reachable from
/// [`TransientOptions`]; see the module documentation.
///
/// The other two are constructed only by the order test, which is the point of
/// them: an order-three method that is silently order two passes every test in
/// this crate that does not have something of known order one and two to sit
/// beside it.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Integrator {
    ForwardEuler,
    Ssp2,
    Ssp3,
}

impl Integrator {
    fn step<R, L>(self, state: &mut [f64], t: f64, dt: f64, rate: &mut R, limit: &mut L, work: &mut Work)
    where
        R: FnMut(f64, &[f64], &mut [f64]),
        L: FnMut(&mut [f64]),
    {
        match self {
            Integrator::ForwardEuler => forward_euler(state, t, dt, rate, limit, work),
            Integrator::Ssp2 => ssp_rk2(state, t, dt, rate, limit, work),
            Integrator::Ssp3 => ssp_rk3(state, t, dt, rate, limit, work),
        }
    }
}

/// `u^{n+1} = u^n + dt L(t, u^n)`.
fn forward_euler<R, L>(state: &mut [f64], t: f64, dt: f64, rate: &mut R, limit: &mut L, work: &mut Work)
where
    R: FnMut(f64, &[f64], &mut [f64]),
    L: FnMut(&mut [f64]),
{
    rate(t, state, &mut work.rate);
    for (value, slope) in state.iter_mut().zip(&work.rate) {
        *value += dt * slope;
    }
    limit(state);
}

/// Heun's method, written as a convex combination of two Euler steps.
fn ssp_rk2<R, L>(state: &mut [f64], t: f64, dt: f64, rate: &mut R, limit: &mut L, work: &mut Work)
where
    R: FnMut(f64, &[f64], &mut [f64]),
    L: FnMut(&mut [f64]),
{
    work.previous.copy_from_slice(state);

    rate(t, state, &mut work.rate);
    for (value, slope) in state.iter_mut().zip(&work.rate) {
        *value += dt * slope;
    }
    limit(state);

    rate(t + dt, state, &mut work.rate);
    for ((value, slope), start) in state.iter_mut().zip(&work.rate).zip(&work.previous) {
        *value = 0.5 * start + 0.5 * (*value + dt * slope);
    }
    limit(state);
}

/// The Shu-Osher third-order SSP method.
///
/// The stage times are `t`, `t + dt` and `t + dt/2`. The third is the **half**
/// step, which is easy to write as a whole one and produces an error visible
/// only when the boundary data or the source actually depends on time -- so
/// every test using constant data passes either way.
fn ssp_rk3<R, L>(state: &mut [f64], t: f64, dt: f64, rate: &mut R, limit: &mut L, work: &mut Work)
where
    R: FnMut(f64, &[f64], &mut [f64]),
    L: FnMut(&mut [f64]),
{
    work.previous.copy_from_slice(state);

    // u1 = u^n + dt L(t, u^n)
    rate(t, state, &mut work.rate);
    for (value, slope) in state.iter_mut().zip(&work.rate) {
        *value += dt * slope;
    }
    limit(state);

    // u2 = 3/4 u^n + 1/4 (u1 + dt L(t + dt, u1))
    rate(t + dt, state, &mut work.rate);
    for ((value, slope), start) in state.iter_mut().zip(&work.rate).zip(&work.previous) {
        *value = 0.75 * start + 0.25 * (*value + dt * slope);
    }
    limit(state);

    // u^{n+1} = 1/3 u^n + 2/3 (u2 + dt L(t + dt/2, u2))
    rate(t + 0.5 * dt, state, &mut work.rate);
    for ((value, slope), start) in state.iter_mut().zip(&work.rate).zip(&work.previous) {
        *value = start / 3.0 + (2.0 / 3.0) * (*value + dt * slope);
    }
    limit(state);
}

/// The largest step the explicit scheme is stable at, for the state it is in.
///
/// ```text
/// dt_K = cfl * detJ_K / ((2p + 1) * sum over faces of lambda_f |f|)
/// ```
///
/// which for an element whose wave speed is uniform is `cfl * inradius / lambda`
/// -- the inradius rather than a diameter because it is the thinnest direction
/// that limits the step, and on a sliver the two differ by the aspect ratio. The
/// face-sum form is preferred to reading [`ElementGeometry::inradius`] directly
/// because it degrades gracefully when a wave speed varies strongly across an
/// element, which is the situation a shock is.
///
/// The `2p + 1` is the standard degree penalty: a degree-`p` polynomial's
/// derivative can exceed its own size by a factor growing like `p^2` on an
/// element, and the admissible step falls in proportion.
///
/// Returns infinity when nothing is moving anywhere, which is a legitimate state
/// -- a zero velocity, or a solution at rest -- and leaves the frame spacing as
/// the only thing bounding the step.
///
/// [`ElementGeometry::inradius`]: crate::mesh::dg_mesh::ElementGeometry::inradius
pub fn stable_time_step<const N: usize, E: Equation<N>>(
    operator: &LdgOperator<'_, N, E>,
    solution: &Solution<N>,
    cfl: f64,
) -> f64 {
    let mesh = operator.mesh();
    let reference = operator.reference();
    let equation = operator.equation();

    let mut speed_length = vec![0.0f64; mesh.n_elements()];

    for face in mesh.faces() {
        let left = face.left as usize;
        let mut fastest = 0.0f64;

        for point in 0..reference.n_face_points() {
            let basis_left = reference.face_basis(face.left_edge as usize, point);
            let position = mesh.map_to_physical(
                left,
                reference.face_points(face.left_edge as usize)[point],
            );
            let interior = solution.evaluate_with(left, basis_left);
            fastest = fastest.max(equation.max_wave_speed(&interior, face.normal, position));

            if let Some(right) = face.right {
                let partner = face.paired_point(point, reference.n_face_points());
                let basis_right = reference.face_basis(face.right_edge as usize, partner);
                let exterior = solution.evaluate_with(right as usize, basis_right);
                fastest = fastest.max(equation.max_wave_speed(&exterior, face.normal, position));
            }
        }

        speed_length[left] += fastest * face.length;
        if let Some(right) = face.right {
            speed_length[right as usize] += fastest * face.length;
        }
    }

    let degree_penalty = (2 * reference.degree() + 1) as f64;
    let mut smallest = f64::INFINITY;
    for element in 0..mesh.n_elements() {
        if speed_length[element] > 0.0 {
            let step = cfl * mesh.geometry(element).det_jacobian
                / (degree_penalty * speed_length[element]);
            smallest = smallest.min(step);
        }
    }
    smallest
}

/// How often the state is checked for having stopped being finite.
///
/// An explicit run that goes unstable produces `NaN` and then dutifully computes
/// `NaN` for every remaining step, so an unstable problem takes exactly as long
/// to fail as a stable one takes to succeed. Checking costs one pass over the
/// state; doing it rarely makes that free, and there is nothing to gain from
/// noticing within one step rather than within fifty.
const FINITENESS_CHECK_INTERVAL: usize = 50;

/// Integrates from `t = 0` to `options.end_time`.
///
/// `observe` is called `options.frames` times at uniform times, starting with
/// the limited initial condition at `t = 0`. Frames are handed to the caller
/// rather than collected here because what a caller wants from them differs
/// completely -- a test reads one number, the browser samples a field into a
/// display buffer -- and collecting every frame would mean holding the whole
/// history whichever it was.
///
/// # Panics
/// If the options are not sane: a non-positive `end_time`, a `cfl` outside
/// `(0, 1]`, fewer than two frames, or a non-positive `fixed_step`.
pub fn solve_transient<const N: usize, E, L, F>(
    operator: &mut LdgOperator<'_, N, E>,
    initial: Solution<N>,
    options: &TransientOptions,
    limiter: &mut L,
    mut observe: F,
) -> (Solution<N>, TransientReport)
where
    E: Equation<N>,
    L: FnMut(&mut [f64]),
    F: FnMut(usize, f64, &Solution<N>),
{
    assert!(
        options.end_time > options.start_time,
        "the end time {} must exceed the start time {}",
        options.end_time,
        options.start_time
    );
    assert!(
        options.start_time.is_finite() && options.end_time.is_finite(),
        "the time interval must be finite"
    );
    assert!(
        options.cfl > 0.0 && options.cfl <= 1.0,
        "the CFL fraction must lie in (0, 1], got {}",
        options.cfl
    );
    assert!(
        options.frames >= 2,
        "a run needs at least an initial and a final frame, got {}",
        options.frames
    );
    if let Some(step) = options.fixed_step {
        assert!(step > 0.0, "a fixed step must be positive, got {step}");
    }

    let mut state = initial;
    let mut work = Work::new(state.coefficients().len());

    // The initial condition is limited too: a projected profile that overshoots
    // its neighbours starts oscillating on the first step, and the run then
    // looks unstable for a reason that has nothing to do with the stepping.
    limiter(state.coefficients_mut());
    observe(0, options.start_time, &state);

    let mut report = TransientReport {
        steps: 0,
        time: options.start_time,
        smallest_step: f64::INFINITY,
        blew_up: false,
        hit_step_cap: false,
    };

    let last_frame = options.frames - 1;
    for frame in 1..options.frames {
        let span = options.end_time - options.start_time;
        let target = options.start_time + span * frame as f64 / last_frame as f64;

        while report.time < target {
            if report.steps >= options.max_steps {
                report.hit_step_cap = true;
                return (state, report);
            }

            let estimate = options
                .fixed_step
                .unwrap_or_else(|| stable_time_step(operator, &state, options.cfl));
            if !(estimate > 0.0) {
                // A non-finite or zero estimate means a wave speed already went
                // bad; stepping on it would only spread it.
                report.blew_up = true;
                return (state, report);
            }

            let step = estimate.min(target - report.time);
            report.smallest_step = report.smallest_step.min(step);

            {
                let mut rate = |time: f64, input: &[f64], out: &mut [f64]| {
                    operator.set_time(time);
                    operator.rate(input, out);
                };
                Integrator::Ssp3.step(
                    state.coefficients_mut(),
                    report.time,
                    step,
                    &mut rate,
                    limiter,
                    &mut work,
                );
            }

            report.time += step;
            report.steps += 1;

            if report.steps % FINITENESS_CHECK_INTERVAL == 0
                && !state.coefficients().iter().all(|value| value.is_finite())
            {
                report.blew_up = true;
                return (state, report);
            }
        }

        // Land on the frame time exactly rather than within a rounding error of
        // it, so the times handed out are the ones that were asked for.
        report.time = target;
        observe(frame, report.time, &state);
    }

    if !state.coefficients().iter().all(|value| value.is_finite()) {
        report.blew_up = true;
    }
    (state, report)
}

#[cfg(test)]
mod integrators {
    use super::*;

    /// Integrates `du/dt = -u` from `u(0) = 1` to `t = 1` in `steps` steps.
    fn exponential_decay(integrator: Integrator, steps: usize) -> f64 {
        let dt = 1.0 / steps as f64;
        let mut state = [1.0];
        let mut work = Work::new(1);
        let mut rate = |_: f64, u: &[f64], out: &mut [f64]| out[0] = -u[0];
        let mut limit = no_limiting();

        for step in 0..steps {
            integrator.step(&mut state, step as f64 * dt, dt, &mut rate, &mut limit, &mut work);
        }
        (state[0] - (-1.0f64).exp()).abs()
    }

    /// Each integrator must reach the order it was written for. This is the only
    /// place the stepping is checked against an answer known in closed form; on
    /// a real discretisation the temporal and spatial errors are mixed and a
    /// wrong coefficient in a stage shows up only as a slightly worse constant.
    #[test]
    fn each_integrator_reaches_its_design_order_on_a_scalar_exponential() {
        for (integrator, order) in [
            (Integrator::ForwardEuler, 1.0),
            (Integrator::Ssp2, 2.0),
            (Integrator::Ssp3, 3.0),
        ] {
            let coarse = exponential_decay(integrator, 40);
            let fine = exponential_decay(integrator, 80);
            let measured = (coarse / fine).log2();
            assert!(
                (measured - order).abs() < 0.1,
                "{integrator:?} converged at order {measured}, expected {order}"
            );
        }
    }

    /// The third stage of SSP-RK3 is sampled at the midpoint of the step. Written
    /// as a full step it still integrates autonomous problems to third order, so
    /// the order test above passes either way -- only a rate function that
    /// actually reads the time can tell the difference.
    #[test]
    fn the_third_stage_of_ssp_rk3_is_sampled_at_the_midpoint_of_the_step() {
        let mut visited = Vec::new();
        let mut state = [1.0];
        let mut work = Work::new(1);
        {
            let mut rate = |t: f64, _: &[f64], out: &mut [f64]| {
                visited.push(t);
                out[0] = 0.0;
            };
            ssp_rk3(&mut state, 10.0, 2.0, &mut rate, &mut no_limiting(), &mut work);
        }
        assert_eq!(visited, vec![10.0, 12.0, 11.0]);
    }

    /// SSP-RK2's stages are at the start and the end of the step.
    #[test]
    fn the_second_stage_of_ssp_rk2_is_sampled_at_the_end_of_the_step() {
        let mut visited = Vec::new();
        let mut state = [1.0];
        let mut work = Work::new(1);
        {
            let mut rate = |t: f64, _: &[f64], out: &mut [f64]| {
                visited.push(t);
                out[0] = 0.0;
            };
            ssp_rk2(&mut state, 10.0, 2.0, &mut rate, &mut no_limiting(), &mut work);
        }
        assert_eq!(visited, vec![10.0, 12.0]);
    }

    /// Every stage is limited, so a limiter that records its calls sees three
    /// per SSP-RK3 step. Limiting once per step would leave the convex
    /// combination that makes the method strong-stability-preserving unenforced.
    #[test]
    fn every_stage_of_ssp_rk3_is_limited() {
        let mut calls = 0;
        let mut state = [1.0];
        let mut work = Work::new(1);
        {
            let mut rate = |_: f64, _: &[f64], out: &mut [f64]| out[0] = 0.0;
            let mut limit = |_: &mut [f64]| calls += 1;
            ssp_rk3(&mut state, 0.0, 0.1, &mut rate, &mut limit, &mut work);
        }
        assert_eq!(calls, 3);
    }

    /// A rate of zero leaves the state alone, whatever the stage weights are.
    /// The weights of an SSP method sum to one by construction, and this is the
    /// cheapest statement of that: a typo in any of them shows up here.
    #[test]
    fn the_stage_weights_of_every_integrator_sum_to_one() {
        for integrator in [Integrator::ForwardEuler, Integrator::Ssp2, Integrator::Ssp3] {
            let mut state = [3.5, -1.25];
            let mut work = Work::new(2);
            let mut rate = |_: f64, _: &[f64], out: &mut [f64]| out.fill(0.0);
            integrator.step(&mut state, 0.0, 0.75, &mut rate, &mut no_limiting(), &mut work);
            assert_eq!(state, [3.5, -1.25], "{integrator:?} moved a state with no rate");
        }
    }
}
