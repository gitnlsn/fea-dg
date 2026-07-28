# fea-dg

A discontinuous Galerkin solver for a generic conservation equation on
triangles, in Rust, with no linear algebra dependency and no unsafe code.

The equation solved is

```
∂u/∂t + ∇·J(u, ∇u, x) = s(x, t)
```

where **the caller supplies `J`**. Choosing it recovers the equation: `J = a·u`
is advection, `J = −k∇u` is diffusion, `J = a·u − k∇u` is advection–diffusion,
and the steady state of the diffusive case is Poisson. The framework applies one
weak form to whichever is chosen:

```
d/dt ∫_K u φ_m  +  ∮_∂K φ_m Ĵ·n  =  ∫_K J·∇φ_m  +  ∫_K s φ_m
```

## Status

Steady diffusive problems — Poisson — and the transient hyperbolic path —
linear advection and compressible Euler — are implemented and validated. Solid
stress–strain is not yet written; the `Equation` trait is shaped so it is an
addition rather than a rewrite.

| | |
|---|---|
| Elements | 2D straight-sided triangles |
| Basis | orthonormal modal (Dubiner), degree 0–n |
| Diffusion | LDG with alternating fluxes and a jump penalty |
| Boundaries | Dirichlet, Neumann, Robin |
| Advection | local Lax-Friedrichs, exactly upwind at the exact wave speed |
| Steady solve | matrix-free preconditioned conjugate gradient |
| Transient | SSP-RK3, CFL from the inradius, limited every stage |
| Systems | Euler at `N = 4` |
| Gas boundaries | slip wall, transmissive, characteristic inflow and outflow |
| Limiting | slope limiter over vertex neighbours, plus Zhang-Shu positivity |

## Why it needs no linear algebra library

Three choices compound. The basis is **orthonormal** on the reference triangle,
the elements are **affine**, and the diffusive part uses **LDG** rather than
interior penalty. The mass matrix is then exactly `detJ · I`, so both mass
inversions — one to recover the auxiliary variable `q = ∇u`, one in the residual
— are a scalar divide. The steady system is symmetric positive definite and is
solved matrix-free by conjugate gradient, so no matrix is ever assembled.

The result is a crate whose only dependency is a mesher, and which builds for
`wasm32-unknown-unknown`.

LDG rather than interior penalty is what keeps `J` genuinely pluggable: the
auxiliary variable is recovered by the *same* weak form as `u`, so advective and
diffusive fluxes go down one code path.

## Example

```rust
use fea_dg::{solve_steady, BoundaryCondition, BoundaryMap, DgMesh,
             Dirichlet, LdgOperator, Poisson, ReferenceElement, SteadyOptions};

// -laplacian u = 2 pi^2 sin(pi x) sin(pi y), u = 0 on the boundary.
let mesh = DgMesh::from_arrays(&coords, &connectivity)?;
let reference = ReferenceElement::new(3);
let equation = Poisson::new(|[x, y]| {
    2.0 * PI * PI * (PI * x).sin() * (PI * y).sin()
});

let boundary = Dirichlet(|_, _, _| [0.0]);
let conditions: Vec<&dyn BoundaryCondition<1>> = vec![&boundary];
let map = BoundaryMap::uniform(&mesh, 0);

let mut operator = LdgOperator::new(&mesh, &reference, &equation, &map, conditions);
let (solution, report) = solve_steady(&mut operator, &SteadyOptions::default());
assert!(report.converged);
```

Boundary faces are classified geometrically, by midpoint and outward normal,
because the mesh carries no boundary markers:

```rust
let map = BoundaryMap::classify(&mesh, |midpoint, normal| {
    if normal[0] < -0.5 { 0 } else { 1 }
});
```

## Validation

Measured order of accuracy on `−∇²u = 2π² sin(πx) sin(πy)` over the unit square,
on unstructured meshes, against the exact solution `sin(πx) sin(πy)`:

| p | L² rate | H¹ rate |
|---|---|---|
| 1 | 1.98 | 1.01 |
| 2 | 3.06 | 2.04 |
| 3 | 3.98 | 3.01 |

which is the optimal `O(h^(p+1))` and `O(h^p)`.

On the L-shaped domain, whose solution `r^(2/3) sin(2θ/3)` has a gradient
singularity at the re-entrant corner, convergence is correctly capped near 2/3
in H¹ and 4/3 in L² **for every degree** — the solver degrades in the way the
solution's regularity dictates rather than silently losing accuracy.

Three further suites back this up:

* `patch_test.rs` — every polynomial the space contains is reproduced to machine
  precision, under each of the three boundary conditions. The sharpest test
  available, since there is no discretisation error to hide behind.
* `operator_axioms.rs` — the operator is symmetric and positive definite, and
  conjugate gradient agrees with a dense direct solve. Symmetry matters because
  CG assumes it *silently*: given a non-symmetric operator it still converges,
  just not to the solution, so no convergence test built on CG could detect the
  fault.
* `poisson_smooth.rs`, `poisson_lshape.rs` — the tables above.

```sh
cargo test --release -- --test-threads=1 --nocapture   # prints the tables
```

Tests run in release: the benchmark suites mesh and solve several thousand
elements, and single-threaded because a few mesh large domains.

## Design notes

**Quadrature is generated, not tabulated.** The triangle rule is a
collapsed-coordinate tensor product — Gauss-Legendre crossed with
Gauss-Jacobi(1,0), whose weight absorbs the collapse Jacobian exactly. It is
valid at any order from one recurrence, where a Dunavant table means transcribing
hundreds of constants with no way to check a typo.

**The basis gradient has no singularity.** `∂a/∂r` blows up at the collapsed
vertex, but removably: every occurrence of the negative power is multiplied by a
factor that vanishes exactly where the power is negative. Branching on that index
removes it with no tolerance and no special-cased quadrature point.

**Face ordering is deterministic.** Faces are keyed in a `BTreeMap`, never a
`HashMap`. Face order fixes the order of floating-point accumulation, and the
LDG alternating flux takes `u` from one side and `J` from the other — a switch
that varied between runs would change the discretisation itself, not merely its
rounding.

**The preconditioner block is approximated, not extracted.** Extracting the true
diagonal block matrix-free would need a distance-two colouring, since LDG's
primal stencil reaches an element's neighbours' neighbours. The element's own
stiffness plus its face penalties is local, free to build, and a legitimate
preconditioner — which only has to be symmetric positive definite and roughly
right.

## Licence

See `LICENSE`.
