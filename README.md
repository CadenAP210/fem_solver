# Finite Element Solver

A finite element solver for 2D problems written from scratch in Python (NumPy and SciPy sparse
matrices only). It solves the Poisson equation, the heat equation and plane linear elasticity
with linear (P1) or quadratic (P2) triangles, and refines meshes adaptively where the error is
largest. Every result is checked against an exact solution.

![Stress around a hole](results/kirsch.png)

## Quick start

```bash
pip install -e ".[dev,plots]"
pytest                            # 14 tests, about a second
python examples/experiments.py    # every number and figure below, about 15 seconds
```

```python
import numpy as np
from fem import FunctionSpace, rectangle
from fem.assemble import stiffness, load, solve_dirichlet

V = FunctionSpace(rectangle(32, 32), degree=2)       # quadratic triangles on the unit square
f = lambda x, y: np.ones_like(x)
u = solve_dirichlet(stiffness(V), load(V, f), V.boundary_dofs(), 0.0)   # -lap u = 1, u = 0 on the edge
```

## What's inside

| File | Contents |
|---|---|
| `fem/mesh.py` | Triangle meshes: rectangles, the L-shaped domain, a plate with a circular hole; uniform refinement |
| `fem/space.py` | P1 and P2 Lagrange elements, a 7-point quadrature rule exact to degree 5, degree-of-freedom numbering |
| `fem/assemble.py` | Stiffness, mass and load assembly vectorised over all elements; Dirichlet conditions; plane-stress elasticity; surface tractions; stress recovery; error norms; time stepping (θ-method); eigenvalues |
| `fem/adapt.py` | Residual error estimator, Dörfler marking, and newest-vertex bisection (refinement that never leaves hanging nodes) |
| `fem/exact.py` | Exact solutions: Kirsch's plate with a hole, Timoshenko's cantilever |
| `fem/problems.py` | The benchmark problems, set up end to end |

## Results

### 1. Convergence at the theoretical rates

Here −Δu = f on the unit square, with u = sin(πx) sin(πy). Theory says the error falls like h²
(values) and h (gradients) for P1, and one power faster for P2.

| | Error in values (L2) | | Error in gradients (H1) | |
|---|---|---|---|---|
| h | P1 | P2 | P1 | P2 |
| 1/4 | 7.4e-2 | 4.3e-3 | 0.80 | 0.124 |
| 1/16 | 4.8e-3 | 7.4e-5 | 0.21 | 8.1e-3 |
| 1/64 | 3.0e-4 | 1.2e-6 | 0.051 | 5.0e-4 |
| measured rate | **2.000** | **3.000** | **1.000** | **2.000** |

![Convergence](results/convergence.png)

### 2. Adaptive refinement beats a corner singularity

On an L-shaped domain the exact solution r^(2/3) sin(2θ/3) has an infinite gradient at the
re-entrant corner. With uniform meshes the error then falls only like N^(−1/3) (N = number of
unknowns), whatever the element degree. The adaptive loop runs solve → estimate → mark → refine:
it estimates each triangle's error from the solution alone, without the exact answer, then
splits the worst triangles until it has covered half the total estimated error.

| | Uniform | Adaptive | Best possible |
|---|---|---|---|
| P1 | N^−0.33 | **N^−0.53** | N^−0.5 |
| P2 | N^−0.34 | **N^−1.01** | N^−1 |

Adaptivity restores the convergence rate each element would reach on a smooth problem. With
about 45,000 unknowns, adaptive P2 is almost 90 times more accurate than uniform P2 (1.3e-4 against
1.1e-2). On the final meshes the estimator overestimates the true error by a factor of 2.6 (P1)
and 7.6 (P2), and it ranks the triangles correctly, which is what marking needs.

![L-shape](results/lshape.png)

### 3. Stress concentration around a hole

A plate with a circular hole is pulled along x. Kirsch's exact solution for an infinite plate
gives a peak stress of exactly 3× the applied stress at the top and bottom of the hole. A quarter
of the plate is modelled, with symmetry conditions on the cut edges and Kirsch's exact tractions
on the outer edges, so the finite element answer should converge to the exact one.

| Mesh (rings × sectors) | 4 × 8 | 8 × 16 | 16 × 32 | 32 × 64 | 64 × 128 |
|---|---|---|---|---|---|
| P1 peak stress | 1.983 | 2.464 | 2.775 | 2.917 | 2.971 |
| P2 peak stress | 2.669 | 2.920 | 2.988 | 2.999 | **3.000** |

The energy-norm error falls like N^−0.51 for P1 and N^−1.00 for P2, the optimal rates.

### 4. Shear locking in a cantilever

A beam 10 long and 1 deep, clamped at one end and loaded at the other, compared with the exact
elasticity solution of Timoshenko and Goodier. The exact tip deflection is 4.0275; simple beam
theory gives 4.0, and the extra 0.7% comes from shear.

| Mesh | 10×1 | 20×2 | 40×4 | 80×8 | 160×16 |
|---|---|---|---|---|---|
| P1 tip deflection (fraction of exact) | 28.8% | 62.2% | 86.9% | 96.4% | 99.1% |
| P2 tip deflection | 99.91% | 99.99% | 100.00% | 100.00% | 100.00% |

Linear triangles can't bend without also shearing, so thin structures come out far too stiff
("shear locking"). With one element through the depth they get the deflection less than a third
right. Quadratic triangles can represent bending, and get 99.9% on the same coarse mesh.

### 5. Heat equation: time-stepping order

u = e^(−2π²t) sin(πx) sin(πy), with P2 elements in space and an error measured at t = 0.1.
Backward Euler is first order in time (measured 0.99) and Crank–Nicolson is second order
(measured 1.99). At 160 steps the errors are 1.7e-3 and 4.0e-6.

### 6. Vibration modes

Eigenvalues of the Laplacian on the unit square (a square drum) are π²(m² + n²). Every computed
value approaches the exact one from above, as the theory guarantees:

| λ/π² | 2 | 5 | 5 | 8 | 10 | 10 | 13 | 13 |
|---|---|---|---|---|---|---|---|---|
| P1, h = 1/32 | 2.0043 | 5.0232 | 5.0232 | 8.0687 | 10.0817 | 10.0817 | 13.1716 | 13.1716 |
| P2, h = 1/32 | 2.0000 | 5.0000 | 5.0000 | 8.0001 | 10.0001 | 10.0001 | 13.0004 | 13.0004 |

## Tests

- Patch tests: P1 reproduces any linear solution and P2 any quadratic one to 1e-12, on a
  distorted mesh.
- Convergence rates for P1 and P2.
- Elasticity stiffness has exactly three zero-energy modes (two translations and a rotation),
  and a uniform stress state is reproduced exactly.
- The Kirsch solution satisfies equilibrium and is traction-free at the hole.
- Cantilever, Kirsch, heat-equation time order, eigenvalue bounds.
- Bisection keeps meshes conforming, with bounded triangle shapes.
- Adaptive refinement beats uniform refinement.

## License

MIT. See [LICENSE](LICENSE).
