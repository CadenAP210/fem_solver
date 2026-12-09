"""The benchmark problems, set up and solved end to end."""

from __future__ import annotations

import numpy as np

from .assemble import (elasticity_matrix, elasticity_stiffness, energy_norm_error, solve_dirichlet, stresses_at_nodes,
                       traction_load)
from .exact import Cantilever, kirsch_stress
from .mesh import plate_with_hole, rectangle
from .space import FunctionSpace


def lshape_exact(x, y):
    """r^(2/3) sin(2 theta / 3): harmonic on the L-shape, with a singular gradient at the re-entrant corner."""
    r = np.hypot(x, y)
    th = np.mod(np.arctan2(y, x), 2 * np.pi)
    return r ** (2 / 3) * np.sin(2 * th / 3)


def lshape_grad(x, y):
    r = np.maximum(np.hypot(x, y), 1e-300)
    th = np.mod(np.arctan2(y, x), 2 * np.pi)
    ur = 2 / 3 * r ** (-1 / 3) * np.sin(2 * th / 3)
    ut = 2 / 3 * r ** (-1 / 3) * np.cos(2 * th / 3)
    return ur * np.cos(th) - ut * np.sin(th), ur * np.sin(th) + ut * np.cos(th)


def kirsch(k: int, degree: int = 2, radius=1.0, size=5.0, E=1.0, nu=0.3):
    """Quarter plate with a hole, pulled along x by the exact Kirsch tractions on its outer edges;
    symmetry conditions on the cut edges. k scales the mesh (4k rings by 8k sectors)."""
    m = plate_with_hole(radius, size, 4 * k, 8 * k)
    V = FunctionSpace(m, degree)
    D = elasticity_matrix(E, nu)

    def traction(x, y):
        sxx, syy, sxy = kirsch_stress(x, y, a=radius)
        right = x > size - 1e-9
        return np.where(right, sxx, sxy), np.where(right, sxy, syy)

    b = traction_load(V, traction, lambda x, y: (x > size - 1e-9) | (y > size - 1e-9))
    bottom = V.boundary_dofs(lambda x, y: np.abs(y) < 1e-9)
    left = V.boundary_dofs(lambda x, y: np.abs(x) < 1e-9)
    u = solve_dirichlet(elasticity_stiffness(V, D), b, np.concatenate([2 * bottom + 1, 2 * left]), 0)
    s = stresses_at_nodes(V, u, D)
    top = np.argmin(np.hypot(m.points[:, 0], m.points[:, 1] - radius))
    return {"mesh": m, "space": V, "u": u, "stress": s, "dofs": 2 * V.num_dofs, "sxx_at_hole": s[top, 0],
            "energy_error": energy_norm_error(V, u, D, lambda x, y: kirsch_stress(x, y, a=radius))}


def cantilever(cb: Cantilever, nx: int, ny: int, degree: int):
    """Clamp x = 0 with the exact displacements, load x = L with the exact parabolic shear.
    Returns (tip deflection at (L, 0), energy-norm error)."""
    m = rectangle(nx, ny, 0, cb.L, -cb.D / 2, cb.D / 2)
    V = FunctionSpace(m, degree)
    D = elasticity_matrix(cb.E, cb.nu)
    b = traction_load(V, lambda x, y: (cb.stress(x, y)[0], cb.stress(x, y)[2]), lambda x, y: x > cb.L - 1e-9)
    left = V.boundary_dofs(lambda x, y: x < 1e-9)
    ux, uy = cb.displacement(V.coords[left, 0], V.coords[left, 1])
    u = solve_dirichlet(elasticity_stiffness(V, D), b, np.concatenate([2 * left, 2 * left + 1]), np.concatenate([ux, uy]))
    tip = np.argmin(np.hypot(V.coords[:, 0] - cb.L, V.coords[:, 1]))
    return u[2 * tip + 1], energy_norm_error(V, u, D, cb.stress)
