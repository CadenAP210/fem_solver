"""Lagrange finite elements on triangles (degree 1 and 2) and quadrature rules.

On the reference triangle with corners (0,0), (1,0), (0,1) the barycentric coordinates are
l0 = 1 - x - y, l1 = x, l2 = y. Degree 1 uses the li themselves. Degree 2 adds a node at the midpoint
of each edge: vertex functions li (2 li - 1) and edge functions 4 li lj, local order
(vertex 0, 1, 2, edge 0-1, edge 1-2, edge 2-0).
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh

# 7-point rule exact for polynomials of degree 5 (Radon 1948); weights sum to 1 (multiply by the area)
_a, _b = (6 - np.sqrt(15)) / 21, (6 + np.sqrt(15)) / 21
_wa, _wb = (155 - np.sqrt(15)) / 1200, (155 + np.sqrt(15)) / 1200
QUAD_POINTS = np.array([[1 / 3, 1 / 3], [_a, _a], [1 - 2 * _a, _a], [_a, 1 - 2 * _a], [_b, _b], [1 - 2 * _b, _b], [_b, 1 - 2 * _b]])
QUAD_WEIGHTS = np.array([9 / 40, _wa, _wa, _wa, _wb, _wb, _wb])

# Gauss-Legendre on [0, 1] for boundary integrals
_g, _gw = np.polynomial.legendre.leggauss(5)
LINE_POINTS = (_g + 1) / 2
LINE_WEIGHTS = _gw / 2


def shape(degree: int, pts: np.ndarray):
    """Values (Q, n) and reference gradients (Q, n, 2) of the shape functions at reference points."""
    x, y = pts[:, 0], pts[:, 1]
    l = np.stack([1 - x - y, x, y], axis=1)
    dl = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])  # gradient of each li
    if degree == 1:
        return l, np.broadcast_to(dl, (len(pts), 3, 2)).copy()
    if degree == 2:
        pairs = [(0, 1), (1, 2), (2, 0)]
        N = np.concatenate([l * (2 * l - 1), np.stack([4 * l[:, i] * l[:, j] for i, j in pairs], axis=1)], axis=1)
        dN = np.empty((len(pts), 6, 2))
        for i in range(3):
            dN[:, i] = (4 * l[:, i] - 1)[:, None] * dl[i]
        for k, (i, j) in enumerate(pairs):
            dN[:, 3 + k] = 4 * (l[:, i, None] * dl[j] + l[:, j, None] * dl[i])
        return N, dN
    raise ValueError("degree must be 1 or 2")


def line_shape(degree: int, s: np.ndarray):
    """Shape functions along an edge parametrised by s in [0, 1]: (end 0, end 1[, midpoint])."""
    if degree == 1:
        return np.stack([1 - s, s], axis=1)
    return np.stack([(1 - s) * (1 - 2 * s), s * (2 * s - 1), 4 * s * (1 - s)], axis=1)


class FunctionSpace:
    """Continuous piecewise polynomials of the given degree on a mesh.

    Degrees of freedom: one per vertex, then (degree 2) one per edge midpoint.
    """

    def __init__(self, mesh: Mesh, degree: int = 1):
        self.mesh = mesh
        self.degree = degree
        edges, tri_edges, counts = mesh.edges()
        self.edges = edges
        if degree == 1:
            self.cells = mesh.triangles.copy()
            self.coords = mesh.points.copy()
        else:
            self.cells = np.concatenate([mesh.triangles, mesh.num_points + tri_edges], axis=1)
            self.coords = np.vstack([mesh.points, mesh.points[edges].mean(axis=1)])
        self.num_dofs = len(self.coords)
        # boundary edges with their dofs: (end 0, end 1[, midpoint])
        bd = np.nonzero(counts == 1)[0]
        self.boundary_edge_vertices = edges[bd]
        self.boundary_edge_dofs = edges[bd] if degree == 1 else np.column_stack([edges[bd], mesh.num_points + bd])

        # geometry per triangle (affine map x = p0 + J [xi, eta])
        p = mesh.points[mesh.triangles]
        J = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]], axis=2)  # (M, 2, 2), columns = edge vectors
        self.det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
        self.Jinv = np.linalg.inv(J)
        self.N, dN_ref = shape(degree, QUAD_POINTS)  # (Q, n), (Q, n, 2)
        self.grads = np.einsum("qnk,mkd->mqnd", dN_ref, self.Jinv)  # physical gradients (M, Q, n, 2)
        self.weights = QUAD_WEIGHTS[None, :] * (0.5 * np.abs(self.det))[:, None]  # (M, Q)
        self.qpoints = p[:, 0, None, :] + np.einsum("mdk,qk->mqd", J, QUAD_POINTS)  # (M, Q, 2)

    def boundary_dofs(self, where=None) -> np.ndarray:
        """Dofs on boundary edges whose midpoint satisfies where(x, y) (all boundary edges if None)."""
        dofs = self.boundary_edge_dofs
        if where is not None:
            mid = self.mesh.points[self.boundary_edge_vertices].mean(axis=1)
            dofs = dofs[where(mid[:, 0], mid[:, 1])]
        return np.unique(dofs)

    def interpolate(self, f) -> np.ndarray:
        return f(self.coords[:, 0], self.coords[:, 1])

    def evaluate(self, u: np.ndarray):
        """Values (M, Q) and gradients (M, Q, 2) of the function with dof vector u at the quadrature points."""
        uc = u[self.cells]  # (M, n)
        return uc @ self.N.T, np.einsum("mn,mqnd->mqd", uc, self.grads)
