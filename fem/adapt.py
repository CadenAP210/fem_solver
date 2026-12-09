"""Adaptive refinement for the Poisson problem: an a posteriori error estimate tells which
triangles to split, and newest-vertex bisection splits them without breaking the mesh.

Estimator (residual type, for -div grad u = f): for each triangle T,

    eta_T^2 = h_T^2 || f + lap u_h ||_T^2 + 1/2 sum over interior edges E of T of h_E || [grad u_h . n] ||_E^2

where [.] is the jump across the edge. Up to constants it bounds the true energy error from above
and below, so refining where it is large equalises the error over the mesh.
"""

from __future__ import annotations

import numpy as np

from .mesh import Mesh
from .space import LINE_POINTS, LINE_WEIGHTS, FunctionSpace, shape


def _laplacian_ref(degree):
    """Hessians (n, 2, 2) of the reference shape functions (constant for degree <= 2)."""
    dl = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    if degree == 1:
        return np.zeros((3, 2, 2))
    H = np.zeros((6, 2, 2))
    for i in range(3):
        H[i] = 4 * np.outer(dl[i], dl[i])
    for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 0)]):
        H[3 + k] = 4 * (np.outer(dl[i], dl[j]) + np.outer(dl[j], dl[i]))
    return H


def estimate(V: FunctionSpace, u: np.ndarray, f=None) -> np.ndarray:
    """eta_T for every triangle (not squared)."""
    mesh = V.mesh
    p = mesh.points[mesh.triangles]
    hT = np.max([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0)
    uc = u[V.cells]

    # interior residual f + lap u_h
    H = _laplacian_ref(V.degree)
    lap = np.einsum("mn,nab,mad,mbd->m", uc, H, V.Jinv, V.Jinv)  # trace(Jinv^T H Jinv), per triangle
    res = lap[:, None] * np.ones_like(V.weights)
    if f is not None:
        res = res + f(V.qpoints[..., 0], V.qpoints[..., 1])
    eta2 = hT**2 * np.sum(V.weights * res**2, axis=1)

    # jumps of the normal derivative across interior edges
    edges, tri_edges, counts = mesh.edges()
    # the two triangles on each edge: sort (edge, triangle) pairs by edge
    flat_e = tri_edges.ravel()
    flat_t = np.repeat(np.arange(mesh.num_triangles), 3)
    order = np.argsort(flat_e, kind="stable")
    starts = np.searchsorted(flat_e[order], np.arange(len(edges)))
    owner = np.full((len(edges), 2), -1)
    owner[:, 0] = flat_t[order][starts]
    two = counts == 2
    owner[two, 1] = flat_t[order][starts[two] + 1]
    interior = np.nonzero(counts == 2)[0]
    a, b = owner[interior, 0], owner[interior, 1]
    e0 = mesh.points[edges[interior, 0]]
    e1 = mesh.points[edges[interior, 1]]
    tangent = e1 - e0
    hE = np.linalg.norm(tangent, axis=1)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]]) / hE[:, None]
    p0 = mesh.points[mesh.triangles[:, 0]]
    jump2 = np.zeros(len(interior))
    for s, w in zip(LINE_POINTS, LINE_WEIGHTS):
        x = e0 + s * tangent
        dn = np.zeros(len(interior))
        for side, sign in ((a, 1.0), (b, -1.0)):
            ref = np.einsum("mkd,md->mk", V.Jinv[side], x - p0[side])  # reference coordinates of x in that triangle
            g = _grad_at(V.degree, ref, V.Jinv[side], uc[side])
            dn += sign * np.sum(g * normal, axis=1)
        jump2 += w * hE * dn**2
    for side in (a, b):
        np.add.at(eta2, side, 0.5 * hE * jump2)
    return np.sqrt(eta2)


def _grad_at(degree, ref, Jinv, uc):
    """Gradient of u_h at one reference point per triangle (vectorised over triangles)."""
    x, y = ref[:, 0], ref[:, 1]
    l = np.stack([1 - x - y, x, y], axis=1)
    dl = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    if degree == 1:
        dN = np.broadcast_to(dl, (len(ref), 3, 2))
    else:
        dN = np.empty((len(ref), 6, 2))
        for i in range(3):
            dN[:, i] = (4 * l[:, i] - 1)[:, None] * dl[i]
        for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 0)]):
            dN[:, 3 + k] = 4 * (l[:, i, None] * dl[j] + l[:, j, None] * dl[i])
    return np.einsum("mn,mnk,mkd->md", uc, dN, Jinv)


def dorfler(eta: np.ndarray, theta: float = 0.5) -> np.ndarray:
    """The smallest set of triangles holding a fraction theta of the total estimated error squared."""
    order = np.argsort(-eta**2)
    cum = np.cumsum(eta[order] ** 2)
    k = np.searchsorted(cum, theta * cum[-1]) + 1
    return order[:k]


def label_longest_edge(mesh: Mesh) -> Mesh:
    """Rotate each triangle's vertices so its longest edge is opposite vertex 0 (the refinement edge)."""
    t = mesh.triangles.copy()
    p = mesh.points[t]
    opp = np.stack([np.linalg.norm(p[:, 1] - p[:, 2], axis=1), np.linalg.norm(p[:, 2] - p[:, 0], axis=1),
                    np.linalg.norm(p[:, 0] - p[:, 1], axis=1)], axis=1)
    k = np.argmax(opp, axis=1)
    rows = np.arange(len(t))
    t = np.stack([t[rows, k], t[rows, (k + 1) % 3], t[rows, (k + 2) % 3]], axis=1)
    return Mesh(mesh.points, t)


def bisect(mesh: Mesh, marked: np.ndarray) -> Mesh:
    """Newest-vertex bisection. Each triangle (t0, t1, t2) is split across its refinement edge t1-t2
    into (m, t0, t1) and (m, t2, t0), where m is the midpoint, so the new vertex is opposite the
    children's refinement edges. Extra triangles are split as needed to leave no hanging nodes."""
    tris = [tuple(t) for t in mesh.triangles]
    pts = [tuple(p) for p in mesh.points]
    key = lambda a, b: (a, b) if a < b else (b, a)
    marked_edges = {key(tris[i][1], tris[i][2]) for i in marked}
    # closure: a triangle with any marked edge must also bisect its refinement edge
    changed = True
    while changed:
        changed = False
        for t in tris:
            ref = key(t[1], t[2])
            if ref not in marked_edges and (key(t[0], t[1]) in marked_edges or key(t[2], t[0]) in marked_edges):
                marked_edges.add(ref)
                changed = True
    midpoint = {}
    while True:
        new, split_any = [], False
        for t in tris:
            ref = key(t[1], t[2])
            if ref in marked_edges:
                if ref not in midpoint:
                    a, b = pts[t[1]], pts[t[2]]
                    pts.append(((a[0] + b[0]) / 2, (a[1] + b[1]) / 2))
                    midpoint[ref] = len(pts) - 1
                m = midpoint[ref]
                new += [(m, t[0], t[1]), (m, t[2], t[0])]
                split_any = True
            else:
                new.append(t)
        tris = new
        marked_edges -= set(midpoint)  # bisected edges are done; their halves are not marked
        if not split_any or not any(key(t[1], t[2]) in marked_edges for t in tris):
            break
    return Mesh(np.array(pts), np.array(tris))
