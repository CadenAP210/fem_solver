"""Triangle meshes: generators for the test domains, uniform refinement, and edge bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Mesh:
    points: np.ndarray  # (N, 2) vertex coordinates
    triangles: np.ndarray  # (M, 3) vertex indices, counter-clockwise

    def __post_init__(self):
        self.points = np.asarray(self.points, dtype=float)
        self.triangles = np.asarray(self.triangles, dtype=np.int64)
        # make every triangle counter-clockwise
        a = self.signed_areas()
        flip = a < 0
        self.triangles[flip] = self.triangles[flip][:, [0, 2, 1]]
        if np.any(np.abs(a) < 1e-14):
            raise ValueError("degenerate triangle in mesh")

    @property
    def num_points(self):
        return len(self.points)

    @property
    def num_triangles(self):
        return len(self.triangles)

    def signed_areas(self):
        p = self.points[self.triangles]
        d1 = p[:, 1] - p[:, 0]
        d2 = p[:, 2] - p[:, 0]
        return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])

    def h(self):
        """Mesh size: the longest edge."""
        p = self.points[self.triangles]
        return max(np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1).max() for i in range(3))

    def edges(self):
        """Unique edges (E, 2); for each triangle the indices of its three edges in local order
        (vertices 0-1, 1-2, 2-0); and how many triangles share each edge."""
        t = self.triangles
        all_edges = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        key = np.sort(all_edges, axis=1)
        uniq, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        tri_edges = inverse.reshape(3, -1).T  # (M, 3)
        return uniq, tri_edges, counts

    def boundary_edges(self):
        """Edges on the boundary (used by exactly one triangle), as (B, 2) vertex pairs."""
        uniq, _, counts = self.edges()
        return uniq[counts == 1]


def rectangle(nx: int, ny: int, x0=0.0, x1=1.0, y0=0.0, y1=1.0) -> Mesh:
    """nx by ny grid of squares, each cut into two triangles along alternating diagonals."""
    xs = np.linspace(x0, x1, nx + 1)
    ys = np.linspace(y0, y1, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    pts = np.column_stack([X.ravel(), Y.ravel()])
    idx = lambda i, j: j * (nx + 1) + i
    tris = []
    for j in range(ny):
        for i in range(nx):
            a, b, c, d = idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)
            if (i + j) % 2 == 0:
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    return Mesh(pts, np.array(tris))


def remove_unused(points, triangles) -> Mesh:
    used = np.unique(triangles)
    remap = -np.ones(len(points), dtype=np.int64)
    remap[used] = np.arange(len(used))
    return Mesh(points[used], remap[triangles])


def lshape(n: int) -> Mesh:
    """The L-shaped domain (-1, 1)^2 without the quadrant (0, 1) x (-1, 0), 2n squares per side."""
    m = rectangle(2 * n, 2 * n, -1, 1, -1, 1)
    c = m.points[m.triangles].mean(axis=1)
    keep = ~((c[:, 0] > 0) & (c[:, 1] < 0))
    return remove_unused(m.points, m.triangles[keep])


def plate_with_hole(radius=1.0, size=5.0, n_radial=8, n_angle=16, grading=1.5) -> Mesh:
    """A quarter of a square plate [0, size]^2 with a circular hole of `radius` at the origin.

    Rays fan out from the hole to the outer square; points along each ray are packed towards the
    hole (where the stress changes fastest) by `grading`. n_angle must be even so the corner
    (size, size) is a mesh vertex.
    """
    assert n_angle % 2 == 0
    th = np.linspace(0, np.pi / 2, n_angle + 1)
    inner = np.column_stack([radius * np.cos(th), radius * np.sin(th)])
    outer = np.empty_like(inner)
    for k, t in enumerate(th):
        if t <= np.pi / 4 + 1e-12:
            outer[k] = (size, size * np.tan(t))
        else:
            outer[k] = (size / np.tan(t), size)
    s = np.linspace(0, 1, n_radial + 1) ** grading
    pts = (inner[None, :, :] * (1 - s)[:, None, None] + outer[None, :, :] * s[:, None, None]).reshape(-1, 2)
    idx = lambda i, k: i * (n_angle + 1) + k
    tris = []
    for i in range(n_radial):
        for k in range(n_angle):
            a, b, c, d = idx(i, k), idx(i, k + 1), idx(i + 1, k + 1), idx(i + 1, k)
            tris += [(a, d, c), (a, c, b)] if (i + k) % 2 == 0 else [(a, d, b), (b, d, c)]
    return Mesh(pts, np.array(tris))


def refine(mesh: Mesh) -> Mesh:
    """Split every triangle into four by joining its edge midpoints."""
    edges, tri_edges, _ = mesh.edges()
    mids = mesh.points[edges].mean(axis=1)
    n = mesh.num_points
    pts = np.vstack([mesh.points, mids])
    t = mesh.triangles
    m01, m12, m20 = (n + tri_edges[:, k] for k in range(3))
    new = np.concatenate([
        np.column_stack([t[:, 0], m01, m20]),
        np.column_stack([t[:, 1], m12, m01]),
        np.column_stack([t[:, 2], m20, m12]),
        np.column_stack([m01, m12, m20]),
    ])
    return Mesh(pts, new)
