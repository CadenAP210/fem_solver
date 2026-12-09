"""Assembly of global matrices and vectors, boundary conditions, solvers and error norms.

Everything is vectorised over elements: local matrices for all triangles are built at once with
einsum and summed into a sparse matrix.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .space import LINE_POINTS, LINE_WEIGHTS, FunctionSpace, line_shape


def _scatter(rows_cols, local, n):
    """Sum local matrices (M, k, k) with global indices (M, k) into an n x n sparse matrix."""
    M, k = rows_cols.shape
    r = np.repeat(rows_cols, k, axis=1).ravel()
    c = np.tile(rows_cols, (1, k)).ravel()
    return sp.csr_matrix((local.ravel(), (r, c)), shape=(n, n))


def stiffness(V: FunctionSpace, kappa=None) -> sp.csr_matrix:
    """K_ij = integral of kappa grad(phi_i) . grad(phi_j)."""
    w = V.weights
    if kappa is not None:
        w = w * kappa(V.qpoints[..., 0], V.qpoints[..., 1])
    local = np.einsum("mq,mqid,mqjd->mij", w, V.grads, V.grads)
    return _scatter(V.cells, local, V.num_dofs)


def mass(V: FunctionSpace) -> sp.csr_matrix:
    """M_ij = integral of phi_i phi_j."""
    local = np.einsum("mq,qi,qj->mij", V.weights, V.N, V.N)
    return _scatter(V.cells, local, V.num_dofs)


def load(V: FunctionSpace, f) -> np.ndarray:
    """b_i = integral of f phi_i."""
    fq = f(V.qpoints[..., 0], V.qpoints[..., 1])
    local = np.einsum("mq,mq,qi->mi", V.weights, fq, V.N)
    return np.bincount(V.cells.ravel(), local.ravel(), minlength=V.num_dofs)


def solve_dirichlet(A, b, dofs, values) -> np.ndarray:
    """Solve A u = b with u[dofs] = values, by moving the known values to the right-hand side."""
    n = A.shape[0]
    u = np.zeros(n)
    u[dofs] = values
    free = np.setdiff1d(np.arange(n), dofs)
    A = A.tocsr()
    rhs = b[free] - A[free][:, dofs] @ u[dofs]
    u[free] = spla.spsolve(A[free][:, free].tocsc(), rhs)
    return u


def errors(V: FunctionSpace, u, exact, exact_grad):
    """L2 error and H1 seminorm error of u against an exact solution."""
    val, grad = V.evaluate(u)
    x, y = V.qpoints[..., 0], V.qpoints[..., 1]
    e0 = val - exact(x, y)
    gx, gy = exact_grad(x, y)
    e1 = (grad[..., 0] - gx) ** 2 + (grad[..., 1] - gy) ** 2
    return np.sqrt(np.sum(V.weights * e0**2)), np.sqrt(np.sum(V.weights * e1))


# ---------------------------------------------------------------------------- linear elasticity
def elasticity_matrix(E, nu, plane="stress"):
    """Voigt-notation D with sigma = D epsilon, epsilon = (exx, eyy, 2 exy)."""
    if plane == "stress":
        c = E / (1 - nu**2)
        return c * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    c = E / ((1 + nu) * (1 - 2 * nu))
    return c * np.array([[1 - nu, nu, 0], [nu, 1 - nu, 0], [0, 0, (1 - 2 * nu) / 2]])


def vector_cells(V: FunctionSpace):
    """Global indices of the two displacement components: dof 2 i is u_x at node i, 2 i + 1 is u_y."""
    c = V.cells
    out = np.empty((c.shape[0], 2 * c.shape[1]), dtype=np.int64)
    out[:, 0::2] = 2 * c
    out[:, 1::2] = 2 * c + 1
    return out


def strain_matrix(V: FunctionSpace):
    """B (M, Q, 3, 2n) mapping element displacements to strains at each quadrature point."""
    g = V.grads
    M, Q, n, _ = g.shape
    B = np.zeros((M, Q, 3, 2 * n))
    B[:, :, 0, 0::2] = g[..., 0]
    B[:, :, 1, 1::2] = g[..., 1]
    B[:, :, 2, 0::2] = g[..., 1]
    B[:, :, 2, 1::2] = g[..., 0]
    return B


def elasticity_stiffness(V: FunctionSpace, D) -> sp.csr_matrix:
    B = strain_matrix(V)
    local = np.einsum("mq,mqai,ab,mqbj->mij", V.weights, B, D, B)
    return _scatter(vector_cells(V), local, 2 * V.num_dofs)


def traction_load(V: FunctionSpace, traction, where) -> np.ndarray:
    """Load vector from a surface traction t(x, y) -> (tx, ty) on boundary edges whose midpoint
    satisfies where(x, y)."""
    b = np.zeros(2 * V.num_dofs)
    mid = V.mesh.points[V.boundary_edge_vertices].mean(axis=1)
    sel = where(mid[:, 0], mid[:, 1])
    ends = V.mesh.points[V.boundary_edge_vertices[sel]]  # (B, 2, 2)
    dofs = V.boundary_edge_dofs[sel]
    length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
    N = line_shape(V.degree, LINE_POINTS)  # (G, k)
    xq = ends[:, 0, None, :] + LINE_POINTS[None, :, None] * (ends[:, 1] - ends[:, 0])[:, None, :]
    tx, ty = traction(xq[..., 0], xq[..., 1])
    w = LINE_WEIGHTS[None, :] * length[:, None]
    for comp, t in ((0, tx), (1, ty)):
        local = np.einsum("bg,bg,gk->bk", w, t, N)
        np.add.at(b, 2 * dofs + comp, local)
    return b


def stresses_at_nodes(V: FunctionSpace, u, D):
    """Stress (sxx, syy, sxy) at each vertex: average over the triangles sharing it of the stress
    each triangle's displacement field gives at that vertex."""
    from .space import shape

    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    _, dN_ref = shape(V.degree, corners)  # (3, n, 2)
    g = np.einsum("qnk,mkd->mqnd", dN_ref, V.Jinv)  # (M, 3, n, 2)
    ue = u[vector_cells(V)]  # (M, 2n)
    ux, uy = ue[:, 0::2], ue[:, 1::2]
    exx = np.einsum("mn,mqn->mq", ux, g[..., 0])
    eyy = np.einsum("mn,mqn->mq", uy, g[..., 1])
    gxy = np.einsum("mn,mqn->mq", ux, g[..., 1]) + np.einsum("mn,mqn->mq", uy, g[..., 0])
    s = np.einsum("ab,mqb->mqa", D, np.stack([exx, eyy, gxy], axis=-1))  # (M, 3 corners, 3)
    nv = V.mesh.num_points
    out = np.zeros((nv, 3))
    cnt = np.bincount(V.mesh.triangles.ravel(), minlength=nv)
    for a in range(3):
        out[:, a] = np.bincount(V.mesh.triangles.ravel(), s[..., a].ravel(), minlength=nv) / cnt
    return out


def energy_norm_error(V: FunctionSpace, u, D, exact_stress):
    """sqrt( integral (sigma_h - sigma) . D^-1 (sigma_h - sigma) ): the error in strain energy."""
    B = strain_matrix(V)
    eps = np.einsum("mqai,mi->mqa", B, u[vector_cells(V)])
    sig_h = eps @ D.T
    sx, sy, sxy = exact_stress(V.qpoints[..., 0], V.qpoints[..., 1])
    diff = sig_h - np.stack([sx, sy, sxy], axis=-1)
    Dinv = np.linalg.inv(D)
    return np.sqrt(np.sum(V.weights * np.einsum("mqa,ab,mqb->mq", diff, Dinv, diff)))


# ---------------------------------------------------------------------------- time and eigenvalues
def heat(K, M, u0, f, t_end, steps, theta=0.5, dirichlet=None):
    """Solve M u' + K u = F(t) with the theta method (0.5 = Crank-Nicolson, 1 = backward Euler).

    f(t) returns the load vector at time t. dirichlet = (dofs) held at zero.
    """
    dt = t_end / steps
    n = M.shape[0]
    free = np.setdiff1d(np.arange(n), dirichlet if dirichlet is not None else [])
    A = (M + theta * dt * K).tocsr()[free][:, free].tocsc()
    Bm = (M - (1 - theta) * dt * K).tocsr()
    lu = spla.splu(A)
    u = u0.copy()
    for k in range(steps):
        t0, t1 = k * dt, (k + 1) * dt
        rhs = Bm @ u + dt * (theta * f(t1) + (1 - theta) * f(t0))
        u_new = np.zeros(n)
        u_new[free] = lu.solve(rhs[free])
        u = u_new
    return u


def eigenvalues(K, M, free, k=10):
    """The k smallest eigenvalues of K x = lambda M x restricted to the free dofs."""
    Kf = K.tocsr()[free][:, free].tocsc()
    Mf = M.tocsr()[free][:, free].tocsc()
    vals = spla.eigsh(Kf, k=k, M=Mf, sigma=0, which="LM", return_eigenvectors=False)
    return np.sort(vals)
