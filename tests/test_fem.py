import numpy as np
import pytest

from fem import FunctionSpace, lshape, plate_with_hole, rectangle, refine
from fem.adapt import bisect, dorfler, estimate, label_longest_edge
from fem.assemble import (eigenvalues, elasticity_matrix, elasticity_stiffness, energy_norm_error, errors, heat, load,
                          mass, solve_dirichlet, stiffness, stresses_at_nodes, traction_load)
from fem.exact import Cantilever, kirsch_stress
from fem.problems import kirsch, lshape_exact, lshape_grad, cantilever

pi = np.pi


def conforming(mesh):
    _, _, counts = mesh.edges()
    return counts.max() <= 2


def test_meshes_have_the_right_area():
    assert np.isclose(rectangle(7, 5, 0, 2, 0, 3).signed_areas().sum(), 6)
    assert np.isclose(lshape(4).signed_areas().sum(), 3)
    m = plate_with_hole(1, 5, 8, 16)
    assert np.isclose(m.signed_areas().sum(), 25 - pi / 4, rtol=2e-3)  # the hole is approximated by chords
    r = refine(lshape(3))
    assert np.isclose(r.signed_areas().sum(), 3) and r.num_triangles == 4 * lshape(3).num_triangles
    assert all(conforming(x) for x in (r, m))


def test_newest_vertex_bisection_stays_conforming():
    rng = np.random.default_rng(0)
    m = label_longest_edge(lshape(2))
    for _ in range(15):
        m = bisect(m, rng.choice(m.num_triangles, size=max(1, m.num_triangles // 5), replace=False))
        assert conforming(m)
        assert np.isclose(m.signed_areas().sum(), 3)
        assert (m.signed_areas() > 0).all()
    # angles do not degenerate: bisection produces only a few similarity classes of triangle
    p = m.points[m.triangles]
    e = np.stack([np.linalg.norm(p[:, i] - p[:, (i + 1) % 3], axis=1) for i in range(3)], axis=1)
    assert (e.max(axis=1) ** 2 / (2 * m.signed_areas())).max() < 5


@pytest.mark.parametrize("degree", [1, 2])
def test_patch_test_reproduces_polynomials_exactly(degree):
    """A method of degree k must get any degree-k solution exactly, on any mesh."""
    rng = np.random.default_rng(1)
    m = rectangle(4, 4)
    m.points[(m.points[:, 0] > 0) & (m.points[:, 0] < 1) & (m.points[:, 1] > 0) & (m.points[:, 1] < 1)] += rng.uniform(-0.08, 0.08, (9, 2))
    V = FunctionSpace(m, degree)
    if degree == 1:
        u, f = (lambda x, y: 1 + 2 * x - 3 * y), (lambda x, y: 0 * x)
    else:
        u, f = (lambda x, y: x * x - 2 * x * y + 3 * y * y + x), (lambda x, y: -8 + 0 * x)
    bd = V.boundary_dofs()
    uh = solve_dirichlet(stiffness(V), load(V, f), bd, u(*V.coords[bd].T))
    np.testing.assert_allclose(uh, u(*V.coords.T), atol=1e-12)


@pytest.mark.parametrize("degree,l2_rate,h1_rate", [(1, 2, 1), (2, 3, 2)])
def test_poisson_converges_at_the_theoretical_rate(degree, l2_rate, h1_rate):
    u = lambda x, y: np.sin(pi * x) * np.sin(pi * y)
    g = lambda x, y: (pi * np.cos(pi * x) * np.sin(pi * y), pi * np.sin(pi * x) * np.cos(pi * y))
    f = lambda x, y: 2 * pi * pi * u(x, y)
    errs = []
    for n in (8, 16, 32):
        V = FunctionSpace(rectangle(n, n), degree)
        uh = solve_dirichlet(stiffness(V), load(V, f), V.boundary_dofs(), 0)
        errs.append(errors(V, uh, u, g))
    errs = np.array(errs)
    rates = np.log2(errs[:-1] / errs[1:])
    assert abs(rates[-1, 0] - l2_rate) < 0.05 and abs(rates[-1, 1] - h1_rate) < 0.05


def test_elasticity_has_three_rigid_body_modes_and_reproduces_uniform_stress():
    V = FunctionSpace(rectangle(3, 3), 2)
    D = elasticity_matrix(200.0, 0.3)
    K = elasticity_stiffness(V, D).toarray()
    w = np.linalg.eigvalsh(K)
    assert (np.abs(w[:3]) < 1e-9 * w[-1]).all() and w[3] > 1e-6 * w[-1]
    # a uniform tension sxx = 1 is solved exactly
    b = traction_load(V, lambda x, y: (np.where(x > 0.5, 1.0, -1.0), 0 * x), lambda x, y: (x < 1e-9) | (x > 1 - 1e-9))
    pin = np.argmin(np.hypot(*V.coords.T))
    corner_y = np.argmin(np.hypot(V.coords[:, 0] - 1, V.coords[:, 1]))
    u = solve_dirichlet(elasticity_stiffness(V, D), b, np.array([2 * pin, 2 * pin + 1, 2 * corner_y + 1]), 0)
    s = stresses_at_nodes(V, u, D)
    np.testing.assert_allclose(s, np.tile([1, 0, 0], (len(s), 1)), atol=1e-10)


def test_cantilever_quadratic_elements_match_the_exact_solution():
    cb = Cantilever()
    tip, err = cantilever(cb, 80, 8, 2)
    assert abs(tip - cb.tip_deflection()) < 1e-4 * cb.tip_deflection()
    tip1, _ = cantilever(cb, 20, 2, 1)
    assert tip1 < 0.7 * cb.tip_deflection()  # linear triangles lock in bending


def test_kirsch_stress_concentration():
    res = kirsch(8, degree=2)
    assert abs(res["sxx_at_hole"] - 3.0) < 0.01
    assert res["energy_error"] < 0.003


def test_kirsch_exact_solution_is_in_equilibrium():
    x, y, h = 1.7, 0.9, 1e-5
    sxx = lambda x, y: kirsch_stress(x, y)[0]
    syy = lambda x, y: kirsch_stress(x, y)[1]
    sxy = lambda x, y: kirsch_stress(x, y)[2]
    d = lambda f, dx, dy: (f(x + dx, y + dy) - f(x - dx, y - dy)) / (2 * h)
    assert abs(d(sxx, h, 0) + d(sxy, 0, h)) < 1e-8
    assert abs(d(sxy, h, 0) + d(syy, 0, h)) < 1e-8
    # traction-free hole and the right far field
    assert abs(kirsch_stress(np.array(0.0), np.array(1.0))[0] - 3) < 1e-12
    assert np.allclose(kirsch_stress(np.array(1e4), np.array(3e3)), (1, 0, 0), atol=1e-6)


@pytest.mark.parametrize("theta,order", [(1.0, 1), (0.5, 2)])
def test_heat_equation_time_order(theta, order):
    V = FunctionSpace(rectangle(24, 24), 2)
    K, M = stiffness(V), mass(V)
    u0 = V.interpolate(lambda x, y: np.sin(pi * x) * np.sin(pi * y))
    exact = np.exp(-2 * pi * pi * 0.1) * u0
    bd = V.boundary_dofs()
    errs = [np.abs(heat(K, M, u0, lambda t: np.zeros(V.num_dofs), 0.1, n, theta, bd) - exact).max() for n in (10, 20, 40)]
    rate = np.log2(errs[1] / errs[2])
    assert abs(rate - order) < 0.15, errs


def test_eigenvalues_of_the_square_converge_from_above():
    exact = np.sort([pi * pi * (a * a + b * b) for a in range(1, 6) for b in range(1, 6)])[:6]
    V = FunctionSpace(rectangle(16, 16), 2)
    free = np.setdiff1d(np.arange(V.num_dofs), V.boundary_dofs())
    lam = eigenvalues(stiffness(V), mass(V), free, k=6)
    assert (lam >= exact - 1e-9).all()
    np.testing.assert_allclose(lam, exact, rtol=5e-4)


def test_adaptive_refinement_beats_uniform_on_the_l_shape():
    m = label_longest_edge(lshape(2))
    for _ in range(25):
        V = FunctionSpace(m, 1)
        bd = V.boundary_dofs()
        u = solve_dirichlet(stiffness(V), np.zeros(V.num_dofs), bd, lshape_exact(*V.coords[bd].T))
        eta = estimate(V, u)
        m = bisect(m, dorfler(eta, 0.5))
    _, adaptive_err = errors(V, u, lshape_exact, lshape_grad)
    # the estimate tracks the true error within a modest constant factor
    assert 1 < np.sqrt((eta**2).sum()) / adaptive_err < 4
    # uniform refinement with more unknowns is still worse
    U = FunctionSpace(lshape(48), 1)
    bd = U.boundary_dofs()
    uu = solve_dirichlet(stiffness(U), np.zeros(U.num_dofs), bd, lshape_exact(*U.coords[bd].T))
    assert U.num_dofs > V.num_dofs
    assert errors(U, uu, lshape_exact, lshape_grad)[1] > 2 * adaptive_err
