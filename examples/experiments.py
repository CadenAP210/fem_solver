"""Reproduces every number and figure in the README:  python examples/experiments.py
Needs matplotlib for the figures. Takes a couple of minutes.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

from fem import FunctionSpace, lshape, rectangle  # noqa: E402
from fem.adapt import bisect, dorfler, estimate, label_longest_edge  # noqa: E402
from fem.assemble import eigenvalues, errors, heat, load, mass, solve_dirichlet, stiffness  # noqa: E402
from fem.exact import Cantilever  # noqa: E402
from fem.problems import cantilever, kirsch, lshape_exact, lshape_grad  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "results"
OUT.mkdir(exist_ok=True)
pi = np.pi
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE, GREEN, GREY = "#2e86ab", "#e07a5f", "#3b9c6e", "#888888"
results = {}


def rate(n, e):
    """Slope of log error against log n (for the last two points)."""
    return np.log(e[-2] / e[-1]) / np.log(n[-1] / n[-2])


# ---------------------------------------------------------------------------- 1. smooth Poisson
print("== Poisson on the unit square, u = sin(pi x) sin(pi y) ==")
u = lambda x, y: np.sin(pi * x) * np.sin(pi * y)
g = lambda x, y: (pi * np.cos(pi * x) * np.sin(pi * y), pi * np.sin(pi * x) * np.cos(pi * y))
f = lambda x, y: 2 * pi * pi * u(x, y)
smooth = {}
for deg in (1, 2):
    rows = []
    for n in (4, 8, 16, 32, 64, 128):
        V = FunctionSpace(rectangle(n, n), deg)
        uh = solve_dirichlet(stiffness(V), load(V, f), V.boundary_dofs(), 0)
        e0, e1 = errors(V, uh, u, g)
        rows.append({"h": 1 / n, "dofs": V.num_dofs, "L2": e0, "H1": e1})
    smooth[deg] = rows
    print(f"  P{deg}: " + "  ".join(f"h=1/{round(1 / r['h'])}: L2 {r['L2']:.2e} H1 {r['H1']:.2e}" for r in rows[::2]))
    h = np.array([r["h"] for r in rows])
    print(f"      rates on the finest meshes: L2 {np.log(rows[-2]['L2'] / rows[-1]['L2']) / np.log(2):.3f}, H1 {np.log(rows[-2]['H1'] / rows[-1]['H1']) / np.log(2):.3f}")
results["poisson_smooth"] = smooth

# ---------------------------------------------------------------------------- 2. L-shape: uniform vs adaptive
print("\n== L-shaped domain, u = r^(2/3) sin(2 theta / 3): uniform vs adaptive refinement ==")
lsh = {}
for deg in (1, 2):
    uni = []
    for n in (2, 4, 8, 16, 32, 64):
        V = FunctionSpace(lshape(n), deg)
        bd = V.boundary_dofs()
        uh = solve_dirichlet(stiffness(V), np.zeros(V.num_dofs), bd, lshape_exact(*V.coords[bd].T))
        uni.append((V.num_dofs, errors(V, uh, lshape_exact, lshape_grad)[1]))
    ada = []
    m = label_longest_edge(lshape(2))
    while True:
        V = FunctionSpace(m, deg)
        bd = V.boundary_dofs()
        uh = solve_dirichlet(stiffness(V), np.zeros(V.num_dofs), bd, lshape_exact(*V.coords[bd].T))
        eta = estimate(V, uh)
        ada.append((V.num_dofs, errors(V, uh, lshape_exact, lshape_grad)[1], float(np.sqrt((eta**2).sum()))))
        if V.num_dofs > 40000:
            break
        if deg == 1 and 700 < V.num_dofs and "mesh" not in lsh:
            lsh["mesh"] = (m.points.copy(), m.triangles.copy(), V.num_dofs)
        m = bisect(m, dorfler(eta, 0.5))
    un, ue = np.array(uni).T
    an, ae, aeta = np.array(ada).T
    # fit rates over the last half of the adaptive sequence
    half = len(an) // 2
    ada_rate = -np.polyfit(np.log(an[half:]), np.log(ae[half:]), 1)[0]
    print(f"  P{deg}: uniform error ~ N^-{rate(un, ue):.3f} ({ue[-1]:.2e} with {int(un[-1])} unknowns);  adaptive ~ N^-{ada_rate:.3f} ({ae[-1]:.2e} with {int(an[-1])} unknowns)")
    print(f"      estimate / true error on the final adaptive mesh: {aeta[-1] / ae[-1]:.2f}")
    lsh[deg] = {"uniform": uni, "adaptive": ada, "uniform_rate": rate(un, ue), "adaptive_rate": ada_rate}
results["lshape"] = {k: v for k, v in lsh.items() if k != "mesh"}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
for deg, col in ((1, BLUE), (2, ORANGE)):
    un, ue = np.array(lsh[deg]["uniform"]).T
    an, ae, _ = np.array(lsh[deg]["adaptive"]).T
    ax1.loglog(un, ue, "o--", color=col, ms=4, label=f"P{deg} uniform  (N^-{lsh[deg]['uniform_rate']:.2f})")
    ax1.loglog(an, ae, "-", color=col, lw=2, label=f"P{deg} adaptive (N^-{lsh[deg]['adaptive_rate']:.2f})")
ax1.set_xlabel("unknowns N")
ax1.set_ylabel("energy error |u - u_h|_1")
ax1.set_title("L-shaped domain: error against problem size")
ax1.legend(frameon=False, fontsize=9)
pts, tris, nd = lsh["mesh"]
ax2.triplot(Triangulation(pts[:, 0], pts[:, 1], tris), lw=0.3, color="#333")
ax2.set_aspect("equal")
ax2.set_axis_off()
ax2.set_title(f"An adaptive P1 mesh ({nd} unknowns): refined into the corner")
fig.tight_layout()
fig.savefig(OUT / "lshape.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------- 3. Kirsch
print("\n== Plate with a hole under tension (Kirsch): peak stress, exact value 3 ==")
kir = {}
for deg in (1, 2):
    rows = []
    for k in (1, 2, 4, 8, 16):
        r = kirsch(k, deg)
        rows.append({"dofs": r["dofs"], "sxx_at_hole": float(r["sxx_at_hole"]), "energy_error": float(r["energy_error"])})
        if deg == 2 and k == 4:
            field = r
    kir[deg] = rows
    n = np.array([r["dofs"] for r in rows])
    e = np.array([r["energy_error"] for r in rows])
    print(f"  P{deg}: " + ", ".join(f"{r['sxx_at_hole']:.4f}" for r in rows) + f"   energy error ~ N^-{rate(n, e):.2f}")
results["kirsch"] = kir

m, s = field["mesh"], field["stress"]
fig, ax = plt.subplots(figsize=(6.2, 5))
tri = Triangulation(m.points[:, 0], m.points[:, 1], m.triangles)
# mirror the quarter into the full plate around the hole (symmetric about both axes)
for sx in (1, -1):
    for sy in (1, -1):
        t2 = Triangulation(sx * m.points[:, 0], sy * m.points[:, 1], m.triangles)
        cs = ax.tricontourf(t2, s[:, 0], levels=np.linspace(-1.1, 3.1, 22), cmap="RdBu_r")
ax.add_patch(plt.Circle((0, 0), 1, color="white", zorder=3))
ax.set_aspect("equal")
ax.set_xlim(-5, 5)
ax.set_ylim(-5, 5)
ax.set_title("σxx around a hole, plate pulled along x (σ = 1 far away)")
fig.colorbar(cs, ax=ax, shrink=0.85, label="σxx")
ax.annotate("peak 3.0 at the\ntop and bottom of the hole", (0, 1), (-4.6, 3.4), arrowprops={"arrowstyle": "->"}, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "kirsch.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------------------- 4. cantilever
cb = Cantilever()
print(f"\n== Cantilever, length 10, depth 1: tip deflection (exact {cb.tip_deflection():.6f}, beam theory {cb.beam_theory_deflection():.4f}) ==")
cant = {}
for deg in (1, 2):
    rows = []
    for nx, ny in ((10, 1), (20, 2), (40, 4), (80, 8), (160, 16)):
        tip, err = cantilever(cb, nx, ny, deg)
        rows.append({"mesh": f"{nx}x{ny}", "tip": float(tip), "fraction": float(tip / cb.tip_deflection()), "energy_error": float(err)})
    cant[deg] = rows
    print(f"  P{deg}: " + ", ".join(f"{r['mesh']} {100 * r['fraction']:.2f}%" for r in rows))
results["cantilever"] = cant

# ---------------------------------------------------------------------------- 5. heat equation
print("\n== Heat equation, u = exp(-2 pi^2 t) sin(pi x) sin(pi y), error at t = 0.1 ==")
V = FunctionSpace(rectangle(32, 32), 2)
K, M = stiffness(V), mass(V)
u0 = V.interpolate(u)
exact = np.exp(-2 * pi * pi * 0.1) * u0
bd = V.boundary_dofs()
hres = {}
for theta, name in ((1.0, "backward Euler"), (0.5, "Crank-Nicolson")):
    rows = []
    for steps in (5, 10, 20, 40, 80, 160):
        uh = heat(K, M, u0, lambda t: np.zeros(V.num_dofs), 0.1, steps, theta, bd)
        rows.append((steps, float(np.abs(uh - exact).max())))
    st, er = np.array(rows).T
    hres[name] = {"rows": rows, "order": float(np.log2(er[-3] / er[-2]))}
    print(f"  {name:15s}: " + ", ".join(f"{int(a)} steps {b:.1e}" for a, b in rows) + f"   order {hres[name]['order']:.2f}")
results["heat"] = hres

# ---------------------------------------------------------------------------- 6. eigenvalues
print("\n== Vibration modes of a square drum: eigenvalues / pi^2 (exact m^2 + n^2) ==")
exact_eigs = np.sort([a * a + b * b for a in range(1, 8) for b in range(1, 8)])[:8]
eig = {}
for deg in (1, 2):
    for n in (8, 32):
        V = FunctionSpace(rectangle(n, n), deg)
        free = np.setdiff1d(np.arange(V.num_dofs), V.boundary_dofs())
        lam = eigenvalues(stiffness(V), mass(V), free, k=8) / pi**2
        eig[f"P{deg} h=1/{n}"] = lam.tolist()
        print(f"  P{deg}, h = 1/{n:<3d}: " + "  ".join(f"{x:.4f}" for x in lam))
print("  exact:          " + "  ".join(f"{x:<6d}" for x in exact_eigs))
results["eigenvalues"] = eig

# ---------------------------------------------------------------------------- convergence figure
fig, ax = plt.subplots(figsize=(6, 4.4))
for deg, col in ((1, BLUE), (2, ORANGE)):
    h = np.array([r["h"] for r in smooth[deg]])
    ax.loglog(h, [r["L2"] for r in smooth[deg]], "o-", color=col, ms=4, label=f"P{deg}, L2 error")
    ax.loglog(h, [r["H1"] for r in smooth[deg]], "s--", color=col, ms=4, label=f"P{deg}, gradient error")
for p, y0 in ((1, 0.6), (2, 0.06), (3, 0.004)):
    hh = np.array([1 / 128, 1 / 4])
    ax.loglog(hh, y0 * (hh / 0.25) ** p, ":", color=GREY, lw=1)
    ax.text(0.27, y0 * 1.05, f"h^{p}", color=GREY, fontsize=9)
ax.set_xlabel("mesh size h")
ax.set_ylabel("error")
ax.set_title("Poisson on the unit square")
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "convergence.png", dpi=150)
plt.close(fig)

(OUT / "results.json").write_text(json.dumps(results, indent=1, default=float))
print("\nwrote results/")
