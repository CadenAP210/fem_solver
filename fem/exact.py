"""Exact solutions used to check the solver."""

from __future__ import annotations

import numpy as np


def kirsch_stress(x, y, S=1.0, a=1.0):
    """Stress around a circular hole of radius a in an infinite plate pulled with stress S along x
    (Kirsch, 1898). Returns (sxx, syy, sxy)."""
    r2 = x * x + y * y
    th = np.arctan2(y, x)
    q = a * a / r2
    c2, s2 = np.cos(2 * th), np.sin(2 * th)
    srr = S / 2 * (1 - q) + S / 2 * (1 - 4 * q + 3 * q * q) * c2
    stt = S / 2 * (1 + q) - S / 2 * (1 + 3 * q * q) * c2
    srt = -S / 2 * (1 + 2 * q - 3 * q * q) * s2
    c, s = np.cos(th), np.sin(th)
    sxx = srr * c * c + stt * s * s - 2 * srt * s * c
    syy = srr * s * s + stt * c * c + 2 * srt * s * c
    sxy = (srr - stt) * s * c + srt * (c * c - s * s)
    return sxx, syy, sxy


class Cantilever:
    """A cantilever of length L and depth D (unit thickness, plane stress) clamped at x = 0 and
    loaded by a total shear force P at x = L, distributed parabolically. The exact elasticity
    solution (Timoshenko & Goodier, Theory of Elasticity, section 21) is a cubic polynomial."""

    def __init__(self, L=10.0, D=1.0, E=1000.0, nu=0.3, P=1.0):
        self.L, self.D, self.E, self.nu, self.P = L, D, E, nu, P
        self.I = D**3 / 12

    def displacement(self, x, y):
        L, D, E, nu, P, I = self.L, self.D, self.E, self.nu, self.P, self.I
        ux = -P * y / (6 * E * I) * ((6 * L - 3 * x) * x + (2 + nu) * (y * y - D * D / 4))
        uy = P / (6 * E * I) * (3 * nu * y * y * (L - x) + (4 + 5 * nu) * D * D * x / 4 + (3 * L - x) * x * x)
        return ux, uy

    def stress(self, x, y):
        L, D, P, I = self.L, self.D, self.P, self.I
        sxx = -P * (L - x) * y / I
        sxy = P / (2 * I) * (D * D / 4 - y * y)
        return sxx, np.zeros_like(x), sxy

    def tip_deflection(self):
        """Exact u_y at (L, 0): bending P L^3 / 3EI plus a shear correction."""
        return self.displacement(np.array(self.L), np.array(0.0))[1]

    def beam_theory_deflection(self):
        """Euler-Bernoulli beam theory: P L^3 / (3 E I)."""
        return self.P * self.L**3 / (3 * self.E * self.I)
