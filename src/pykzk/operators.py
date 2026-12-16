"""The transverse Laplacian with its perfectly matched layer, and the wide-angle Pade step."""

from __future__ import annotations

import math

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from pykzk._types import ComplexArray, RealArray


def pml_stretch(r: RealArray, pml: float) -> tuple[ComplexArray, ComplexArray]:
    """The complex coordinate stretch u = 1/s(r) of the PML and its derivative du/dr.

    The phase phi rises linearly from 0 at R - pml to 1 at R - pml/2 and stays 1 to R, so
    u = exp(-i pi phi / 4) turns from 1 to exp(-i pi/4) across the first half of the layer.
    """
    radius = float(r[-1])
    ramp = (r > radius - pml) & (r < radius - pml / 2.0)
    phi = np.clip(2.0 * (r - radius + pml) / pml, 0.0, 1.0)
    u = np.exp(-1j * math.pi * phi / 4.0)
    du = (-1j * math.pi / (2.0 * pml)) * u * ramp
    return u, du


def transverse_laplacian(r: RealArray, pml: float) -> sp.csr_matrix:
    """Second-order finite differences of d^2/dr^2 + (1/r) d/dr in the PML-stretched coordinate.

    With d/dr -> u d/dr the operator is u (u D2 + (u/r + u') D1). On the axis, symmetry
    (p_{-1} = p_1) and l'Hopital's rule, (1/r) dp/dr -> d^2p/dr^2, give 4 (p_1 - p_0)/dr^2.
    The far boundary is p = 0 (the PML has absorbed the field by then).
    """
    n = r.size
    dr = float(r[1] - r[0])
    u, du = pml_stretch(r, pml)
    inv_r = np.zeros(n)
    inv_r[1:] = 1.0 / r[1:]
    ones = np.ones(n)
    d1 = sp.diags([-ones[1:], ones[1:]], [-1, 1], shape=(n, n)) / (2.0 * dr)
    d2 = sp.diags([ones[1:], -2.0 * ones, ones[1:]], [-1, 0, 1], shape=(n, n)) / dr**2
    a = sp.diags(u) @ (sp.diags(u) @ d2 + sp.diags(u * inv_r + du) @ d1)
    a = a.tolil()
    a[0, 0] = -4.0 * u[0] ** 2 / dr**2
    a[0, 1] = 4.0 * u[0] ** 2 / dr**2
    return a.tocsr()


def pade_coefficients(order: int, k: float, dz: float) -> list[complex]:
    """Coefficients of the factors I + c A/k^2 of one step of the wide-angle equation.

    Order 1: the (1,1) Pade step P1^{-1} P2 (``BuildPade11operators.m``) returns
    [c1, c2]; order 2: the (1,2) step P1^{-1} P2^{-1} P3 (``BuildPade12operators.m``)
    returns [c1, c2, c3]. ``s = i k dz``.
    """
    s = 1j * k * dz
    if order == 1:
        return [0.25 * (1.0 - s), 0.25 * (1.0 + s)]
    root = np.sqrt((((2.0 * s + 6.0) * s - 6.0) * s - 18.0) * s - 9.0)
    mu_plus = (3.0 - 2.0 * s * s + 1j * root) / 12.0 / (1.0 + s)
    mu_minus = (3.0 - 2.0 * s * s - 1j * root) / 12.0 / (1.0 + s)
    epsilon = ((s + 3.0) * s + 3.0) / 6.0 / (1.0 + s)
    return [complex(mu_plus), complex(mu_minus), complex(epsilon)]


class DiffractionStep:
    """One step dz of diffraction for every harmonic at once.

    The operators of all K harmonics are stacked block-diagonally, one tridiagonal block per
    harmonic, and factorised once per layer (without fill-in), so that a step is one sparse
    solve for the whole field (two for ``order=2``).
    """

    def __init__(self, laplacian: sp.csr_matrix, k: float, dz: float, harmonics: int, order: int = 1) -> None:
        if order not in (1, 2):
            raise ValueError("order must be 1 or 2")
        self.order = order
        self.shape = (laplacian.shape[0], harmonics)
        n = np.arange(1, harmonics + 1)
        kn = k * n
        coefs = np.array([pade_coefficients(order, float(kk), dz) for kk in kn])  # (K, order + 1)
        eye = sp.identity(laplacian.shape[0] * harmonics, dtype=complex, format="csc")

        def block(c: ComplexArray) -> sp.csc_matrix:
            return (eye + sp.kron(sp.diags(c / kn**2), laplacian, format="csc")).tocsc()

        def lu(c: ComplexArray):  # noqa: ANN202 - SuperLU has no public type
            return splu(block(c), permc_spec="NATURAL", options={"SymmetricMode": True})

        if order == 1:
            self._solves = [lu(coefs[:, 0])]
            self._multiply = block(coefs[:, 1])
        else:
            self._solves = [lu(coefs[:, 1]), lu(coefs[:, 0])]
            self._multiply = block(coefs[:, 2])

    def __call__(self, p: ComplexArray) -> ComplexArray:
        """The field after one step: ``p`` has shape (nr, K)."""
        x = self._multiply @ p.T.ravel()
        for lu in self._solves:
            x = lu.solve(x)
        return np.ascontiguousarray(x.reshape(self.shape[1], self.shape[0]).T)
