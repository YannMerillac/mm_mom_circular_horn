"""Champ lointain, directivité et diagrammes (section 4.8 du rapport).

Le vecteur de rayonnement est réduit aux mêmes transformées de Hankel que
la matrice d'admittance.  Pour chaque direction ``(theta, phi)`` du
demi-espace ``z > 0``, on évalue

    A(theta, phi) = r_hat x [ z_hat x Etilde_a(-k_t) ],

où ``Etilde_a`` est la transformée du champ d'ouverture.  Le champ lointain
vérifie alors ``r exp(i k0 r) E_ff = -i k0/(2 pi) A``, de sorte que

    U = r^2/(2 eta0) |E_ff|^2 = k0^2/(8 pi^2 eta0) |A|^2,

et la directivité est ``D = 4 pi U / P_rad = k0^2 |A|^2 / (2 pi eta0 P_rad)``.
"""

from __future__ import annotations

import numpy as np

from .constants import eta0, gauss_legendre
from .horn import HornSolution


def far_field_vector(sol: HornSolution, theta, phi):
    """Vecteur ``A(theta, phi) = r_hat x [z_hat x Etilde_a(-k_t)]``.

    Returns
    -------
    ndarray of shape (len(theta), len(phi), 3)
        Vecteur cartésien complexe ; le facteur global ``-i k0/(2 pi)`` et
        la décroissance ``exp(-i k0 r)/r`` sont omis.
    """
    fs = sol.fs
    k0 = fs.k0
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    phi = np.atleast_1d(np.asarray(phi, dtype=float))
    out = np.zeros((len(theta), len(phi), 3), dtype=complex)

    for it, th in enumerate(theta):
        kt = np.array([k0 * np.sin(th)])
        hankels = fs.hankel_transforms(kt)
        # (Nmodes, 1, Nphi, 2)
        E = fs.transforms(kt, hankels, phi)[:, 0, :, :]
        # Etilde(-k_t) = conj(Etilde(k_t)) pour des modes réels.
        Et = np.einsum("m,mpi->pi", sol.V, np.conj(E), optimize=True)
        z_cross_Et = np.stack([-Et[:, 1], Et[:, 0]], axis=-1)
        z_cross_Et = np.concatenate(
            [z_cross_Et, np.zeros((len(phi), 1), dtype=complex)], axis=1
        )

        rh = np.stack(
            [
                np.sin(th) * np.cos(phi),
                np.sin(th) * np.sin(phi),
                np.full_like(phi, np.cos(th)),
            ],
            axis=-1,
        )
        out[it] = np.cross(rh, z_cross_Et)
    return out


def directivity(sol: HornSolution, theta, phi):
    """Directivité ``D(theta, phi)`` rapportée à la puissance ``P_rad``."""
    A = far_field_vector(sol, theta, phi)
    k0 = sol.fs.k0
    E2r2 = (k0 / (2.0 * np.pi)) ** 2 * np.sum(np.abs(A) ** 2, axis=-1)
    return 4.0 * np.pi * E2r2 / (2.0 * eta0 * sol.P_rad)


def far_field_power(sol: HornSolution, ntheta: int = 80, nphi: int = 180):
    """Puissance rayonnée intégrée depuis le champ lointain.

    Quadrature de Gauss--Legendre en ``theta`` et règle du trapèze en
    ``phi`` sur le demi-espace ``z > 0``.  Doit coïncider avec ``P_rad``.
    """
    theta, w_theta = gauss_legendre(0.0, 0.5 * np.pi, ntheta)
    phi = 2.0 * np.pi * (np.arange(nphi) + 0.5) / nphi
    A = far_field_vector(sol, theta, phi)
    k0 = sol.fs.k0
    E2r2 = (k0 / (2.0 * np.pi)) ** 2 * np.sum(np.abs(A) ** 2, axis=-1)
    integral = np.sum(
        E2r2 * np.sin(theta)[:, None] * w_theta[:, None]
    ) * (2.0 * np.pi / nphi)
    return 0.5 / eta0 * integral


def pattern_cuts(sol: HornSolution, ntheta: int = 721):
    """Coupes principales : plan E (phi = 90 deg) et plan H (phi = 0)."""
    theta = np.linspace(0.0, 0.5 * np.pi, ntheta)
    D_E = directivity(sol, theta, [0.5 * np.pi])[:, 0]
    D_H = directivity(sol, theta, [0.0])[:, 0]
    return theta, D_E, D_H


def _half_level_crossing(theta, D, idx, half, step):
    """Abscisse où D croise ``half`` entre ``idx`` et ``idx + step``."""
    i0 = idx
    i1 = idx + step
    if i1 < 0 or i1 >= len(D):
        return theta[i0]
    d0, d1 = D[i0] - half, D[i1] - half
    if d1 == d0:
        return theta[i0]
    return theta[i0] + (theta[i1] - theta[i0]) * (-d0) / (d1 - d0)


def half_power_beamwidth(theta, D):
    """Largeur à mi-puissance (dans l'unité de ``theta``) et direction du max.

    La largeur est interpolée linéairement entre les deux points encadrant
    le niveau ``-3 dB``.  Si le maximum est sur l'axe ``theta = 0``, elle est
    comptée des deux côtés de l'axe.
    """
    theta = np.asarray(theta, dtype=float)
    D = np.asarray(D, dtype=float)
    peak = int(np.argmax(D))
    half = 0.5 * D[peak]

    i = peak
    while i + 1 < len(D) and D[i + 1] > half:
        i += 1
    j = peak
    while j - 1 >= 0 and D[j - 1] > half:
        j -= 1

    if j == 0:
        # Maximum sur l'axe : la nappe est symétrique par rapport à theta = 0.
        tc = _half_level_crossing(theta, D, i, half, +1)
        return 2.0 * tc, theta[peak]

    t_left = _half_level_crossing(theta, D, j, half, -1)
    t_right = _half_level_crossing(theta, D, i, half, +1)
    return t_right - t_left, theta[peak]
