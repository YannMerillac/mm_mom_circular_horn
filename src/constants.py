"""Constantes du vide et quadrature de Gauss--Legendre.

Toutes les unités sont celles du Système international : longueurs en mètres,
fréquences en hertz, champs en V/m ou A/m, admittances en siemens.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss

c = 299792458.0
mu0 = 4.0 * np.pi * 1e-7
eps0 = 1.0 / (c**2 * mu0)
eta0 = np.sqrt(mu0 / eps0)


@lru_cache(maxsize=None)
def _nodes_on_unit_interval(n: int):
    """Noeuds et poids de Gauss--Legendre sur [0, 1]."""
    x, w = leggauss(int(n))
    return 0.5 * (x + 1.0), 0.5 * w


def gauss_legendre(a: float, b: float, n: int):
    """Noeuds et poids de Gauss--Legendre sur l'intervalle [a, b].

    Returns
    -------
    nodes, weights : ndarray
        Tableaux de longueur ``n`` tels que
        ``sum(f(nodes) * weights)`` approche ``int_a^b f(x) dx``.
    """
    x, w = _nodes_on_unit_interval(int(n))
    return a + (b - a) * x, (b - a) * w
