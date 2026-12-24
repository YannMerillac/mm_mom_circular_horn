"""Modes TE et TM d'un guide d'onde circulaire (chapitre 1 du rapport).

Cette classe est la *source unique* pour les modes de rayon ``R`` : elle sert
aussi bien aux jonctions du guide intérieur (chapitres 2 et 3) qu'à
l'ouverture rayonnante du chapitre 4.  Il n'y a donc pas de classe de mode
dupliquée dans le module de rayonnement.

Conventions
-----------
* temps en ``exp(i omega t)``, propagation vers +z en ``exp(-i beta z)`` ;
* mode repéré par ``kind`` ('TE' ou 'TM'), ``n`` (ordre azimutal) et ``p``
  (ordre radial >= 1) ;
* champ transverse normalisé :
      eps_n * pi * int_0^R (e_r^2 + e_phi^2) r dr = 1,
  avec le facteur de Neumann eps_0 = 2 et eps_n = 1 pour n > 0 ;
* polarisation co-polarisée retenue dans le rapport (excitation selon y) :
      TE : (sin n theta,  cos n theta),
      TM : (sin n theta, -cos n theta).
  La polarisation orthogonale, décalée de pi/(2n), est obtenue avec
  ``parity='cos'``.

Les méthodes ``e_r``, ``e_phi`` et ``angular`` donnent le champ transverse
sous la forme

    e(r, theta) = e_r(r) Theta_r(theta) r_hat + e_phi(r) Theta_phi(theta) phi_hat.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

from .constants import c, eps0, gauss_legendre, mu0


@lru_cache(maxsize=None)
def cutoff_root(kind: str, n: int, p: int) -> float:
    """p-ième zéro de J_n (TM) ou de J'_n (TE)."""
    if kind == "TE":
        return float(jnp_zeros(n, p)[p - 1])
    if kind == "TM":
        return float(jn_zeros(n, p)[p - 1])
    raise ValueError("kind doit valoir 'TE' ou 'TM'")


class CircularMode:
    """Mode TE_{np} ou TM_{np} dans un guide circulaire de rayon ``radius``.

    Parameters
    ----------
    kind : {'TE', 'TM'}
        Famille du mode.
    n : int
        Ordre azimutal (n >= 0).
    p : int
        Ordre radial (p >= 1).
    radius : float
        Rayon du guide ou de l'ouverture, en mètres.
    frequency : float
        Fréquence, en hertz.
    parity : {'sin', 'cos'}, optional
        Parité azimutale.  Pour n > 0, ``'sin'`` correspond au couple
        co-polarisé TE(sin, cos) / TM(sin, -cos) et ``'cos'`` à la
        polarisation orthogonale.  Pour n = 0 il n'existe qu'une polarisation
        par famille : TE_{0p} est porté par phi_hat et TM_{0p} par r_hat.
    """

    _NORM_POINTS = 128

    def __init__(
        self,
        kind: str,
        n: int,
        p: int,
        radius: float,
        frequency: float,
        parity: str | None = "sin",
    ):
        if kind not in ("TE", "TM"):
            raise ValueError("kind doit valoir 'TE' ou 'TM'")
        if n < 0 or p < 1:
            raise ValueError("il faut n >= 0 et p >= 1")
        if radius <= 0.0 or frequency <= 0.0:
            raise ValueError("radius et frequency doivent être positifs")
        if parity is None:
            parity = "sin"
        if parity not in ("sin", "cos"):
            raise ValueError("parity doit valoir 'sin' ou 'cos'")

        self.kind = kind
        self.n = int(n)
        self.p = int(p)
        self.radius = float(radius)
        self.frequency = float(frequency)
        self.parity = parity
        if self.n == 0:
            # Une seule polarisation physique pour n = 0.
            self.parity = "sin" if kind == "TE" else "cos"

        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / c

        self.chi = cutoff_root(kind, self.n, self.p)
        self.kc = self.chi / self.radius

        # Branche sortante : Im(beta) <= 0 pour un mode évanescent.
        if self.k0 >= self.kc:
            self.beta = np.sqrt(self.k0**2 - self.kc**2)
        else:
            self.beta = -1j * np.sqrt(self.kc**2 - self.k0**2)

        if kind == "TE":
            self.Y = self.beta / (self.omega * mu0)
        else:
            self.Y = self.omega * eps0 / self.beta
        self.Y = complex(self.Y) if np.iscomplexobj(self.beta) else float(self.Y)

        # Facteur de Neumann et normalisation numérique.
        self.eps = 2.0 if self.n == 0 else 1.0
        r, w = gauss_legendre(0.0, self.radius, self._NORM_POINTS)
        fr = self._raw_fr(r)
        fphi = self._raw_fphi(r)
        integral = np.sum((fr**2 + fphi**2) * r * w)
        self.N = 1.0 / np.sqrt(self.eps * np.pi * integral)

    # ------------------------------------------------------------------
    # Profils radiaux non normalisés
    # ------------------------------------------------------------------
    def _div_jn(self, r):
        """(n/r) J_n(k_c r), prolongé par continuité en r = 0."""
        r = np.asarray(r, dtype=float)
        out = np.zeros_like(r)
        mask = r > 1e-14
        out[mask] = (self.n / r[mask]) * jv(self.n, self.kc * r[mask])
        if self.n == 1:
            out = np.where(mask, out, 0.5 * self.kc)
        return out

    def _raw_fr(self, r):
        if self.kind == "TE":
            return self._div_jn(r)
        return -self.kc * jvp(self.n, self.kc * np.asarray(r, dtype=float))

    def _raw_fphi(self, r):
        if self.kind == "TE":
            return self.kc * jvp(self.n, self.kc * np.asarray(r, dtype=float))
        return self._div_jn(r)

    # ------------------------------------------------------------------
    # Profils normalisés et facteurs angulaires
    # ------------------------------------------------------------------
    def e_r(self, r):
        """Profil radial normalisé du champ électrique."""
        return self.N * self._raw_fr(r)

    def e_phi(self, r):
        """Profil azimutal normalisé du champ électrique."""
        return self.N * self._raw_fphi(r)

    def angular(self, theta):
        """Facteurs angulaires ``(Theta_r, Theta_phi)``.

        Tels que ``e = e_r(r) Theta_r(theta) r_hat
        + e_phi(r) Theta_phi(theta) phi_hat``.
        """
        th = np.asarray(theta, dtype=float)
        if self.n == 0:
            zeros = np.zeros_like(th)
            ones = np.ones_like(th)
            if self.kind == "TE":
                return zeros, ones
            return ones, zeros

        sign = 1.0 if self.kind == "TE" else -1.0
        sn = np.sin(self.n * th)
        cn = np.cos(self.n * th)
        if self.parity == "sin":
            return sn, sign * cn
        return cn, -sign * sn

    def harmonic_terms(self):
        """Décomposition de ``Theta_r`` et ``Theta_phi`` en e^{i s n theta}.

        Returns
        -------
        list of (s, c_r, c_phi)
            Termes tels que Theta_r = sum_s c_r e^{i s n theta} et
            Theta_phi = sum_s c_phi e^{i s n theta}, avec s = ±1.
            Cette forme est utilisée par la transformée de Fourier du
            chapitre 4 pour ne comporter aucun cas particulier.
        """
        if self.n == 0:
            if self.kind == "TE":
                return [(1, 0.0, 1.0)]
            return [(1, 1.0, 0.0)]

        sign = 1.0 if self.kind == "TE" else -1.0
        if self.parity == "sin":
            return [
                (1, -0.5j, 0.5 * sign),
                (-1, 0.5j, 0.5 * sign),
            ]
        return [
            (1, 0.5, 0.5j * sign),
            (-1, 0.5, -0.5j * sign),
        ]

    def __repr__(self) -> str:
        return (
            f"CircularMode({self.kind}{self.n}{self.p}, "
            f"R={self.radius * 1e3:.4g} mm, "
            f"f={self.frequency / 1e9:.4g} GHz, parity={self.parity})"
        )
