"""Cornet circulaire : cascade intérieure et raccordement à l'ouverture.

Ce module implémente les chapitres 3 et 4 :

* discrétisation du profil du cornet en tronçons cylindriques ;
* chaînage des jonctions par le produit de Redheffer ;
* admittance d'entrée ``Y_in`` et champ incident équivalent ``H_inc`` ;
* résolution du système de Galerkin ``(Y_in + Y_fs) V = 2 H_inc`` ;
* réflexion au col et bilan de puissance.
"""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from .free_space import FreeSpaceAdmittance
from .junction import (
    coupling_matrix,
    junction_s_matrix,
    propagate_right,
    redheffer_star,
)
from .modes import CircularMode


def mode_names(nte: int, ntm: int):
    """Ordre des modes : TE_{11}..TE_{1,nte}, puis TM_{11}..TM_{1,ntm}."""
    return [("TE", p) for p in range(1, nte + 1)] + [
        ("TM", p) for p in range(1, ntm + 1)
    ]


def build_modes(
    radius: float,
    frequency: float,
    nte: int,
    ntm: int,
) -> list[CircularMode]:
    """Modes de l'ordre azimutal n = 1, dans la polarisation co-polarisée.

    La parité par défaut ``'sin'`` donne TE(sin, cos) et TM(sin, -cos),
    c'est-à-dire le couple excité par une polarisation linéaire selon y.
    """
    return [
        CircularMode(kind, 1, p, radius, frequency)
        for kind, p in mode_names(nte, ntm)
    ]


def horn_radius(z, a: float, b: float, length: float):
    """Profil dans la coordonnée locale ``z`` : col en 0, ouverture en ``L``.

    La coordonnée physique du rapport est obtenue par ``z_phys = z - L``.
    """
    return a + (b - a) * (np.asarray(z, dtype=float) / length) ** 1.5


def _station_radii(z, a, b, length, profile):
    """Rayons aux stations, avec profil personnalisé optionnel."""
    if profile is None:
        return horn_radius(z, a, b, length)
    radii = np.asarray(profile(z), dtype=float)
    if radii.ndim == 0:
        radii = np.full_like(z, float(radii), dtype=float)
    if radii.shape != z.shape:
        raise ValueError("le profil doit retourner un rayon par station")
    if not np.all(np.isfinite(radii)) or np.any(radii <= 0.0):
        raise ValueError("les rayons du profil doivent être finis et strictement positifs")
    if not np.isclose(radii[0], a, rtol=1e-9, atol=1e-15) or not np.isclose(
        radii[-1], b, rtol=1e-9, atol=1e-15
    ):
        raise ValueError("les extrémités du profil doivent correspondre à a et b")
    return radii


def interior_s_matrix(
    frequency: float,
    a: float,
    b: float,
    length: float,
    nsec: int,
    nte: int,
    ntm: int,
    verbose: bool = False,
    profile=None,
):
    """Matrice S du cornet entre le col (port 1) et l'ouverture (port 2).

    Dans la coordonnée locale ``z`` du code, les jonctions sont placées en
    ``z_j = j * dz`` pour ``j = 0, ..., nsec - 1``. Le tronçon entre
    ``z_{j-1}`` et ``z_j`` a le rayon ``r_j`` et la longueur ``dz``. Une
    dernière propagation dans le tronçon de rayon ``b`` amène le port 2 de la
    dernière jonction au plan d'ouverture ``z = length``. La cascade contient
    donc ``nsec`` jonctions et ``nsec`` propagations, pour une longueur totale
    ``length``.

    ``profile`` est un callable optionnel ``profile(z)`` renvoyant les rayons
    aux stations. Par défaut, le profil historique en puissance 1,5 est utilisé.
    Les extrémités du profil personnalisé doivent valoir ``a`` et ``b``.

    Returns
    -------
    S_in, modes_in, modes_out
    """
    z = np.linspace(0.0, length, nsec + 1)
    radii = _station_radii(z, a, b, length, profile)
    dz = length / nsec
    stations = [build_modes(r, frequency, nte, ntm) for r in radii]

    S_total = None
    for i in range(1, nsec + 1):
        modes_left = stations[i - 1]
        modes_right = stations[i]
        M = coupling_matrix(modes_left, modes_right)
        S_step = junction_s_matrix(modes_left, modes_right, M)

        if S_total is None:
            S_total = S_step
        else:
            # Section droite de rayon r_{i-1} entre les jonctions i-1 et i.
            beta = np.array([m.beta for m in stations[i - 1]])
            W = np.diag(np.exp(-1j * beta * dz))
            S_total = redheffer_star(propagate_right(S_total, W), S_step)

        if verbose:
            print(
                f"  jonction {i:2d}/{nsec} : "
                f"r = {radii[i - 1] * 1e3:5.2f} -> {radii[i] * 1e3:5.2f} mm"
            )

    # Dernière section droite : de la dernière jonction au plan d'ouverture.
    # Sans elle, la cascade ne propage que sur (nsec - 1) * dz.
    beta = np.array([m.beta for m in stations[-1]])
    W = np.diag(np.exp(-1j * beta * dz))
    S_total = propagate_right(S_total, W)

    return S_total, stations[0], stations[-1]


def power_efficiencies(P_inc: float, P_ref: float, P_rad: float) -> dict[str, float]:
    """Puissance acceptée et rendements associés.

    ``eta_radiation`` vaut ``P_rad / P_acc`` et mesure les pertes internes,
    ``eta_mismatch`` vaut ``P_acc / P_inc`` et mesure la désadaptation, et
    ``eta_total`` vaut ``P_rad / P_inc``. Leur produit vérifie
    ``eta_radiation * eta_mismatch == eta_total``.
    """
    values = np.array([P_inc, P_ref, P_rad], dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("les puissances doivent être finies")
    if P_inc <= 0.0:
        raise ValueError("P_inc doit être strictement positif")
    if P_ref < 0.0 or P_rad < 0.0:
        raise ValueError("P_ref et P_rad doivent être positifs ou nuls")
    P_acc = P_inc - P_ref
    if P_acc <= 0.0:
        raise ValueError("P_acc = P_inc - P_ref doit être strictement positif")
    return {
        "P_acc": float(P_acc),
        "eta_radiation": float(P_rad / P_acc),
        "eta_mismatch": float(P_acc / P_inc),
        "eta_total": float(P_rad / P_inc),
    }


@dataclass
class HornSolution:
    """Résultat complet d'une résolution du cornet à une fréquence."""

    frequency: float
    a: float
    b: float
    length: float
    nsec: int
    nte: int
    ntm: int
    modes_in: list
    modes_out: list
    S_in: np.ndarray
    Y_a: np.ndarray
    Y_in: np.ndarray
    Y_fs: np.ndarray
    V: np.ndarray
    c_minus: np.ndarray
    a_plus: np.ndarray
    a_minus: np.ndarray
    P_inc: float
    P_ref: float
    P_rad: float
    fs: FreeSpaceAdmittance
    elapsed: float

    @property
    def Gamma(self) -> complex:
        """Coefficient de réflexion TE11 au col."""
        return complex(self.a_minus[0] / self.a_plus[0])

    @property
    def P_acc(self) -> float:
        """Puissance acceptée ``P_inc - P_ref``."""
        return self.P_inc - self.P_ref

    @property
    def eta_radiation(self) -> float:
        """Rendement de rayonnement ``P_rad / P_acc``."""
        return power_efficiencies(self.P_inc, self.P_ref, self.P_rad)["eta_radiation"]

    @property
    def eta_mismatch(self) -> float:
        """Efficacité de désadaptation ``P_acc / P_inc``."""
        return power_efficiencies(self.P_inc, self.P_ref, self.P_rad)["eta_mismatch"]

    @property
    def eta_total(self) -> float:
        """Rendement total ``P_rad / P_inc``."""
        return power_efficiencies(self.P_inc, self.P_ref, self.P_rad)["eta_total"]

    @property
    def eta_rad(self) -> float:
        """Alias historique de :attr:`eta_total`."""
        return self.eta_total

    @property
    def power_error(self) -> float:
        """Défaut relatif du bilan ``|P_inc - P_ref - P_rad| / P_inc``."""
        return abs(self.P_inc - self.P_ref - self.P_rad) / self.P_inc


def solve_horn(
    frequency: float,
    a: float,
    b: float,
    length: float,
    nsec: int,
    nte: int,
    ntm: int,
    fs_kwargs: dict | None = None,
    verbose: bool = False,
    profile=None,
) -> HornSolution:
    """Résout le cornet complet à la fréquence ``frequency``.

    Le col est excité par le mode TE11 d'amplitude 1.  L'ouverture est
    décrite par les modes de rayon ``b`` déjà construits pour le port 2 de
    la cascade : ce sont les mêmes objets ``CircularMode`` qui servent au
    calcul de ``Y_fs``. Le paramètre optionnel ``profile`` accepte un callable
    ``profile(z)`` pour imposer un autre profil radial.
    """
    t0 = time.perf_counter()
    S_in, modes_in, modes_out = interior_s_matrix(
        frequency, a, b, length, nsec, nte, ntm, verbose=verbose, profile=profile
    )

    n = len(modes_out)
    S11 = S_in[:n, :n]
    S12 = S_in[:n, n:]
    S21 = S_in[n:, :n]
    S22 = S_in[n:, n:]
    I = np.eye(n)

    Y_a = np.diag([m.Y for m in modes_out])

    # Admittance d'entrée du cornet vu de l'ouverture (col adapté).
    Y_in = Y_a @ np.linalg.solve(I + S22, I - S22)

    # Admittance de rayonnement dans la même base modale.
    kw = dict(nr=600, npsi=128, nth=240, nu=400, umax=4.0)
    if fs_kwargs:
        kw.update(fs_kwargs)
    fs = FreeSpaceAdmittance(modes_out, frequency, **kw)
    Y_fs = fs.matrix()

    # Excitation TE11 au col, amplitude 1.
    a_plus = np.zeros(n, dtype=complex)
    a_plus[0] = 1.0

    # Champ magnétique incident équivalent, puis champ d'ouverture.
    H_inc = Y_a @ np.linalg.solve(I + S22, S21 @ a_plus)
    V = 2.0 * np.linalg.solve(Y_in + Y_fs, H_inc)

    # Ondes d'ouverture et onde réfléchie au col.
    c_minus = np.linalg.solve(I + S22, V - S21 @ a_plus)
    a_minus = S11 @ a_plus + S12 @ c_minus

    # Bilan de puissance.
    Y1 = np.diag([m.Y for m in modes_in])
    P_inc = 0.5 * np.real(np.vdot(a_plus, Y1 @ a_plus))
    P_ref = 0.5 * np.real(np.vdot(a_minus, Y1 @ a_minus))
    P_rad = 0.5 * np.real(np.vdot(V, Y_fs @ V))

    return HornSolution(
        frequency=float(frequency),
        a=float(a),
        b=float(b),
        length=float(length),
        nsec=int(nsec),
        nte=int(nte),
        ntm=int(ntm),
        modes_in=modes_in,
        modes_out=modes_out,
        S_in=S_in,
        Y_a=Y_a,
        Y_in=Y_in,
        Y_fs=Y_fs,
        V=V,
        c_minus=c_minus,
        a_plus=a_plus,
        a_minus=a_minus,
        P_inc=float(P_inc),
        P_ref=float(P_ref),
        P_rad=float(P_rad),
        fs=fs,
        elapsed=time.perf_counter() - t0,
    )


def reflection_matrices(sol: HornSolution):
    """Réflexion au col par la formule directe et par la charge d'ouverture.

    Returns
    -------
    gamma_direct, gamma_charge : ndarray
        Matrices ``Gamma_in`` des équations ``Gamma_in`` et
        ``Gamma_in_charge`` du rapport.  Leur
        égalité est un contrôle de cohérence entre la résolution globale et
        l'interprétation en termes de charge.
    """
    n = len(sol.modes_out)
    S11 = sol.S_in[:n, :n]
    S12 = sol.S_in[:n, n:]
    S21 = sol.S_in[n:, :n]
    S22 = sol.S_in[n:, n:]
    I = np.eye(n)

    inv_IpS22 = np.linalg.solve(I + S22, I)
    G = 2.0 * np.linalg.solve(
        sol.Y_in + sol.Y_fs, sol.Y_a @ inv_IpS22 @ S21
    )
    gamma_direct = S11 + S12 @ np.linalg.solve(I + S22, G - S21)

    Gamma_a = np.linalg.solve(sol.Y_a + sol.Y_fs, sol.Y_a - sol.Y_fs)
    charge_term = Gamma_a @ np.linalg.solve(I - S22 @ Gamma_a, S21)
    gamma_charge = S11 + S12 @ charge_term
    return gamma_direct, gamma_charge
