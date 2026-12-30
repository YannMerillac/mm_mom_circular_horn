"""Admittance de rayonnement d'une ouverture circulaire bafflée (ch. 4).

Le module calcule la matrice ``Y_fs`` par la formule spectrale du rapport :

    Y_{pq} = 1 / (2 pi omega mu0)
             int_0^inf k_t dk_t / k_z * K_{pq}(k_t),

où le noyau azimutal moyen est

    K_{pq}(k_t) = 1/(2 pi) int_0^{2pi}
        [z x conj(Etilde_p(k_t))] . D_t(k_t) . [z x Etilde_q(k_t)] dpsi,

avec ``D_t = k0^2 I_t - k_t (x) k_t``.  Les modes sont ceux de
``modes.CircularMode`` : aucune classe de mode n'est redéfinie ici.

Les transformées de Fourier des modes sont évaluées exactement par des
transformées de Hankel d'ordres ``n ± 1``.  Pour traiter d'un seul coup les
polarisations et le cas ``n = 0``, on décompose les facteurs angulaires en
harmoniques ``e^{i s n theta}`` et l'on utilise les composantes complexes
``E_x ± i E_y`` : chaque harmonique décale alors l'ordre de Bessel de ±1.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv

from .constants import c, eta0, gauss_legendre, mu0
from .modes import CircularMode


def _pow_minus_i(m: int) -> complex:
    """Puissance entière ``(-i)^m``, y compris pour m négatif."""
    if m >= 0:
        return (1.0, -1j, -1.0, 1j)[m % 4]
    return (1.0, 1j, -1.0, -1j)[(-m) % 4]


class FreeSpaceAdmittance:
    """Matrice d'admittance de rayonnement d'un ensemble de modes d'ouverture.

    Parameters
    ----------
    modes : sequence of CircularMode
        Modes d'ouverture, tous de même rayon et de même fréquence.
    frequency : float
        Fréquence, en hertz.
    nr, npsi, nth, nu : int
        Nombres de points des quadratures radiale (Gauss--Legendre),
        azimutale (règle du trapèze), propagative (Gauss--Legendre en alpha)
        et évanescente (Gauss--Legendre en u).
    umax : float
        Borne supérieure de ``u = arcosh(k_t/k0)`` pour la partie évanescente.
    chunk_size : int
        Nombre maximal de valeurs de ``k_t`` traitées simultanément dans les
        intégrales spectrales.
    radial_chunk_size : int
        Nombre maximal de points radiaux par bloc de Bessel. La mémoire des
        matrices est ainsi bornée par ``chunk_size * radial_chunk_size``.
    """

    def __init__(
        self,
        modes: list[CircularMode],
        frequency: float,
        nr: int = 600,
        npsi: int = 128,
        nth: int = 240,
        nu: int = 400,
        umax: float = 4.0,
        chunk_size: int = 32,
        radial_chunk_size: int = 1024,
    ):
        self.modes = list(modes)
        if not self.modes:
            raise ValueError("la liste de modes est vide")
        for mode in self.modes:
            if not isinstance(mode, CircularMode):
                raise TypeError("les modes doivent être des CircularMode")

        b = self.modes[0].radius
        if any(abs(m.radius - b) > 1e-15 for m in self.modes):
            raise ValueError("tous les modes doivent avoir le même rayon")
        if any(abs(m.frequency - frequency) > 1e-9 * frequency for m in self.modes):
            raise ValueError("tous les modes doivent avoir la fréquence demandée")

        self.b = float(b)
        self.frequency = float(frequency)
        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / c

        self.nr = int(nr)
        self.npsi = int(npsi)
        self.nth = int(nth)
        self.nu = int(nu)
        self.umax = float(umax)
        self.chunk_size = int(chunk_size)
        self.radial_chunk_size = int(radial_chunk_size)
        if min(
            self.nr, self.npsi, self.nth, self.nu,
            self.chunk_size, self.radial_chunk_size,
        ) < 1:
            raise ValueError("les nombres de points et les tailles de blocs doivent être >= 1")
        if self.umax <= 0.0:
            raise ValueError("umax doit être strictement positif")

        # Grille radiale et grille azimutale (points milieux).
        self.r, self.wr = gauss_legendre(0.0, self.b, self.nr)
        self.psi = 2.0 * np.pi * (np.arange(self.npsi) + 0.5) / self.npsi

        # Profils normalisés sur la grille radiale.
        self.er = [m.e_r(self.r) for m in self.modes]
        self.ep = [m.e_phi(self.r) for m in self.modes]
        self._terms = [m.harmonic_terms() for m in self.modes]
        self._orders = [
            sorted({abs(s * m.n + 1) for s, _, _ in terms}
                   | {abs(s * m.n - 1) for s, _, _ in terms})
            for m, terms in zip(self.modes, self._terms)
        ]

    # ------------------------------------------------------------------
    # Transformées de Hankel et transformée transverse
    # ------------------------------------------------------------------
    def hankel_transforms(self, kt):
        """Transformées de Hankel des profils radiaux aux valeurs ``kt``.

        Returns
        -------
        list of dict
            Pour chaque mode, un dictionnaire ``{ordre: (H_r, H_phi)}`` où
            ``H_r = int_0^b e_r(r) J_ordre(k_t r) r dr`` et de même pour phi.
            Les ordres stockés sont les ordres absolus requis par le mode.
        """
        kt = np.atleast_1d(np.asarray(kt, dtype=float))
        weight = self.r * self.wr
        out = [{} for _ in self.modes]
        orders = sorted({order for mode_orders in self._orders for order in mode_orders})
        n_kt = len(kt)

        # Un même bloc de Bessel est partagé par tous les modes qui en ont
        # besoin. Les sommes radiales sont accumulées bloc par bloc.
        for order in orders:
            active = [i for i in range(len(self.modes)) if order in self._orders[i]]
            hr = {i: np.zeros(n_kt, dtype=float) for i in active}
            ht = {i: np.zeros(n_kt, dtype=float) for i in active}
            for start in range(0, self.nr, self.radial_chunk_size):
                sl = slice(start, min(start + self.radial_chunk_size, self.nr))
                J = jv(order, np.outer(kt, self.r[sl]))
                for i in active:
                    hr[i] += J @ (self.er[i][sl] * weight[sl])
                    ht[i] += J @ (self.ep[i][sl] * weight[sl])
            for i in active:
                out[i][order] = (hr[i], ht[i])
        return out

    @staticmethod
    def _signed_hankel(H: dict, order: int):
        """Hankel d'ordre éventuellement négatif via J_{-k} = (-1)^k J_k."""
        k = abs(int(order))
        hr, ht = H[k]
        if order < 0 and (k % 2):
            return -hr, -ht
        return hr, ht

    def transforms(self, kt, hankels, psi):
        """Transformées transverses ``Etilde_q(k_t, psi)`` de tous les modes.

        Parameters
        ----------
        kt : array_like, shape (K,)
        hankels : list of dict
            Sortie de ``hankel_transforms(kt)``.
        psi : array_like, shape (P,)

        Returns
        -------
        ndarray of shape (Nmodes, K, P, 2)
            Composantes cartésiennes ``(Etilde_x, Etilde_y)``.
        """
        kt = np.atleast_1d(np.asarray(kt, dtype=float))
        psi = np.atleast_1d(np.asarray(psi, dtype=float))
        K, P = len(kt), len(psi)
        out = np.empty((len(self.modes), K, P, 2), dtype=complex)

        for i, (mode, H) in enumerate(zip(self.modes, hankels)):
            # F_+ = E_x + i E_y et F_- = E_x - i E_y
            Fp = np.zeros((K, P), dtype=complex)
            Fm = np.zeros((K, P), dtype=complex)

            for s, cr, cp in self._terms[i]:
                # E_x + i E_y associe l'ordre M = s n + 1
                Mp = s * mode.n + 1
                Hpr, Hpt = self._signed_hankel(H, Mp)
                phase_p = 2.0 * np.pi * _pow_minus_i(Mp) * np.exp(1j * Mp * psi)
                Fp += phase_p[None, :] * (
                    cr * Hpr[:, None] + 1j * cp * Hpt[:, None]
                )

                # E_x - i E_y associe l'ordre M = s n - 1
                Mm = s * mode.n - 1
                Hmr, Hmt = self._signed_hankel(H, Mm)
                phase_m = 2.0 * np.pi * _pow_minus_i(Mm) * np.exp(1j * Mm * psi)
                Fm += phase_m[None, :] * (
                    cr * Hmr[:, None] - 1j * cp * Hmt[:, None]
                )

            ex = 0.5 * (Fp + Fm)
            ey = (Fp - Fm) / (2.0j)
            out[i, :, :, 0] = ex
            out[i, :, :, 1] = ey

        return out

    # ------------------------------------------------------------------
    # Noyau spectral
    # ------------------------------------------------------------------
    def kernel_average(self, kt):
        """Noyau ``K_{pq}`` (équation du rapport), moyenné sur psi.

        Returns
        -------
        ndarray of shape (K, Nmodes, Nmodes)
        """
        kt = np.atleast_1d(np.asarray(kt, dtype=float))
        hankels = self.hankel_transforms(kt)
        E = self.transforms(kt, hankels, self.psi)  # (M, K, P, 2)

        # Etilde(-k_t) = conj(Etilde(k_t)) pour des modes réels.
        A = np.stack([-np.conj(E[..., 1]), np.conj(E[..., 0])], axis=-1)
        B = np.stack([-E[..., 1], E[..., 0]], axis=-1)  # z x Etilde

        # k_t = k_t (cos psi, sin psi)
        khat = np.stack([np.cos(self.psi), np.sin(self.psi)], axis=-1)
        kv = kt[:, None, None] * khat[None, :, :]

        dot = np.einsum("mkpi,nkpi->kmn", A, B, optimize=True)
        k_dot_A = np.einsum("kpi,mkpi->kmp", kv, A, optimize=True)
        k_dot_B = np.einsum("kpi,nkpi->knp", kv, B, optimize=True)
        cross = np.einsum("kmp,knp->kmn", k_dot_A, k_dot_B, optimize=True)

        return (self.k0**2 * dot - cross) / self.npsi

    def _batches(self, size: int, chunk_size: int | None = None):
        """Slices de taille bornée pour les intégrales spectrales."""
        batch = self.chunk_size if chunk_size is None else int(chunk_size)
        if batch < 1:
            raise ValueError("chunk_size doit être >= 1")
        for start in range(0, size, batch):
            yield slice(start, min(start + batch, size))

    # ------------------------------------------------------------------
    # Intégrales spectrale
    # ------------------------------------------------------------------
    def propagative(self, chunk_size: int | None = None):
        """Partie propagative ``0 <= k_t <= k0`` (partie réelle de Y_fs)."""
        alpha, w_alpha = gauss_legendre(0.0, 0.5 * np.pi, self.nth)
        integral = np.zeros((len(self.modes), len(self.modes)), dtype=complex)
        for sl in self._batches(len(alpha), chunk_size):
            kt = self.k0 * np.sin(alpha[sl])
            K = self.kernel_average(kt)
            weights = self.k0 * np.sin(alpha[sl]) * w_alpha[sl]
            integral += np.einsum("k,kij->ij", weights, K, optimize=True)
        return integral / (2.0 * np.pi * self.omega * mu0)

    def evanescent(self, umax: float | None = None, chunk_size: int | None = None):
        """Partie évanescente ``k_t > k0`` (partie imaginaire de Y_fs)."""
        if umax is None:
            umax = self.umax
        u, w_u = gauss_legendre(0.0, float(umax), self.nu)
        integral = np.zeros((len(self.modes), len(self.modes)), dtype=complex)
        for sl in self._batches(len(u), chunk_size):
            kt = self.k0 * np.cosh(u[sl])
            K = self.kernel_average(kt)
            # k_t dk_t / k_z = i k0 cosh(u) du
            weights = 1j * self.k0 * np.cosh(u[sl]) * w_u[sl]
            integral += np.einsum("k,kij->ij", weights, K, optimize=True)
        return integral / (2.0 * np.pi * self.omega * mu0)

    def matrix(self, umax: float | None = None, chunk_size: int | None = None):
        """Matrice complète ``Y_fs = Y_prop + Y_evan``."""
        return self.propagative(chunk_size=chunk_size) + self.evanescent(
            umax=umax, chunk_size=chunk_size
        )

    # ------------------------------------------------------------------
    # Contrôle par le champ lointain et contrôles algébriques
    # ------------------------------------------------------------------
    def far_field_conductance(self, nth: int = 120, nphi: int = 256):
        """Conductance ``G_far`` obtenue par intégration du champ lointain.

        Cette matrice doit coïncider avec ``Re(Y_fs)`` : elle contrôle la
        quadrature propagative (équation ``Gff`` du rapport), tout en partageant
        les transformées de Hankel avec ``kernel_average()``.
        """
        theta, w_theta = gauss_legendre(0.0, 0.5 * np.pi, nth)
        phi = 2.0 * np.pi * (np.arange(nphi) + 0.5) / nphi
        dphi = 2.0 * np.pi / nphi
        khat = np.stack([np.cos(phi), np.sin(phi)], axis=-1)

        M = len(self.modes)
        total = np.zeros((M, M), dtype=complex)
        for th, wth in zip(theta, w_theta):
            kt = np.array([self.k0 * np.sin(th)])
            hankels = self.hankel_transforms(kt)
            E = self.transforms(kt, hankels, phi)[:, 0, :, :]  # (M, P, 2)

            term_e = np.einsum("mpi,npi->pmn", np.conj(E), E, optimize=True)
            E_k = np.einsum("mpi,pi->pm", E, khat, optimize=True)
            term_ek = np.einsum("pm,pn->pmn", np.conj(E_k), E_k, optimize=True)

            integrand = np.cos(th) ** 2 * term_e + np.sin(th) ** 2 * term_ek
            total += (
                np.sum(integrand, axis=0)
                * dphi
                * (np.sin(th) * wth)
            )

        return self.k0**2 / (4.0 * np.pi**2 * eta0) * total

    def checks(self, y=None, umax: float | None = None, chunk_size: int | None = None):
        """Indicateurs de validation de ``Y_fs``."""
        if y is None:
            y = self.matrix(umax=umax, chunk_size=chunk_size)
        re_y = np.real(y)
        eig = np.linalg.eigvalsh(0.5 * (re_y + re_y.T))
        return {
            "symmetry_error": float(np.max(np.abs(y - y.T))),
            "min_eigenvalue_ReY": float(np.min(eig)),
            "max_abs_imag": float(np.max(np.abs(np.imag(y)))),
        }
