r"""Calcul de l'admittance de rayonnement d'une ouverture circulaire bafflee.

Le module implemente la formule spectrale de la matrice d'admittance de
rayonnement $\mathbf Y^{fs}$ du chapitre 4 du rapport.  Il est autonome : il ne
depend que de numpy et scipy, et ne charge pas VTK.

Conventions
-----------
* temps en $e^{i\\omega t}$, propagation en $e^{-i\\beta z}$ ;
* modes transverses normalises selon
      eps_n * pi * int_0^b (f_r^2 + f_phi^2) r dr = 1,
  avec le facteur de Neumann eps_0 = 2 et eps_n = 1 pour n > 0 ;
* les profils radiaux sont ceux de ``circular_mode_v2.CircularMode`` :
      TE : f_r = (n/r) J_n(k_c r),   f_phi = k_c J'_n(k_c r)
      TM : f_r = -k_c J'_n(k_c r),   f_phi = (n/r) J_n(k_c r)
* la polarisation angulaire est (sin n theta, cos n theta) pour TE et
  (sin n theta, -cos n theta) pour TM co-polarise.  C'est le couple retenu
  dans l'exemple du rapport, qui decrit une polarisation lineaire selon y.
  La polarisation orthogonale, obtenue en echangeant sin et cos (rotation de
  pi/(2n)), est decouplee ; elle est selectionnee par ``parity='cos'`` pour
  les modes TM et donne la meme matrice Y^{fs} a rotation pres.

La formule implementee est

  Y_{pq} = 1/(4 pi^2 omega mu_0) int d^2k_t / k_z
           [ z x E_p(-k_t) ] . D_t(k_t) . [ z x E_q(k_t) ],

avec D_t = k_0^2 I_t - k_t (x) k_t.  L'integrale azimutale est evaluee par
quadrature, l'integrale radiale par Gauss-Legendre, et l'integrale sur k_t est
decoupee en partie propagative (k_t < k_0) et partie evanescente (k_t > k_0).
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

c = 299792458.0
mu0 = 4.0 * np.pi * 1e-7
eps0 = 1.0 / (c**2 * mu0)
eta0 = np.sqrt(mu0 / eps0)


class ApertureMode:
    """Mode TE ou TM d'une ouverture circulaire de rayon ``b``.

    Parameters
    ----------
    kind : {"TE", "TM"}
        Famille du mode.
    n : int
        Ordre azimutal (n >= 0).
    p : int
        Ordre radial (p >= 1).
    b : float
        Rayon de l'ouverture, en metres.
    frequency : float
        Frequence, en hertz.
    parity : {"sin", "cos"}, optional
        Parite azimutale.  Par defaut ``"sin"`` pour TE et ``"cos"`` pour
        TM (polarisations orthogonales).  Pour une excitation lineaire,
        retenir ``"sin"`` pour les deux familles.
    """

    def __init__(self, kind: str, n: int, p: int, b: float, frequency: float,
                 parity: str | None = None):
        if kind not in ("TE", "TM"):
            raise ValueError("kind doit valoir 'TE' ou 'TM'")
        if n < 0 or p < 1:
            raise ValueError("il faut n >= 0 et p >= 1")

        self.kind = kind
        self.n = int(n)
        self.p = int(p)
        self.b = float(b)
        self.frequency = float(frequency)
        self.parity = parity if parity is not None else (
            "sin" if kind == "TE" else "cos")
        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / c

        if kind == "TE":
            self.chi = float(jnp_zeros(self.n, self.p)[self.p - 1])
        else:
            self.chi = float(jn_zeros(self.n, self.p)[self.p - 1])
        self.kc = self.chi / self.b

        # Convention e^{-i beta z} : Im(beta) <= 0 pour un mode evanescent.
        self.beta = np.sqrt(self.k0**2 - self.kc**2 + 0j)
        if self.beta.imag > 0.0:
            self.beta = -self.beta

        if kind == "TE":
            self.Y = self.beta / (self.omega * mu0)
        else:
            self.Y = self.omega * eps0 / self.beta

        # Facteur de Neumann : 2 pour n = 0, 1 sinon.
        self.eps = 2.0 if self.n == 0 else 1.0

        # Normalisation numerique : eps_n * pi * int (f_r^2 + f_phi^2) r dr = 1.
        val = quad(
            lambda r: (self._fr(r) ** 2 + self._ft(r) ** 2) * r,
            0.0,
            self.b,
            limit=400,
        )[0]
        self.N = 1.0 / np.sqrt(self.eps * np.pi * val)

    # ------------------------------------------------------------------
    # Profils radiaux non normalises
    # ------------------------------------------------------------------
    def _div_jn(self, r):
        """(n/r) J_n(k_c r), prolonge par continute en r = 0."""
        r = np.asarray(r, dtype=float)
        out = np.empty_like(r)
        mask = r > 1e-14
        out[mask] = (self.n / r[mask]) * jv(self.n, self.kc * r[mask])
        if self.n == 1:
            out[~mask] = 0.5 * self.kc
        else:
            out[~mask] = 0.0
        return out

    def _fr(self, r):
        if self.kind == "TE":
            return self._div_jn(r)
        return -self.kc * jvp(self.n, self.kc * np.asarray(r, dtype=float))

    def _ft(self, r):
        if self.kind == "TE":
            return self.kc * jvp(self.n, self.kc * np.asarray(r, dtype=float))
        return self._div_jn(r)

    # Profils normalises.
    def fr(self, r):
        return self.N * self._fr(r)

    def ft(self, r):
        return self.N * self._ft(r)

    def __repr__(self):
        return (
            f"ApertureMode({self.kind}{self.n}{self.p}, b={self.b:.4g} m, "
            f"f={self.frequency / 1e9:.3g} GHz)"
        )


def _gauss_nodes(b: float, n: int):
    """Noeuds et poids de Gauss-Legendre sur [0, b]."""
    x, w = leggauss(n)
    return 0.5 * b * (x + 1.0), 0.5 * b * w


class FreeSpaceAdmittance:
    """Matrice d'admittance de rayonnement d'un ensemble de modes d'ouverture.

    Parameters
    ----------
    modes : sequence of ApertureMode
        Modes d'ouverture, tous de meme rayon ``b``.
    radius : float
        Rayon de l'ouverture.
    frequency : float
        Frequence.
    nr, npsi, nth, nu : int
        Nombres de points pour les quadratures radiale, azimutale,
        propagative et evanescente.
    umax : float
        Borne superieure de la variable u = arcosh(k_t/k_0) pour la partie
        evanescente.
    """

    def __init__(
        self,
        modes,
        radius: float,
        frequency: float,
        nr: int = 600,
        npsi: int = 128,
        nth: int = 240,
        nu: int = 400,
        umax: float = 4.0,
    ):
        self.modes = list(modes)
        if not self.modes:
            raise ValueError("la liste de modes est vide")
        if any(abs(m.b - radius) > 1e-15 for m in self.modes):
            raise ValueError("tous les modes doivent avoir le meme rayon d'ouverture")

        self.b = float(radius)
        self.frequency = float(frequency)
        self.omega = 2.0 * np.pi * self.frequency
        self.k0 = self.omega / c

        self.nr = int(nr)
        self.npsi = int(npsi)
        self.nth = int(nth)
        self.nu = int(nu)
        self.umax = float(umax)

        self.r, self.wr = _gauss_nodes(self.b, self.nr)
        self.psi = 2.0 * np.pi * (np.arange(self.npsi) + 0.5) / self.npsi

        # Profils radiaux aux noeuds de Gauss.
        self.fr = [m.fr(self.r) for m in self.modes]
        self.ft = [m.ft(self.r) for m in self.modes]

    # ------------------------------------------------------------------
    # Transformees de Hankel
    # ------------------------------------------------------------------
    def hankel_transforms(self, kt):
        """Transformees de Hankel des profils radiaux.

        Returns
        -------
        list of tuples
            Pour chaque mode, ``(H_{n+1}[f_r], H_{n+1}[f_phi],
            H_{n-1}[f_r], H_{n-1}[f_phi])``, chaque tableau ayant la forme
            de ``kt``.
        """
        kt = np.atleast_1d(np.asarray(kt, dtype=float))
        weight = self.r * self.wr
        out = []
        for mode, fr, ft in zip(self.modes, self.fr, self.ft):
            a1 = mode.n + 1
            a2 = mode.n - 1
            j1 = jv(a1, np.outer(kt, self.r))
            j2 = jv(a2, np.outer(kt, self.r))
            out.append((j1 @ (fr * weight), j1 @ (ft * weight),
                        j2 @ (fr * weight), j2 @ (ft * weight)))
        return out

    # ------------------------------------------------------------------
    # Transformee transverse des modes
    # ------------------------------------------------------------------
    def _transforms(self, kt, hankels, psi: float):
        """Transformees transverses ``Etilde(kt, psi)`` de tous les modes.

        Returns
        -------
        ndarray of shape (Nmodes, Nkt, 2)
            Composantes cartesiennes (x, y) de la transformee.
        """
        out = []
        for mode, (h1r, h1t, h2r, h2t) in zip(self.modes, hankels):
            n = mode.n
            a1 = n + 1
            a2 = n - 1
            p1 = 2.0 * np.pi * (-1j) ** a1
            p2 = 2.0 * np.pi * (-1j) ** a2
            if mode.parity == "sin" and mode.kind == "TM" and n > 0:
                # Le mode TM de parite sin a E_phi = -f_phi cos(n theta) :
                # la formule de type TE s'applique avec (f_r, -f_phi).
                h1t, h2t = -h1t, -h2t

            if n == 0:
                # Limites n -> 0, traitees separement.
                if mode.kind == "TE":
                    ex = 2j * np.pi * h1t * np.sin(psi)
                    ey = -2j * np.pi * h1t * np.cos(psi)
                else:
                    ex = -2j * np.pi * h1r * np.cos(psi)
                    ey = -2j * np.pi * h1r * np.sin(psi)
            elif mode.parity == "sin":
                # Polarisation (sin n theta, cos n theta).
                ex = (0.5 * (h1r - h1t) * p1 * np.sin(a1 * psi)
                      + 0.5 * (h2r + h2t) * p2 * np.sin(a2 * psi))
                ey = (0.5 * (h1t - h1r) * p1 * np.cos(a1 * psi)
                      + 0.5 * (h2t + h2r) * p2 * np.cos(a2 * psi))
            else:
                # Polarisation orthogonale (cos n theta, sin n theta).
                ex = (0.5 * (h1r + h1t) * p1 * np.cos(a1 * psi)
                      + 0.5 * (h2r - h2t) * p2 * np.cos(a2 * psi))
                ey = (0.5 * (h1r + h1t) * p1 * np.sin(a1 * psi)
                      + 0.5 * (h2t - h2r) * p2 * np.sin(a2 * psi))

            out.append(np.stack([ex, ey], axis=-1))
        return np.array(out)

    # ------------------------------------------------------------------
    # Noyau spectral moyenne sur psi
    # ------------------------------------------------------------------
    def kernel_average(self, kt):
        """``K_{pq}(k_t) = (1/2pi) int_0^{2pi} [z x E_p(-k)] . D_t . [z x E_q(k)] dpsi``.

        Returns
        -------
        ndarray of shape (Nkt, Nmodes, Nmodes)
        """
        kt = np.atleast_1d(np.asarray(kt, dtype=float))
        hankels = self.hankel_transforms(kt)
        n_modes = len(self.modes)
        n_kt = len(kt)
        total = np.zeros((n_kt, n_modes, n_modes), dtype=complex)

        for psi in self.psi:
            e = self._transforms(kt, hankels, psi)              # (M, K, 2)
            e_minus = self._transforms(kt, hankels, psi + np.pi)
            # z x E = (-E_y, E_x)
            e_cross = np.stack([-e[..., 1], e[..., 0]], axis=-1)
            ep_cross = np.stack([-e_minus[..., 1], e_minus[..., 0]], axis=-1)
            kv = kt[:, None] * np.array([np.cos(psi), np.sin(psi)])[None, :]
            kv_dot = np.einsum("ik,mik->mi", kv, e_cross)
            d_e = self.k0**2 * e_cross - kv[None, :, :] * kv_dot[..., None]
            total += np.einsum("mik,nik->imn", ep_cross, d_e)

        return total / self.npsi

    # ------------------------------------------------------------------
    # Integrale spectrale
    # ------------------------------------------------------------------
    def propagative(self):
        """Partie propagative ``0 <= k_t <= k_0`` (partie reelle de Y)."""
        x, w = leggauss(self.nth)
        theta = 0.25 * np.pi * (x + 1.0)
        w_theta = 0.25 * np.pi * w
        kt = self.k0 * np.sin(theta)
        kernel = self.kernel_average(kt)
        integral = np.einsum("k,kij->ij", self.k0 * np.sin(theta) * w_theta, kernel)
        return integral / (2.0 * np.pi * self.omega * mu0)

    def evanescent(self, umax: float | None = None):
        """Partie evanescente ``k_t > k_0`` (partie imaginaire de Y)."""
        if umax is None:
            umax = self.umax
        x, w = leggauss(self.nu)
        u = 0.5 * umax * (x + 1.0)
        w_u = 0.5 * umax * w
        kt = self.k0 * np.cosh(u)
        kernel = self.kernel_average(kt)
        # k_t dk_t / k_z = i k_0 cosh(u) du
        integral = np.einsum("k,kij->ij", 1j * self.k0 * np.cosh(u) * w_u, kernel)
        return integral / (2.0 * np.pi * self.omega * mu0)

    def matrix(self, umax: float | None = None):
        """Matrice complete ``Y = Y_prop + Y_evan``."""
        return self.propagative() + self.evanescent(umax=umax)

    # ------------------------------------------------------------------
    # Validation independante par le champ lointain
    # ------------------------------------------------------------------
    def far_field_conductance(self, nth: int = 160, nphi: int = 256):
        """Matrice de conductance obtenue par integration du champ lointain.

        Cette grandeur doit coincider avec ``Re(Y)``.  Elle fournit un controle
        independant de la formule spectrale.
        """
        x, w = leggauss(nth)
        theta = 0.25 * np.pi * (x + 1.0)
        w_theta = 0.25 * np.pi * w
        phi = 2.0 * np.pi * (np.arange(nphi) + 0.5) / nphi
        n_modes = len(self.modes)
        total = np.zeros((n_modes, n_modes), dtype=complex)

        for th, wth in zip(theta, w_theta):
            kt = np.array([self.k0 * np.sin(th)])
            hankels = self.hankel_transforms(kt)
            # E shape (Nphi, Nmodes, 2)
            e = np.array([self._transforms(kt, hankels, p)[:, 0, :] for p in phi])
            e_k = (e[..., 0] * np.cos(phi)[:, None]
                   + e[..., 1] * np.sin(phi)[:, None])       # (Nphi, M)
            term_e = np.einsum("pmc,pnc->mn", e.conj(), e)
            term_ek = np.einsum("pm,pn->mn", e_k.conj(), e_k)
            integrand = (np.cos(th) ** 2 * term_e
                         + np.sin(th) ** 2 * term_ek)
            total += integrand * np.sin(th) * wth * (2.0 * np.pi / nphi)

        return self.k0**2 / (4.0 * np.pi**2 * eta0) * total

    # ------------------------------------------------------------------
    # Controles
    # ------------------------------------------------------------------
    def checks(self, umax: float | None = None):
        """Retourne quelques indicateurs de validation."""
        y = self.matrix(umax=umax)
        re_y = np.real(y)
        eig = np.linalg.eigvalsh(0.5 * (re_y + re_y.T))
        return {
            "symmetry_error": float(np.max(np.abs(y - y.T))),
            "min_eigenvalue_ReY": float(np.min(eig)),
            "max_imag": float(np.max(np.abs(np.imag(y)))),
        }


def _demo():
    frequency = 30e9
    b = 0.015
    modes = [
        ApertureMode("TE", 1, 1, b, frequency),
        ApertureMode("TE", 1, 2, b, frequency),
        ApertureMode("TM", 1, 1, b, frequency, parity="sin"),
        ApertureMode("TM", 1, 2, b, frequency, parity="sin"),
    ]

    fs = FreeSpaceAdmittance(modes, b, frequency, nr=600, npsi=128, nth=240, nu=400)
    y_prop = fs.propagative()
    y_evan = fs.evanescent()
    y = y_prop + y_evan

    np.set_printoptions(precision=6, suppress=True, linewidth=120)
    print("Modes :", ", ".join(str(m) for m in modes))
    print("\nRe(Y) en mS :")
    print(1e3 * np.real(y))
    print("\nIm(Y) en mS :")
    print(1e3 * np.imag(y))
    print("\nAdmittances modales Y_q en mS :")
    print(1e3 * np.array([m.Y for m in modes]))
    print("\nRapport Re(Y_qq) / Y_q :")
    print(np.real(np.diag(y)) / np.array([m.Y for m in modes]))
    print("\nControles :", fs.checks())

    g_ff = fs.far_field_conductance(nth=120, nphi=256)
    print("\nErreur max |Re(Y) - G_far| :", np.max(np.abs(np.real(y) - np.real(g_ff))))

    print("\nConvergence de la partie evanescente :")
    for umax in (2.0, 3.0, 4.0, 5.0):
        ye = fs.evanescent(umax=umax)
        print(f"  umax = {umax:.1f}  diag(Im Y) = {1e3 * np.imag(np.diag(ye))}")


if __name__ == "__main__":
    _demo()
