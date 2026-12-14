"""Cornet circulaire baffle a 30 GHz : modele modal complet.

Le script assemble

* l'interieur du cornet, decrit par une cascade de jonctions cylindriques
  (chapitre 3) : ``S_in`` ;
* l'ouverture bafflee, decrite par la matrice d'admittance de rayonnement
  ``Y_fs`` (chapitre 4, module ``free_space_admittance``) ;
* le systeme de Galerkin modal ``(Y_in + Y_fs) V = 2 H_inc``.

Il produit

* le coefficient de reflexion du mode TE11 au col ;
* le champ d'ouverture ``V`` ;
* le bilan de puissance ``P_inc = P_ref + P_rad`` ;
* le diagramme en champ lointain, la directivite et le gain ;
* une etude de convergence modale et un balayage en frequence.

Conventions identiques a ``circular_mode_v2.py`` et au rapport :
temps en ``exp(i omega t)``, propagation en ``exp(-i beta z)``, modes
normalises par ``int |e|^2 dS = 1``.
"""

from __future__ import annotations

import json
import time

import numpy as np
from scipy.special import jn_zeros, jnp_zeros

from circular_mode_v2 import CircularMode, compute_coupling_matrix, compute_step_gsm
from free_space_admittance import ApertureMode, FreeSpaceAdmittance, c, eta0

MM = 1e-3


# ----------------------------------------------------------------------
# Modes et geometrie
# ----------------------------------------------------------------------
def mode_names(nte: int, ntm: int):
    return [("TE", p) for p in range(1, nte + 1)] + [("TM", p) for p in range(1, ntm + 1)]


def build_modes(radius: float, frequency: float, nte: int, ntm: int,
                loss: float = 0.0):
    """Modes TE/TM d'ordre azimutal 1, tous de meme polarisation.

    Les modes TM sont construits avec la parite azimutale ``'sin'``, comme
    les modes TE : on obtient ainsi le couple co-polarise TE(sin, cos) et
    TM(sin, -cos), qui decrit une polarisation lineaire et qui est couple
    par les discontinuites.  Le TM de parite ``'cos'``, de dependance
    (cos, sin), est la polarisation orthogonale ; il est decouple pour une
    structure de revolution et n'est pas retenu ici.

    ``loss`` introduit une regularization ``k_0^2 -> k_0^2 (1 + i loss)``
    qui borne l'admittance des modes TM au voisinage de la coupure.  Elle
    est nulle par defaut.
    """
    modes = [CircularMode(kind, 1, p, radius, frequency,
                          parity="sin" if kind == "TM" else None)
             for kind, p in mode_names(nte, ntm)]
    if loss:
        omega = 2.0 * np.pi * frequency
        k0 = omega / c
        mu0 = 4e-7 * np.pi
        eps0 = 1.0 / (c**2 * mu0)
        for m in modes:
            m.beta = np.sqrt(k0**2 * (1.0 + 1j * loss) - m.kc**2)
            if m.beta.imag > 0.0:
                m.beta = -m.beta
            m.Y = (m.beta / (omega * mu0) if m.type == "TE"
                   else omega * eps0 / m.beta)
    return modes


def horn_radius(z: float, a: float, b: float, length: float) -> float:
    """Profil du cornet, identique a ``get_required_modes.py``."""
    return a + (b - a) * (z / length) ** 1.5


# ----------------------------------------------------------------------
# Produit de Redheffer et phases de propagation
# ----------------------------------------------------------------------
def star(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Produit de Redheffer ``A * B`` (port 2 de A vers port 1 de B)."""
    n = A.shape[0] // 2
    A11, A12, A21, A22 = A[:n, :n], A[:n, n:], A[n:, :n], A[n:, n:]
    B11, B12, B21, B22 = B[:n, :n], B[:n, n:], B[n:, :n], B[n:, n:]
    I = np.eye(n)
    X = np.linalg.solve(I - B11 @ A22, np.eye(n))
    Y = np.linalg.solve(I - A22 @ B11, np.eye(n))
    S11 = A11 + A12 @ X @ B11 @ A21
    S12 = A12 @ X @ B12
    S21 = B21 @ Y @ A21
    S22 = B22 + B21 @ Y @ A22 @ B12
    return np.block([[S11, S12], [S21, S22]])


def with_phase(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Reference les ondes du port 1 de ``S`` a une distance ``l`` en amont."""
    n = S.shape[0] // 2
    S11, S12 = S[:n, :n], S[:n, n:]
    S21, S22 = S[n:, :n], S[n:, n:]
    return np.block([[W @ S11 @ W, W @ S12], [S21 @ W, S22]])


# ----------------------------------------------------------------------
# Cascade interieure
# ----------------------------------------------------------------------
def interior_s_matrix(frequency, a, b, length, nsec, nte, ntm,
                      loss=0.0, verbose=False):
    """Matrice S du cornet entre le col (port 1) et l'ouverture (port 2)."""
    z = np.linspace(0.0, length, nsec + 1)
    radii = horn_radius(z, a, b, length)
    dz = length / nsec

    S_tot = None
    for i in range(1, nsec + 1):
        m1 = build_modes(radii[i - 1], frequency, nte, ntm, loss)
        m2 = build_modes(radii[i], frequency, nte, ntm, loss)
        M = compute_coupling_matrix(m1, m2, radii[i - 1])
        S, *_ = compute_step_gsm(m1, m2, M)
        if S_tot is None:
            S_tot = S
        else:
            # Section droite de rayon radii[i-1] et de longueur dz.
            beta = np.array([m.beta for m in m1])
            W = np.diag(np.exp(-1j * beta * dz))
            S_tot = star(S_tot, with_phase(S, W))
        if verbose:
            print(f"  jonction {i:2d}/{nsec} : r = {radii[i-1]*1e3:5.2f} -> "
                  f"{radii[i]*1e3:5.2f} mm")

    m_out = build_modes(b, frequency, nte, ntm, loss)
    m_in = build_modes(a, frequency, nte, ntm, loss)
    return S_tot, m_in, m_out


# ----------------------------------------------------------------------
# Resolution du systeme de Galerkin
# ----------------------------------------------------------------------
def solve_horn(frequency, a, b, length, nsec, nte, ntm, fs_kwargs=None,
               loss=0.0, verbose=False):
    t0 = time.time()
    S, m_in, m_out = interior_s_matrix(frequency, a, b, length, nsec, nte, ntm,
                                       loss, verbose)

    n = len(m_out)
    S11, S12, S21, S22 = S[:n, :n], S[:n, n:], S[n:, :n], S[n:, n:]

    Y = np.diag([m.Y for m in m_out])
    I = np.eye(n)

    # Admittance d'entree vue de l'ouverture.
    Y_in = Y @ np.linalg.solve(I + S22, I - S22)

    # Modes d'ouverture pour Y_fs (meme base normalisee).
    aperture = [ApertureMode(kind, 1, p, b, frequency,
                             parity="sin" if kind == "TM" else None)
                for kind, p in mode_names(nte, ntm)]
    kw = dict(nr=600, npsi=64, nth=200, nu=200)
    if fs_kwargs:
        kw.update(fs_kwargs)
    fs = FreeSpaceAdmittance(aperture, b, frequency, **kw)
    Y_fs = fs.matrix()

    # Excitation TE11 au col, amplitude 1.
    a_plus = np.zeros(n, dtype=complex)
    a_plus[0] = 1.0

    H_inc = Y @ np.linalg.solve(I + S22, S21 @ a_plus)
    V = 2.0 * np.linalg.solve(Y_in + Y_fs, H_inc)

    c_minus = np.linalg.solve(I + S22, V - S21 @ a_plus)
    a_minus = S11 @ a_plus + S12 @ c_minus

    Y1 = np.diag([m.Y for m in m_in])
    P_inc = 0.5 * np.real(a_plus.conj() @ Y1 @ a_plus)
    P_ref = 0.5 * np.real(a_minus.conj() @ Y1 @ a_minus)
    P_rad = 0.5 * np.real(V.conj() @ Y_fs @ V)

    out = dict(
        frequency=frequency, a=a, b=b, length=length, nsec=nsec,
        nte=nte, ntm=ntm,
        S=S, S11=S11, S12=S12, S21=S21, S22=S22,
        m_in=m_in, m_out=m_out, aperture=aperture, fs=fs,
        Y=Y, Y_in=Y_in, Y_fs=Y_fs, V=V, a_plus=a_plus, a_minus=a_minus,
        P_inc=P_inc, P_ref=P_ref, P_rad=P_rad,
        Gamma=complex(a_minus[0]),
        elapsed=time.time() - t0,
    )
    return out


# ----------------------------------------------------------------------
# Champ lointain
# ----------------------------------------------------------------------
def far_field(res, theta, phi):
    """Champ lointain ``E_ff * r * exp(+i k0 r)`` (sans le facteur global).

    Returns
    -------
    A : ndarray (len(theta), len(phi), 3)
        Vecteur ``r_hat x (z_hat x Etilde)``, proportionnel a ``r E_ff``
        (facteur global ``-2 i k0 / (4 pi)`` omis).
    """
    fs = res["fs"]
    k0 = fs.k0
    theta = np.atleast_1d(theta)
    phi = np.atleast_1d(phi)
    out = np.zeros((len(theta), len(phi), 3), dtype=complex)

    for it, th in enumerate(theta):
        kt = np.array([k0 * np.sin(th)])
        hankels = fs.hankel_transforms(kt)
        for ip, ph in enumerate(phi):
            e = fs._transforms(kt, hankels, ph)[:, 0, :]   # (M, 2)
            Et = res["V"] @ e                               # (2,)
            z_cross = np.array([-Et[1], Et[0]])
            rh = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph),
                           np.cos(th)])
            out[it, ip] = np.cross(rh, np.array([z_cross[0], z_cross[1], 0.0]))
    return out


def directivity(res, ntheta=181, nphi=181):
    """Directivite ``D(theta, phi)`` et puissance rayonnee par le champ lointain."""
    theta = np.linspace(1e-6, 0.5 * np.pi, ntheta)
    phi = np.linspace(0.0, 2.0 * np.pi, nphi, endpoint=False)
    A = far_field(res, theta, phi)
    k0 = res["fs"].k0
    E2r2 = (k0 / (2.0 * np.pi)) ** 2 * np.sum(np.abs(A) ** 2, axis=-1)
    dtheta = theta[1] - theta[0]
    dphi = 2.0 * np.pi / nphi
    P_ff = 0.5 / eta0 * np.sum(E2r2 * np.sin(theta)[:, None]) * dtheta * dphi
    D = 4.0 * np.pi * E2r2 / (2.0 * eta0 * res["P_rad"])
    return dict(theta=theta, phi=phi, A=A, D=D, P_ff=P_ff)


def pattern_cuts(res, ntheta=721):
    """Coupes E (phi = 90 deg) et H (phi = 0)."""
    theta = np.linspace(1e-6, 0.5 * np.pi, ntheta)
    AE = far_field(res, theta, [0.5 * np.pi])[:, 0, :]
    AH = far_field(res, theta, [0.0])[:, 0, :]
    k0 = res["fs"].k0
    E2r2 = (k0 / (2.0 * np.pi)) ** 2 * np.sum(np.abs(AE) ** 2, axis=1)
    H2r2 = (k0 / (2.0 * np.pi)) ** 2 * np.sum(np.abs(AH) ** 2, axis=1)
    D = lambda x: 4.0 * np.pi * x / (2.0 * eta0 * res["P_rad"])
    return theta, D(E2r2), D(H2r2)


def hpbw(theta_deg, D):
    """Largeur a mi-puissance (degres) et direction du maximum.

    Si le maximum est sur l'axe (theta = 0), la largeur est comptee des
    deux cotes de l'axe.
    """
    D = np.asarray(D)
    peak = int(np.argmax(D))
    half = 0.5 * D[peak]
    i = peak
    while i + 1 < len(D) and D[i + 1] > half:
        i += 1
    j = peak
    while j - 1 >= 0 and D[j - 1] > half:
        j -= 1
    width = theta_deg[i] - theta_deg[j]
    if j == 0:
        width *= 2.0
    return width, theta_deg[peak]


# ----------------------------------------------------------------------
# Demonstration
# ----------------------------------------------------------------------
def main():
    f = 30e9
    a, b, L = 4.2 * MM, 15.0 * MM, 50.0 * MM
    nsec = 12

    print("=" * 72)
    print("Cornet 30 GHz : a = 4.2 mm, b = 15 mm, L = 50 mm")
    print("=" * 72)

    res = solve_horn(f, a, b, L, nsec, nte=3, ntm=3, verbose=True)
    print(f"\nTemps de calcul : {res['elapsed']:.1f} s")
    print(f"Gamma TE11 = {res['Gamma']:.5f}  ({20*np.log10(abs(res['Gamma'])):.2f} dB)")
    print(f"|a-| = {np.linalg.norm(res['a_minus']):.3e}")
    print(f"P_inc = {res['P_inc']:.6e} W")
    print(f"P_ref = {res['P_ref']:.6e} W")
    print(f"P_rad = {res['P_rad']:.6e} W")
    eps = abs(res['P_inc'] - res['P_ref'] - res['P_rad']) / res['P_inc']
    print(f"epsilon_P = {eps:.3e}")
    print(f"V (TE11) = {res['V'][0]:.4f}")

    d = directivity(res, 181, 181)
    print(f"P_ff = {d['P_ff']:.6e} W   (ecart relatif {abs(d['P_ff']-res['P_rad'])/res['P_rad']:.2e})")
    print(f"D_max = {np.max(d['D']):.2f} ({10*np.log10(np.max(d['D'])):.2f} dBi)")

    # Controles de Y_fs.
    Yf = res["Y_fs"]
    print(f"Y_fs : symetrie {np.max(np.abs(Yf-Yf.T)):.2e}, "
          f"min eig Re(Y_fs) {np.min(np.linalg.eigvalsh(np.real(Yf))):.3e}")

    # Balayage en frequence.
    print("\nBalayage en frequence (9 modes) :")
    for fg in np.arange(26e9, 40.1e9, 1e9):
        r = solve_horn(float(fg), a, b, L, nsec, nte=3, ntm=3,
                       fs_kwargs=dict(nr=400, npsi=32, nth=120, nu=160))
        print(f"  f = {fg/1e9:4.0f} GHz  |Gamma| = {20*np.log10(abs(r['Gamma'])):7.2f} dB"
              f"  P_rad/P_inc = {r['P_rad']/r['P_inc']:.4f}")

    np.savez("horn_30ghz_results.npz",
             frequency=f, V=res["V"], Y_fs=res["Y_fs"],
             Gamma=res["Gamma"], P_inc=res["P_inc"],
             P_ref=res["P_ref"], P_rad=res["P_rad"])
    print("\nResultats sauves dans horn_30ghz_results.npz")


if __name__ == "__main__":
    main()
