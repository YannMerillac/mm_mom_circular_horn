"""Exemple 30 GHz du rapport : Y_fs à 4 modes puis cornet complet à 12 modes.

Exécution :
    python -m src.example_30ghz

Ce script reproduit les tableaux et les valeurs de la section 4.8 du rapport.
"""

from __future__ import annotations

import time

import numpy as np

from .free_space import FreeSpaceAdmittance
from .horn import reflection_matrices, solve_horn
from .modes import CircularMode
from .radiation import (
    directivity,
    far_field_power,
    half_power_beamwidth,
    pattern_cuts,
)

FREQ = 30e9
A_COL = 4.2e-3
B_APERTURE = 15.0e-3
LENGTH = 50.0e-3


def demo_yfs() -> None:
    """Tableau 4 modes et contrôles de Y_fs à 30 GHz (sections 4.5 et 4.8)."""
    print("=" * 72)
    print("Y_fs de l'ouverture circulaire b = 15 mm à 30 GHz (4 modes, n = 1)")
    print("=" * 72)

    modes = [
        CircularMode("TE", 1, 1, B_APERTURE, FREQ),
        CircularMode("TE", 1, 2, B_APERTURE, FREQ),
        CircularMode("TM", 1, 1, B_APERTURE, FREQ),
        CircularMode("TM", 1, 2, B_APERTURE, FREQ),
    ]
    t0 = time.perf_counter()
    fs = FreeSpaceAdmittance(modes, FREQ)
    y = fs.matrix()
    elapsed = time.perf_counter() - t0

    np.set_printoptions(precision=6, suppress=True, linewidth=110)
    print(f"Temps de calcul : {elapsed:.2f} s")
    print("\nMode      Y_q (mS)   Re(Y_qq) mS   Im(Y_qq) mS   Re(Y_qq)/Y_q")
    for i, m in enumerate(modes):
        print(
            f"{m.kind}{m.n}{m.p:<4d} {1e3 * m.Y:9.4f} "
            f"{1e3 * np.real(y[i, i]):13.4f} {1e3 * np.imag(y[i, i]):14.4f} "
            f"{np.real(y[i, i]) / np.real(m.Y):14.4f}"
        )

    print("\nRe(Y_fs) en mS :")
    print(1e3 * np.real(y))
    print("\nIm(Y_fs) en mS :")
    print(1e3 * np.imag(y))

    checks = fs.checks(y)
    g_ff = fs.far_field_conductance(nth=120, nphi=256)
    print("\nContrôles :")
    print(f"  symétrie ||Y - Y^T||_inf           : {checks['symmetry_error']:.3e} S")
    print(f"  min eig(Re Y)                      : {checks['min_eigenvalue_ReY']:.3e} S")
    print(f"  écart max |Re(Y) - G_far|          : "
          f"{np.max(np.abs(np.real(y) - np.real(g_ff))):.3e} S")


def demo_horn() -> None:
    """Cornet complet à 30 GHz : 48 sections et 12 modes (section 4.8)."""
    print("\n" + "=" * 72)
    print("Cornet 30 GHz : a = 4.2 mm, b = 15 mm, L = 50 mm, "
          "48 sections, 12 modes")
    print("=" * 72)

    sol = solve_horn(
        FREQ, A_COL, B_APERTURE, LENGTH,
        nsec=48, nte=6, ntm=6,
        # Paramètres par défaut du rapport :
        # nr=600, npsi=128, nth=240, nu=400, umax=4.
    )

    print(f"Temps de calcul : {sol.elapsed:.2f} s")
    print(f"Gamma TE11 = {sol.Gamma.real:+.6e} {sol.Gamma.imag:+.6e}j")
    print(
        f"|Gamma| = {abs(sol.Gamma):.4e} "
        f"({20.0 * np.log10(abs(sol.Gamma)):.2f} dB), "
        f"arg = {np.degrees(np.angle(sol.Gamma)):.1f} deg"
    )
    print(f"P_inc = {sol.P_inc:.6e} W")
    print(f"P_ref = {sol.P_ref:.6e} W")
    print(f"P_rad = {sol.P_rad:.6e} W")
    print(f"P_acc = {sol.P_acc:.6e} W")
    print(f"eta_r = {sol.eta_radiation:.6f}")
    print(f"eta_m = {sol.eta_mismatch:.6f}")
    print(f"eta_tot = {sol.eta_total:.6f}")
    print(f"défaut de bilan = {sol.power_error:.3e}")

    print("\nChamp d'ouverture V :")
    print("Mode      |V_q|      arg(V_q) deg")
    for m, v in zip(sol.modes_out, sol.V):
        print(f"{m.kind}{m.n}{m.p:<4d} {abs(v):10.5f} {np.degrees(np.angle(v)):14.2f}")

    k0 = sol.fs.k0
    lam0 = 2.0 * np.pi / k0
    Dmax = float(directivity(sol, [0.0], [0.0])[0, 0])
    # Convention du rapport : surface équivalente basée sur la directivité.
    eta_ap = lam0**2 * Dmax / (4.0 * np.pi**2 * sol.b**2)
    Aeff = lam0**2 * Dmax / (4.0 * np.pi)
    print(f"\nD_max = {Dmax:.2f} ({10.0 * np.log10(Dmax):.2f} dBi)")
    print(f"eta_ap = {eta_ap:.4f}, A_eff = {Aeff:.4e} m^2")

    theta, D_E, D_H = pattern_cuts(sol, ntheta=721)
    w_E, _ = half_power_beamwidth(np.degrees(theta), D_E)
    w_H, _ = half_power_beamwidth(np.degrees(theta), D_H)
    print(f"HPBW plan E = {w_E:.2f} deg, plan H = {w_H:.2f} deg")

    P_ff = far_field_power(sol)
    print(f"P_ff (intégration du diagramme) = {P_ff:.6e} W, "
          f"écart relatif = {abs(P_ff - sol.P_rad) / sol.P_rad:.3e}")

    # Contrôles algébriques et de réciprocité.
    gamma_direct, gamma_charge = reflection_matrices(sol)
    g_ff = sol.fs.far_field_conductance()
    print("\nContrôles :")
    print(f"  |Gamma_direct - Gamma_charge|      : "
          f"{np.max(np.abs(gamma_direct - gamma_charge)):.3e}")
    print(f"  ||Y_fs - Y_fs^T||_inf              : "
          f"{np.max(np.abs(sol.Y_fs - sol.Y_fs.T)):.3e} S")
    print(f"  ||Y_in - Y_in^T||_inf              : "
          f"{np.max(np.abs(sol.Y_in - sol.Y_in.T)):.3e} S")
    print(f"  écart max |Re(Y_fs) - G_far|       : "
          f"{np.max(np.abs(np.real(sol.Y_fs) - np.real(g_ff))):.3e} S")
    print(f"  min eig(Re Y_fs)                   : "
          f"{np.min(np.linalg.eigvalsh(np.real(sol.Y_fs))):.3e} S")
    print(f"  cond(Y_in + Y_fs)                  : "
          f"{np.linalg.cond(sol.Y_in + sol.Y_fs):.1f}")


def main() -> None:
    demo_yfs()
    demo_horn()


if __name__ == "__main__":
    main()
