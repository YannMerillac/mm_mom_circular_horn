"""Références modales légères, exécutables sans solveur pleine ondes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.constants import c
from src.horn import solve_horn
from src.modes import CircularMode
from src.regenerate_figures import (
    aperture_metrics,
    pattern_metrics,
    power_groups,
    summarize,
)
from validation.io_utils import OUTPUT_DIR, ensure_output_dir, write_json

FREQUENCY = 30e9
A_COL = 4.2e-3
B_APERTURE = 15e-3
LENGTH = 50e-3


def uniform_reference(radius=B_APERTURE, length=LENGTH, frequency=FREQUENCY):
    """Transmission analytique d'un guide circulaire uniforme TE11."""
    mode = CircularMode("TE", 1, 1, radius, frequency)
    propagation = np.exp(-1j * mode.beta * length)
    return {
        "radius_m": radius,
        "length_m": length,
        "frequency_hz": frequency,
        "beta_rad_per_m": mode.beta,
        "cutoff_hz": mode.kc * c / (2.0 * np.pi),
        "S21_expected": propagation,
        "S21_expected_dB": 20.0 * np.log10(abs(propagation)),
        "S21_expected_arg_deg": float(np.degrees(np.angle(propagation))),
    }


def horn_reference(nsec=8, nte=3, ntm=3):
    """Résolution modale du cornet avec la cascade corrigée."""
    sol = solve_horn(
        FREQUENCY, A_COL, B_APERTURE, LENGTH,
        nsec=nsec, nte=nte, ntm=ntm,
    )
    result = summarize(sol, extended=False)
    result["pattern"] = pattern_metrics(sol)
    result["aperture"] = aperture_metrics(sol)
    result["power_groups"] = power_groups(sol)
    result["geometry"] = {
        "a_m": A_COL,
        "b_m": B_APERTURE,
        "L_m": LENGTH,
        "nsec": nsec,
        "nte": nte,
        "ntm": ntm,
        "coordinate": "locale zeta=0 au col, zeta=L à l'ouverture",
    }
    return sol, result


def main():
    ensure_output_dir()
    result = {
        "status": "modal_only",
        "uniform": uniform_reference(),
        "horn": horn_reference()[1],
        "note": "Référence modale uniquement ; aucun solveur pleine ondes n'est requis.",
    }
    write_json(OUTPUT_DIR / "modal_reference.json", result)

    horn = result["horn"]
    np.savez(
        OUTPUT_DIR / "modal_reference.npz",
        Gamma=horn["Gamma"],
        V=horn["V"],
        D=horn["D"],
        P_inc=horn["P_inc"],
        P_ref=horn["P_ref"],
        P_rad=horn["P_rad"],
        pattern_theta=horn["pattern"]["theta"],
        pattern_E=horn["pattern"]["D_E"],
        pattern_H=horn["pattern"]["D_H"],
    )
    print(f"Guide uniforme : S21 attendu = {result['uniform']['S21_expected']}")
    print(f"Cornet Ns=8 : Gamma = {horn['Gamma_dB']:.3f} dB, D = {horn['D_dBi']:.3f} dBi")
    print(f"Fichiers écrits dans {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
