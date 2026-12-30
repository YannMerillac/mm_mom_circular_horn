"""Comparaison des résultats modaux et openEMS, sans critère de certification."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from validation.io_utils import OUTPUT_DIR, complex_value, read_json, write_json


def _angle_difference(first, second):
    return (first - second + 180.0) % 360.0 - 180.0


def compare():
    modal_path = OUTPUT_DIR / "modal_reference.json"
    if not modal_path.exists():
        raise FileNotFoundError("exécuter d'abord validation/modal_reference.py")
    modal = read_json(modal_path)
    result = {"status": "modal_only", "comparisons": {}}

    uniform_path = OUTPUT_DIR / "uniform_guide_openems.json"
    if uniform_path.exists():
        full = read_json(uniform_path)
        expected = complex_value(modal["uniform"]["S21_expected"])
        measured = complex_value(full["S21"])
        result["comparisons"]["uniform_guide"] = {
            "S21_complex_error": float(abs(measured - expected)),
            "S21_dB_difference": float(full["S21_dB"] - full["S21_expected_dB"]),
            "S21_phase_difference_deg": float(
                _angle_difference(
                    float(np.degrees(np.angle(measured))),
                    float(np.degrees(np.angle(expected))),
                )
            ),
            "ZL_difference": complex_value(full["ZL"]) - complex_value(full["ZL_analytic"]),
        }
        result["status"] = "partial"

    horn_path = OUTPUT_DIR / "horn_ns8_openems.json"
    if horn_path.exists():
        full = read_json(horn_path)
        modal_gamma = complex_value(modal["horn"]["Gamma"])
        full_gamma = complex_value(full["Gamma_col"])
        comparison = {
            "Gamma_complex_error": float(abs(full_gamma - modal_gamma)),
            "Gamma_dB_difference": float(full["Gamma_col_dB"] - modal["horn"]["Gamma_dB"]),
            "Gamma_arg_difference_deg": float(
                _angle_difference(full["Gamma_col_arg_deg"], modal["horn"]["Gamma_arg_deg"])
            ),
            "D_dBi_difference": float(full["Dmax_dBi"] - modal["horn"]["D_dBi"]),
            "aperture_efficiency_difference": float(
                full["aperture_efficiency"] - modal["horn"]["eta_ap"]
            ),
        }
        for key, modal_key, full_key in (
            ("HPBW_E_difference_deg", "HPBW_E_deg", "0"),
            ("HPBW_H_difference_deg", "HPBW_H_deg", "90"),
        ):
            if full_key in full.get("HPBW_deg", {}) and modal_key in modal["horn"]["pattern"]:
                comparison[key] = float(
                    full["HPBW_deg"][full_key] - modal["horn"]["pattern"][modal_key]
                )
        result["comparisons"]["horn_ns8"] = comparison
        result["status"] = "compared" if result["status"] == "partial" else "partial"

    write_json(OUTPUT_DIR / "comparison.json", result)
    print(f"Statut : {result['status']}")
    for name, metrics in result["comparisons"].items():
        print(f"\n{name}")
        for key, value in metrics.items():
            print(f"  {key}: {value}")
    print(f"\nComparaison écrite dans {OUTPUT_DIR / 'comparison.json'}")
    return result


if __name__ == "__main__":
    compare()
