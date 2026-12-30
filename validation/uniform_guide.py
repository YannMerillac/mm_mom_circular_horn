"""Benchmark openEMS d'un guide circulaire uniforme TE11.

API suivie : tutoriel openEMS 0.37 ``Circ_Waveguide.py``.
Le script compare S21 à la phase analytique entre les plans des sondes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from validation.io_utils import (
    OUTPUT_DIR,
    ensure_output_dir,
    simulation_path,
    write_json,
)
from validation.modal_reference import uniform_reference


def run(sim_path=None, resolution=1.0, frequency=30e9, post_proc_only=False):
    """Exécute le guide uniforme et retourne les grandeurs comparées."""
    from CSXCAD import ContinuousStructure
    from CSXCAD.CSRectGrid import CoordinateSystem
    from openEMS import openEMS

    from src.modes import CircularMode

    unit = 1e-3  # dessin en mm
    radius = 15.0
    length = 50.0
    f_start = frequency - 1e9
    f_stop = frequency + 1e9
    sim_path = Path(sim_path) if sim_path is not None else simulation_path("uniform_guide")
    sim_path.mkdir(parents=True, exist_ok=True)

    FDTD = openEMS(EndCriteria=1e-4, CoordSystem=1)
    FDTD.SetGaussExcite(0.5 * (f_start + f_stop), 0.5 * (f_stop - f_start))
    # PML sur les deux faces z, parois PEC dans les directions transverses.
    FDTD.SetBoundaryCond([0, 0, 0, 0, 3, 3])

    CSX = ContinuousStructure(CoordSystem=CoordinateSystem.CYLINDRICAL)
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(unit)
    mesh.SetLines("r", [0.0, radius])
    mesh.SetLines("a", [0.0, 2.0 * np.pi])
    mesh.SetLines("z", [0.0, length])
    for direction, res in zip("raz", [resolution, 2.0 * np.pi / 48.0, resolution]):
        mesh.SmoothMeshLines(direction, res)

    r_lines = mesh.GetLines("r")
    a_lines = mesh.GetLines("a")
    z_lines = mesh.GetLines("z")
    if len(z_lines) <= 15:
        raise ValueError("la résolution est trop grossière pour positionner les ports")

    ports = []
    start = [r_lines[0], a_lines[0], z_lines[7]]
    stop0 = z_lines[14]
    stop = [r_lines[-1], a_lines[-1], stop0]
    ports.append(FDTD.AddCircWaveGuidePort(0, start, stop, "z", radius * unit, "TE11", 0, 1))

    start = [r_lines[0], a_lines[0], z_lines[-14]]
    stop1 = z_lines[-15]
    stop = [r_lines[-1], a_lines[-1], stop1]
    ports.append(FDTD.AddCircWaveGuidePort(1, start, stop, "z", radius * unit, "TE11"))

    if not post_proc_only:
        FDTD.Run(str(sim_path), cleanup=True)

    frequencies = np.array([frequency])
    for port in ports:
        port.CalcPort(str(sim_path), frequencies)

    s11 = ports[0].uf_ref / ports[0].uf_inc
    s21 = ports[1].uf_ref / ports[0].uf_inc
    ZL = ports[0].uf_tot / ports[0].if_tot
    ZL_analytic = ports[0].ZL

    reference_length = (stop1 - stop0) * unit
    mode = CircularMode("TE", 1, 1, radius * unit, frequency)
    expected = np.exp(-1j * mode.beta * reference_length)
    phase_error = float(np.degrees(np.angle(s21 / expected)))

    result = {
        "status": "openEMS_completed",
        "solver": "openEMS",
        "frequency_hz": frequency,
        "radius_m": radius * unit,
        "length_m": length * unit,
        "resolution_mm": resolution,
        "reference_length_m": reference_length,
        "port_stop_0_m": stop0 * unit,
        "port_stop_1_m": stop1 * unit,
        "S11": s11,
        "S11_dB": 20.0 * np.log10(abs(s11)),
        "S21": s21,
        "S21_dB": 20.0 * np.log10(abs(s21)),
        "S21_expected": expected,
        "S21_expected_dB": 20.0 * np.log10(abs(expected)),
        "S21_complex_error": abs(s21 - expected),
        "S21_dB_error": 20.0 * np.log10(abs(s21)) - 20.0 * np.log10(abs(expected)),
        "S21_phase_error_deg": phase_error,
        "ZL": ZL,
        "ZL_analytic": ZL_analytic,
        "analytic_reference": uniform_reference(radius * unit, reference_length, frequency),
        "note": "S21 est comparé entre les plans stop des sondes, pas entre les extrémités physiques du guide.",
    }

    ensure_output_dir()
    write_json(OUTPUT_DIR / "uniform_guide_openems.json", result)
    np.savez(
        OUTPUT_DIR / "uniform_guide_openems.npz",
        S11=s11,
        S21=s21,
        S21_expected=expected,
        ZL=ZL,
        ZL_analytic=ZL_analytic,
        reference_length=reference_length,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=float, default=1.0, help="pas radial/axial en mm")
    parser.add_argument("--frequency", type=float, default=30e9)
    parser.add_argument("--post-proc-only", action="store_true")
    args = parser.parse_args()
    result = run(resolution=args.resolution, frequency=args.frequency, post_proc_only=args.post_proc_only)
    print(f"S11 = {result['S11_dB']:.2f} dB")
    print(f"S21 = {result['S21_dB']:.3f} dB ; attendu = {result['S21_expected_dB']:.3f} dB")
    print(f"Erreur de phase S21 = {result['S21_phase_error_deg']:.3f} deg")
    print(f"ZL = {result['ZL']} ; analytique = {result['ZL_analytic']}")


if __name__ == "__main__":
    main()
