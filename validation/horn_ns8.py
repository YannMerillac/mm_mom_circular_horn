"""Validation openEMS allégée du cornet circulaire à Ns=8.

La géométrie reprend les APIs documentées dans ``Conical_Horn_Antenna.py`` :
``AddRotPoly(..., seamless=True)``, ``AddCircWaveGuidePort`` et NF2FF.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from validation.io_utils import OUTPUT_DIR, ensure_output_dir, simulation_path, write_json

A_COL = 4.2
B_APERTURE = 15.0
LENGTH = 50.0
FEED_LENGTH = 30.0
WALL_THICKNESS = 0.15
BAFFLE_RADIUS = 40.0
SIM_HALF_WIDTH = 60.0
SIM_Z_MAX = 110.0


def profile(z, a=A_COL, b=B_APERTURE, length=LENGTH):
    z = np.asarray(z, dtype=float)
    return a + (b - a) * (z / length) ** 1.5


def _sample_profile(nsec, smooth):
    if smooth:
        z = np.linspace(0.0, LENGTH, max(33, 4 * nsec + 1))
        return profile(z), z
    z_stations = np.linspace(0.0, LENGTH, nsec + 1)
    radii = profile(z_stations)
    r_values = []
    z_values = []
    for j in range(1, len(z_stations)):
        r_values.extend([radii[j], radii[j]])
        z_values.extend([z_stations[j - 1], z_stations[j]])
    return np.asarray(r_values), np.asarray(z_values)


def _rotational_polygon(nsec, smooth, thickness):
    """Polygone (rayon, z) de la paroi interne/externe, col vers ouverture."""
    radii, z_values = _sample_profile(nsec, smooth)
    outer_radii = radii + thickness
    r_points = np.concatenate(
        ([A_COL + thickness], outer_radii, [B_APERTURE], radii[-2::-1], [A_COL])
    )
    z_points = np.concatenate(
        ([-FEED_LENGTH], z_values, [LENGTH], z_values[-2::-1], [-FEED_LENGTH])
    )
    return np.array([r_points, z_points])


def _baffle_polygon(z_aperture, thickness):
    """Anneau PEC d'ouverture b à BAFFLE_RADIUS, face avant à z_aperture."""
    return np.array(
        [
            [B_APERTURE, BAFFLE_RADIUS, BAFFLE_RADIUS, B_APERTURE],
            [z_aperture - thickness, z_aperture - thickness, z_aperture, z_aperture],
        ]
    )


def _nearest_line(lines, value):
    return float(lines[np.argmin(np.abs(lines - value))])


def run(sim_path=None, resolution=2.0, frequency=30e9, smooth=False, post_proc_only=False):
    """Exécute le cas cornet et retourne S11 dé-embeddé et le champ lointain."""
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.physical_constants import C0

    from src.modes import CircularMode
    from src.radiation import half_power_beamwidth

    unit = 1e-3  # dessin en mm
    f_start = frequency - 1e9
    f_stop = frequency + 1e9
    sim_path = Path(sim_path) if sim_path is not None else simulation_path("horn_ns8")
    sim_path.mkdir(parents=True, exist_ok=True)
    nsec = 8

    FDTD = openEMS(NrTS=30000, EndCriteria=1e-4)
    FDTD.SetGaussExcite(0.5 * (f_start + f_stop), 0.5 * (f_stop - f_start))
    FDTD.SetBoundaryCond(["PML_8"] * 6)

    CSX = ContinuousStructure()
    FDTD.SetCSX(CSX)
    mesh = CSX.GetGrid()
    mesh.SetDeltaUnit(unit)
    mesh.SetLines(
        "x",
        [-SIM_HALF_WIDTH, -B_APERTURE, -A_COL, 0.0, A_COL, B_APERTURE, SIM_HALF_WIDTH],
    )
    mesh.SmoothMeshLines("x", resolution, ratio=1.4)
    mesh.SetLines("y", mesh.GetLines("x"))
    z_stations = np.linspace(0.0, LENGTH, nsec + 1)
    mesh.SetLines("z", np.unique(np.concatenate(([-FEED_LENGTH], z_stations, [SIM_Z_MAX]))))
    mesh.SmoothMeshLines("z", resolution, ratio=1.4)

    x_lines = mesh.GetLines("x")
    y_lines = mesh.GetLines("y")
    z_lines = mesh.GetLines("z")
    if min(len(x_lines), len(y_lines), len(z_lines)) <= 17:
        raise ValueError("la résolution est trop grossière pour les ports et la boîte NF2FF")

    horn = CSX.AddMetal("Horn_NS8", seamless=True)
    horn.AddRotPoly(
        points=_rotational_polygon(nsec, smooth, WALL_THICKNESS),
        norm_dir="x",
        elevation=0,
        rot_axis="z",
        angle=[0, 2.0 * np.pi],
        priority=10,
    )
    baffle = CSX.AddMetal("Baffle", seamless=True)
    baffle.AddRotPoly(
        points=_baffle_polygon(LENGTH, WALL_THICKNESS),
        norm_dir="x",
        elevation=0,
        rot_axis="z",
        angle=[0, 2.0 * np.pi],
        priority=10,
    )

    start_z = _nearest_line(z_lines, z_lines[0] + max(5.0 * resolution, 2.0))
    stop_z = _nearest_line(z_lines, z_lines[0] + FEED_LENGTH / 2.0)
    if start_z >= stop_z:
        raise ValueError("la résolution ne permet pas de placer le port dans le guide d'alimentation")
    port = FDTD.AddCircWaveGuidePort(
        0,
        [-A_COL, -A_COL, start_z],
        [A_COL, A_COL, stop_z],
        "z",
        A_COL * unit,
        "TE11",
        np.pi / 2.0,  # polarisation selon y, comme dans le modèle modal
        1,
    )

    start = [x_lines[8], y_lines[8], z_lines[8]]
    stop = [x_lines[-9], y_lines[-9], z_lines[-9]]
    nf2ff = FDTD.CreateNF2FFBox(
        "nf2ff", start, stop, directions=[1, 1, 1, 1, 0, 1], frequency=[frequency]
    )

    if not post_proc_only:
        FDTD.Run(str(sim_path), cleanup=True)

    port.CalcPort(str(sim_path), np.array([frequency]))
    s11_raw = port.uf_ref / port.uf_inc

    # Le plan de sonde stop_z est dans le guide d'alimentation, en amont du col z=0.
    # Gamma(col) = Gamma(stop) * exp(+2 i beta d), d = -stop_z.
    mode = CircularMode("TE", 1, 1, A_COL * unit, frequency)
    deembed_distance = -stop_z * unit
    s11_col = s11_raw * np.exp(2j * mode.beta * deembed_distance)

    theta = np.arange(0.0, 91.0, 2.0)
    phi = np.array([0.0, 90.0])
    far = nf2ff.CalcNF2FF(
        str(sim_path),
        frequency,
        theta,
        phi,
        center=[0.0, 0.0, LENGTH * unit],
        read_cached=post_proc_only,
    )
    Dmax = far.Dmax[0]
    Dlog = 10.0 * np.log10(Dmax)
    E_norm = far.E_norm[0]
    E_dB = 20.0 * np.log10(E_norm / np.max(E_norm)) + Dlog
    D_linear = 10.0 ** (E_dB / 10.0)
    hpbw = {
        str(int(angle)): float(
            np.degrees(half_power_beamwidth(np.radians(theta), D_linear[:, index])[0])
        )
        for index, angle in enumerate(phi)
    }
    aperture_area = np.pi * (B_APERTURE * unit) ** 2
    uniform_directivity = 4.0 * np.pi * aperture_area / (C0 / frequency) ** 2
    aperture_efficiency = Dmax / uniform_directivity

    result = {
        "status": "openEMS_completed",
        "solver": "openEMS",
        "frequency_hz": frequency,
        "nsec": nsec,
        "smooth_profile": bool(smooth),
        "resolution_mm": resolution,
        "wall_thickness_m": WALL_THICKNESS * unit,
        "baffle_radius_m": BAFFLE_RADIUS * unit,
        "port_stop_z_m": stop_z * unit,
        "deembed_distance_m": deembed_distance,
        "deembed_formula": "Gamma_col = Gamma_stop * exp(+2j*beta*d), d=-stop_z",
        "S11_raw": s11_raw,
        "S11_raw_dB": 20.0 * np.log10(abs(s11_raw)),
        "S11_raw_arg_deg": float(np.degrees(np.angle(s11_raw))),
        "Gamma_col": s11_col,
        "Gamma_col_dB": 20.0 * np.log10(abs(s11_col)),
        "Gamma_col_arg_deg": float(np.degrees(np.angle(s11_col))),
        "Dmax": Dmax,
        "Dmax_dBi": Dlog,
        "Prad": far.Prad[0],
        "aperture_efficiency": aperture_efficiency,
        "HPBW_deg": hpbw,
        "note": "Baffle fini et paroi d'épaisseur finie : les différences avec le modèle au baffle infini sont attendues.",
    }

    ensure_output_dir()
    write_json(OUTPUT_DIR / "horn_ns8_openems.json", result)
    np.savez(
        OUTPUT_DIR / "horn_ns8_openems.npz",
        S11_raw=s11_raw,
        Gamma_col=s11_col,
        theta=theta,
        phi=phi,
        E_norm=E_norm,
        E_dB=E_dB,
        Dmax=Dmax,
        Prad=far.Prad[0],
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", type=float, default=2.0, help="pas du maillage en mm")
    parser.add_argument("--frequency", type=float, default=30e9)
    parser.add_argument("--smooth", action="store_true", help="profil lissé au lieu de l'escalier Ns=8")
    parser.add_argument("--post-proc-only", action="store_true")
    args = parser.parse_args()
    result = run(
        resolution=args.resolution,
        frequency=args.frequency,
        smooth=args.smooth,
        post_proc_only=args.post_proc_only,
    )
    print(f"S11 brut = {result['S11_raw_dB']:.2f} dB, arg = {result['S11_raw_arg_deg']:.2f} deg")
    print(f"Gamma col = {result['Gamma_col_dB']:.2f} dB, arg = {result['Gamma_col_arg_deg']:.2f} deg")
    print(f"Dmax = {result['Dmax_dBi']:.3f} dBi ; eta_ap = {result['aperture_efficiency']:.4f}")
    print(f"HPBW = {result['HPBW_deg']}")


if __name__ == "__main__":
    main()
