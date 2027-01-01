"""Exécute le modèle MOM de ``src/`` sur le cornet Aboserwal PIER B 55.

Deux interprétations de la géométrie publiée sont conservées car la longueur
virtuelle L=8.2 in, le demi-angle de 17.5 deg et le diamètre d'ouverture de
5.36 in ne sont pas exactement cohérents entre eux.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.horn import solve_horn
from src.radiation import half_power_beamwidth, pattern_cuts
from src.regenerate_figures import summarize
from validation.io_utils import write_json

INCH = 0.0254
FREQUENCY = 10.3e9
SEMI_Flare = np.deg2rad(17.5)
FEED_RADIUS = 0.45 * INCH
PUBLISHED_APERTURE_RADIUS = 2.68 * INCH
PUBLISHED_VIRTUAL_LENGTH = 8.2 * INCH
GROUND_RADIUS = 6.1 * INCH
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "output"
DEFAULT_FS_KWARGS = {"nr": 600, "npsi": 128, "nth": 240, "nu": 400, "umax": 4.0}
QUICK_FS_KWARGS = {"nr": 240, "npsi": 64, "nth": 120, "nu": 160, "umax": 3.0}


@dataclass(frozen=True)
class GeometryCase:
    name: str
    feed_radius: float
    aperture_radius: float
    physical_length: float
    virtual_length: float
    note: str

    def as_dict(self):
        return {
            "name": self.name,
            "feed_radius_m": self.feed_radius,
            "aperture_radius_m": self.aperture_radius,
            "physical_length_m": self.physical_length,
            "virtual_length_m": self.virtual_length,
            "aperture_diameter_in": self.aperture_radius * 2.0 / INCH,
            "physical_length_in": self.physical_length / INCH,
            "virtual_length_in": self.virtual_length / INCH,
            "ground_radius_m": GROUND_RADIUS,
            "note": self.note,
        }


def geometry_cases():
    """Retourne les deux lectures possibles des dimensions publiées."""
    tangent = np.tan(SEMI_Flare)
    throat_offset = FEED_RADIUS / tangent
    aperture_priority_length = (
        PUBLISHED_APERTURE_RADIUS - FEED_RADIUS
    ) / tangent
    length_priority_aperture = PUBLISHED_VIRTUAL_LENGTH * tangent
    return {
        "aperture_priority": GeometryCase(
            name="aperture_priority",
            feed_radius=FEED_RADIUS,
            aperture_radius=PUBLISHED_APERTURE_RADIUS,
            physical_length=aperture_priority_length,
            virtual_length=PUBLISHED_APERTURE_RADIUS / tangent,
            note=(
                "Diamètre d’ouverture et angle respectés ; la longueur virtuelle "
                "calculée diffère de la valeur imprimée de 8.2 in."
            ),
        ),
        "length_priority": GeometryCase(
            name="length_priority",
            feed_radius=FEED_RADIUS,
            aperture_radius=length_priority_aperture,
            physical_length=PUBLISHED_VIRTUAL_LENGTH - throat_offset,
            virtual_length=PUBLISHED_VIRTUAL_LENGTH,
            note=(
                "Longueur virtuelle de 8.2 in et angle respectés ; le diamètre "
                "d’ouverture calculé diffère de la valeur imprimée de 5.36 in."
            ),
        ),
    }


def linear_profile(case):
    """Profil conique linéaire du col physique vers l’ouverture."""
    slope = (case.aperture_radius - case.feed_radius) / case.physical_length

    def profile(z):
        return case.feed_radius + slope * np.asarray(z, dtype=float)

    return profile


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def portable_path(path):
    """Chemin relatif au projet quand possible, pour des JSON reproductibles."""
    path = Path(path)
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def quadrature_tag(fs_kwargs):
    if fs_kwargs is None or fs_kwargs == DEFAULT_FS_KWARGS:
        return "default"
    if fs_kwargs == QUICK_FS_KWARGS:
        return "quick"
    payload = json.dumps(fs_kwargs, sort_keys=True).encode("utf-8")
    return "q" + hashlib.sha256(payload).hexdigest()[:8]


def _pattern(sol, ntheta=181):
    theta, D_E, D_H = pattern_cuts(sol, ntheta=ntheta)
    width_E, peak_E = half_power_beamwidth(theta, D_E)
    width_H, peak_H = half_power_beamwidth(theta, D_H)
    return theta, D_E, D_H, {
        "theta": theta,
        "D_E": D_E,
        "D_H": D_H,
        "HPBW_E_deg": float(np.degrees(width_E)),
        "HPBW_H_deg": float(np.degrees(width_H)),
        "peak_E_deg": float(np.degrees(peak_E)),
        "peak_H_deg": float(np.degrees(peak_H)),
    }


def run_case(case, nsec=8, nte=3, ntm=3, frequency=FREQUENCY, fs_kwargs=None, output_dir=DEFAULT_OUTPUT):
    """Exécute un cas géométrique et écrit ses résultats JSON/NPZ."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    effective_fs_kwargs = DEFAULT_FS_KWARGS if fs_kwargs is None else fs_kwargs
    qtag = quadrature_tag(fs_kwargs)
    profile = linear_profile(case)
    sol = solve_horn(
        frequency,
        case.feed_radius,
        case.aperture_radius,
        case.physical_length,
        nsec=nsec,
        nte=nte,
        ntm=ntm,
        fs_kwargs=effective_fs_kwargs,
        profile=profile,
    )
    result = summarize(sol, extended=False)
    theta, D_E, D_H, pattern = _pattern(sol)
    result["pattern"] = pattern
    tag = f"{case.name}_ns{nsec}_nte{nte}_ntm{ntm}_q{qtag}"
    result.update(
        {
            "status": "mom_completed",
            "solver": "src mode matching + MOM",
            "case": case.as_dict(),
            "frequency_hz": float(frequency),
            "nsec": int(nsec),
            "nte": int(nte),
            "ntm": int(ntm),
            "fs_kwargs": effective_fs_kwargs,
            "quadrature_tag": qtag,
            "radiation_boundary": "baffle PEC infini ; courants de paroi externe négligés",
            "provenance": {
                "src/horn.py": _sha256(PROJECT_DIR / "src/horn.py"),
                "src/free_space.py": _sha256(PROJECT_DIR / "src/free_space.py"),
                "src/radiation.py": _sha256(PROJECT_DIR / "src/radiation.py"),
                "src/junction.py": _sha256(PROJECT_DIR / "src/junction.py"),
                "src/modes.py": _sha256(PROJECT_DIR / "src/modes.py"),
                "src/constants.py": _sha256(PROJECT_DIR / "src/constants.py"),
                "src/regenerate_figures.py": _sha256(
                    PROJECT_DIR / "src/regenerate_figures.py"
                ),
                "validation_publi/aboserwal_pier.py": _sha256(
                    PROJECT_DIR / "validation_publi/aboserwal_pier.py"
                ),
            },
            "reference": {
                "citation": (
                    "N. A. Aboserwal, C. A. Balanis and C. R. Birtcher, "
                    "Impact of Finite Ground Plane Edge Diffractions on Radiation "
                    "Patterns of Aperture Antennas, Progress In Electromagnetics "
                    "Research B, vol. 55, pp. 1-21, 2013, "
                    "DOI 10.2528/PIERB13082702"
                ),
                "comparison_scope": "modèle à baffle infini ; mesures publiées à baffle fini à utiliser avec prudence",
            },
        }
    )
    json_path = output_dir / f"{tag}.json"
    npz_path = output_dir / f"{tag}.npz"
    write_json(json_path, result)
    np.savez(
        npz_path,
        Gamma=sol.Gamma,
        V=sol.V,
        D=result["D"],
        P_inc=sol.P_inc,
        P_ref=sol.P_ref,
        P_rad=sol.P_rad,
        pattern_theta=theta,
        pattern_E=D_E,
        pattern_H=D_H,
        S_in=sol.S_in,
        Y_in=sol.Y_in,
        Y_fs=sol.Y_fs,
    )
    result["json_path"] = portable_path(json_path)
    result["npz_path"] = portable_path(npz_path)
    write_json(json_path, result)
    return sol, result
