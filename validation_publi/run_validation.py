"""Pilote unique de la validation Aboserwal PIER B 55.

Sans option, le script réutilise les runs MOM présents, évalue les équations
PIER, puis régénère toutes les comparaisons et figures sans lancer de calcul
pleine onde. ``--run-mom`` recalcule explicitement le cas principal ; associé à
``--sweep``, il recalcule séquentiellement toute la série de convergence sans
mélanger les quadratures. Les figures stables destinées au rapport sont écrites dans
``validation_publi/figures`` ; les données intermédiaires restent dans
``validation_publi/output``.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.constants import c
from src.radiation import half_power_beamwidth
from validation.io_utils import read_json, write_json
from validation_publi.aboserwal_pier import (
    DEFAULT_OUTPUT,
    FREQUENCY,
    QUICK_FS_KWARGS,
    geometry_cases,
    portable_path,
    quadrature_tag,
    run_case,
)
from validation_publi.pier_reference import evaluate_case

DEFAULT_FIGURES = Path(__file__).resolve().parent / "figures"
MODAL_COLOR = "#1764ab"
REFERENCE_COLOR = "#d55e00"
CASE_LABELS = {
    "aperture_priority": "Priorité au diamètre d’ouverture",
    "length_priority": "Priorité à la longueur virtuelle",
}
CITATION = (
    "N. A. Aboserwal, C. A. Balanis and C. R. Birtcher, "
    "Impact of Finite Ground Plane Edge Diffractions on Radiation Patterns "
    "of Aperture Antennas, Progress In Electromagnetics Research B, "
    "vol. 55, pp. 1-21, 2013, DOI 10.2528/PIERB13082702"
)
LIMITS = [
    "La référence quantitative est une évaluation des équations PIER (1)-(4), pas une mesure.",
    "src/ suppose un baffle PEC infini ; les mesures PIER utilisent un baffle fini de 12,2 in.",
    "PIER B 55 ne publie pas de S11 de référence et Gamma n'est pas complètement convergé.",
    "Aucune métrique quantitative n'est extraite des courbes mesurées occultées par HFSS.",
    "Dmax est limité aux deux coupes avant, varphi=0,90 deg et vartheta=0..90 deg.",
]

# (Ns, NTE, NTM, quadrature). Les séries quick et default sont volontairement
# distinctes. Cette liste réutilise les runs existants et permet de les
# régénérer avec --sweep --run-mom, dans l'ordre et sans calcul parallèle.
SWEEP_RUNS = (
    (2, 3, 3, "quick"),
    (8, 3, 3, "quick"),
    (16, 3, 3, "quick"),
    (32, 3, 3, "quick"),
    (64, 3, 3, "quick"),
    (128, 3, 3, "quick"),
    (256, 3, 3, "quick"),
    (64, 1, 1, "quick"),
    (64, 2, 2, "quick"),
    (64, 6, 6, "quick"),
    (64, 12, 12, "quick"),
    (64, 24, 24, "quick"),
    (64, 6, 0, "quick"),
    (64, 12, 0, "quick"),
    (64, 12, 12, "default"),
    (128, 12, 12, "default"),
    (256, 12, 12, "default"),
    (64, 24, 24, "default"),
)


def _selected_cases(name):
    cases = geometry_cases()
    return list(cases.values()) if name == "both" else [cases[name]]


def _stem(case, nsec, nte, ntm, qtag):
    return f"{case.name}_ns{nsec}_nte{nte}_ntm{ntm}_q{qtag}"


def _paths(case, nsec, nte, ntm, qtag, output_dir):
    stem = _stem(case, nsec, nte, ntm, qtag)
    return output_dir / f"{stem}.json", output_dir / f"{stem}.npz"


def _normalized_db(values):
    values = np.asarray(values, dtype=float).reshape(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10.0 * np.log10(values / np.max(values))


def _gamma_complex(result):
    value = result.get("Gamma", result.get("Gamma_col"))
    if value is None:
        raise KeyError("Gamma absent du résultat MOM")
    return complex(*value) if isinstance(value, list) else complex(value)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _region_metrics(theta, difference):
    theta = np.asarray(theta, dtype=float)
    difference = np.asarray(difference, dtype=float)
    regions = {
        "all_0_90": np.ones(len(theta), dtype=bool),
        "main_0_30": theta <= 30.0,
        "outer_30_90": theta > 30.0,
    }
    result = {}
    for name, mask in regions.items():
        values = difference[mask]
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        indices = np.flatnonzero(mask)[finite]
        local = np.abs(values[finite])
        worst = int(np.argmax(local))
        result[name] = {
            "rmse_db": float(np.sqrt(np.mean(values[finite] ** 2))),
            "max_abs_db": float(local[worst]),
            "max_abs_theta_deg": float(theta[indices[worst]]),
        }
    return result


def _check_case_geometry(src, reference, case):
    for result, label in ((src, "MOM"), (reference, "référence")):
        if result.get("case", {}).get("name") != case.name:
            raise ValueError(f"géométrie {label} incohérente pour {case.name}")
        for key, attribute in (
            ("feed_radius_m", "feed_radius"),
            ("aperture_radius_m", "aperture_radius"),
            ("physical_length_m", "physical_length"),
            ("virtual_length_m", "virtual_length"),
        ):
            if not math.isclose(
                float(result["case"][key]),
                float(getattr(case, attribute)),
                rel_tol=1e-10,
                abs_tol=1e-12,
            ):
                raise ValueError(f"{key} {label} incohérent pour {case.name}")


def compare_case(case, nsec=64, nte=12, ntm=12, qtag="default", output_dir=DEFAULT_OUTPUT):
    """Compare un run MOM aux équations PIER et retourne données et métriques."""
    output_dir = Path(output_dir)
    src_json, src_npz = _paths(case, nsec, nte, ntm, qtag, output_dir)
    reference_json = output_dir / f"reference_{case.name}.json"
    reference_npz = output_dir / f"reference_{case.name}.npz"
    for path in (src_json, src_npz, reference_json, reference_npz):
        if not path.exists():
            raise FileNotFoundError(path)

    src = read_json(src_json)
    reference = read_json(reference_json)
    if src.get("status") != "mom_completed":
        raise ValueError(f"run MOM incomplet : {src_json}")
    if reference.get("status") != "published_equations_evaluated":
        raise ValueError(f"référence PIER incomplète : {reference_json}")
    for key, expected in (("nsec", nsec), ("nte", nte), ("ntm", ntm)):
        if int(src[key]) != int(expected):
            raise ValueError(f"{key} incohérent dans {src_json}")
    if src.get("quadrature_tag", quadrature_tag(src.get("fs_kwargs"))) != qtag:
        raise ValueError(f"étiquette de quadrature incohérente dans {src_json}")
    if not math.isclose(
        float(src["frequency_hz"]),
        float(reference["frequency_hz"]),
        rel_tol=1e-12,
        abs_tol=1e-6,
    ):
        raise ValueError("fréquences MOM et PIER différentes")
    _check_case_geometry(src, reference, case)

    with np.load(src_npz) as data:
        src_theta = np.degrees(data["pattern_theta"])
        src_directivity = {
            "E": np.asarray(data["pattern_E"], dtype=float).reshape(-1),
            "H": np.asarray(data["pattern_H"], dtype=float).reshape(-1),
        }
    with np.load(reference_npz) as data:
        reference_theta = np.degrees(data["theta"])
        reference_directivity = {
            "E": np.asarray(data["E_plane_directivity"], dtype=float).reshape(-1),
            "H": np.asarray(data["H_plane_directivity"], dtype=float).reshape(-1),
        }

    comparison = {
        "status": "src_vs_published_equations",
        "case": case.as_dict(),
        "citation": CITATION,
        "src_run": {
            "json_path": portable_path(src_json),
            "npz_path": portable_path(src_npz),
            "json_sha256": _sha256(src_json),
            "npz_sha256": _sha256(src_npz),
            "nsec": int(nsec),
            "nte": int(nte),
            "ntm": int(ntm),
            "quadrature_tag": qtag,
            "model_sha256": src.get("provenance", {}).get("src/horn.py"),
        },
        "reference_run": {
            "json_path": portable_path(reference_json),
            "npz_path": portable_path(reference_npz),
            "json_sha256": _sha256(reference_json),
            "npz_sha256": _sha256(reference_npz),
            "model": reference["model"],
            "quadrature_radial_points": int(reference["quadrature_radial_points"]),
        },
        "directivity": {
            "src_axis_dBi": float(src["D_dBi"]),
            "reference_axis_dBi": float(reference["directivity"]["D_dBi"]),
            "axis_difference_dB": float(src["D_dBi"] - reference["directivity"]["D_dBi"]),
            "src_max_dBi": float(
                10.0 * np.log10(max(np.max(values) for values in src_directivity.values()))
            ),
            "reference_max_dBi": float(
                10.0 * np.log10(max(np.max(values) for values in reference_directivity.values()))
            ),
            "reference_integrated_max_dBi": float(reference["directivity"]["Dmax_dBi"]),
        },
        "patterns": {},
        "limits": LIMITS,
    }
    comparison["directivity"]["max_difference_dB"] = float(
        comparison["directivity"]["src_max_dBi"]
        - comparison["directivity"]["reference_max_dBi"]
    )

    wavelength = c / float(src["frequency_hz"])
    aperture_area = np.pi * case.aperture_radius**2
    uniform_directivity = 4.0 * np.pi * aperture_area / wavelength**2
    reference_eta = float(reference["directivity"]["D_linear"]) / uniform_directivity
    comparison["aperture_efficiency"] = {
        "src": float(src["eta_ap"]),
        "reference_equations": reference_eta,
        "difference": float(src["eta_ap"]) - reference_eta,
    }
    gamma = _gamma_complex(src)
    comparison["Gamma"] = {
        "src_dB": float(src["Gamma_dB"]),
        "src_arg_deg": float(src["Gamma_arg_deg"]),
        "src_reflected_power_percent": float(100.0 * abs(gamma) ** 2),
        "reference": "non publié dans PIER B 55",
    }

    figure_data = {"theta": src_theta, "planes": {}}
    for plane in ("E", "H"):
        src_values = src_directivity[plane]
        reference_values = reference_directivity[plane]
        src_db = _normalized_db(src_values)
        reference_db = _normalized_db(reference_values)
        reference_interpolated = np.interp(src_theta, reference_theta, reference_db)
        difference = src_db - reference_interpolated
        src_width, src_peak = half_power_beamwidth(np.radians(src_theta), src_values)
        reference_width, reference_peak = half_power_beamwidth(
            np.radians(reference_theta), reference_values
        )
        comparison["patterns"][plane] = {
            "src_HPBW_deg": float(np.degrees(src_width)),
            "reference_HPBW_deg": float(np.degrees(reference_width)),
            "HPBW_difference_deg": float(np.degrees(src_width - reference_width)),
            "src_peak_deg": float(np.degrees(src_peak)),
            "reference_peak_deg": float(np.degrees(reference_peak)),
            "regions": _region_metrics(src_theta, difference),
        }
        with np.errstate(divide="ignore", invalid="ignore"):
            src_absolute = 10.0 * np.log10(src_values)
            reference_absolute = 10.0 * np.log10(reference_values)
        figure_data["planes"][plane] = {
            "src_db": src_db,
            "reference_db": reference_interpolated,
            "src_absolute_db": src_absolute,
            "reference_absolute_db": np.interp(
                src_theta, reference_theta, reference_absolute
            ),
        }
    return comparison, figure_data


def _save_figure(fig, stem, figures_dir):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf = figures_dir / f"{stem}.pdf"
    png = figures_dir / f"{stem}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=180, bbox_inches="tight")
    return pdf, png


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_geometry(cases, figures_dir=DEFAULT_FIGURES):
    """Trace les deux profils et leur sommet virtuel, sans baffle fini implicite."""
    plt = _pyplot()
    fig, axes = plt.subplots(len(cases), 1, figsize=(11, 7.2), squeeze=False)
    for ax, case in zip(axes[:, 0], cases):
        slope = case.aperture_radius / case.virtual_length
        throat_offset = case.feed_radius / slope
        z_virtual = np.linspace(-throat_offset, 0.0, 80)
        z_physical = np.linspace(0.0, case.physical_length, 160)
        ax.plot(
            1e3 * z_physical,
            1e3 * (case.feed_radius + slope * z_physical),
            color=MODAL_COLOR,
            lw=2.2,
            label="Paroi physique",
        )
        ax.plot(
            1e3 * z_virtual,
            1e3 * (case.feed_radius + slope * z_virtual),
            "--",
            color=REFERENCE_COLOR,
            lw=1.5,
            label="Prolongement vers le sommet virtuel",
        )
        ax.scatter(
            [0.0, 1e3 * case.physical_length, -1e3 * throat_offset],
            [1e3 * case.feed_radius, 1e3 * case.aperture_radius, 0.0],
            color="black",
            s=18,
            zorder=3,
        )
        ax.annotate("col", (0.0, 1e3 * case.feed_radius), xytext=(4, 8), textcoords="offset points")
        ax.annotate(
            "ouverture",
            (1e3 * case.physical_length, 1e3 * case.aperture_radius),
            xytext=(-58, 8),
            textcoords="offset points",
        )
        ax.annotate("sommet virtuel", (-1e3 * throat_offset, 0.0), xytext=(4, 8), textcoords="offset points")
        ax.set_title(
            f"{CASE_LABELS[case.name]} — $L_p$={1e3 * case.physical_length:.3f} mm, "
            f"$L_v$={1e3 * case.virtual_length:.3f} mm, "
            f"$b$={1e3 * case.aperture_radius:.3f} mm"
        )
        ax.set_ylabel("Rayon $r$ (mm)")
        ax.set_xlim(-45, 195)
        ax.set_ylim(-5, 82)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
    axes[-1, 0].set_xlabel("Position axiale $z$ (mm), origine au col physique")
    fig.suptitle("Cornet Aboserwal à 10,3 GHz — deux lectures des dimensions publiées")
    fig.text(
        0.01,
        0.005,
        "Demi-angle 17,5°, rayon de col 11,43 mm. Le baffle PEC infini du modèle n'est pas représenté.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    return _save_figure(fig, "pier_geometry", figures_dir)


def plot_directivity(comparisons, figures_dir=DEFAULT_FIGURES):
    plt = _pyplot()
    fig, axes = plt.subplots(len(comparisons), 2, figsize=(13, 4.3 * len(comparisons)), squeeze=False)
    for row, (comparison, data) in enumerate(comparisons):
        case_name = comparison["case"]["name"]
        for column, plane in enumerate(("E", "H")):
            ax = axes[row, column]
            values = data["planes"][plane]
            theta = data["theta"]
            ax.plot(theta, values["src_absolute_db"], color=MODAL_COLOR, lw=2.0, label="src/ MOM")
            ax.plot(
                theta,
                values["reference_absolute_db"],
                "--",
                color=REFERENCE_COLOR,
                lw=1.8,
                label="Équations PIER",
            )
            directivity = comparison["directivity"]
            ax.set_title(f"{CASE_LABELS[case_name]} — plan {plane}")
            ax.text(
                0.03,
                0.04,
                f"$D_{{axe}}$ src = {directivity['src_axis_dBi']:.3f} dBi\n"
                f"$D_{{axe}}$ PIER = {directivity['reference_axis_dBi']:.3f} dBi\n"
                f"$\\Delta D$ = {directivity['axis_difference_dB']:+.3f} dB",
                transform=ax.transAxes,
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
            )
            ax.set_xlim(0, 90)
            ax.set_ylim(-40, 25)
            ax.set_xticks(np.arange(0, 91, 15))
            ax.set_ylabel("Directivité (dBi)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc="upper right")
            if row == len(comparisons) - 1:
                ax.set_xlabel(r"$\vartheta$ (degrés)")
    fig.suptitle("Directivité absolue à 10,3 GHz — src/ MOM contre équations PIER")
    fig.text(
        0.01,
        0.005,
        "Plans E ($\\varphi=90^\\circ$) et H ($\\varphi=0^\\circ$). Référence analytique, pas mesures ; baffle PEC infini.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    return _save_figure(fig, "pier_directivity", figures_dir)


def plot_patterns(comparisons, figures_dir=DEFAULT_FIGURES):
    plt = _pyplot()
    fig, axes = plt.subplots(len(comparisons), 2, figsize=(13, 4.3 * len(comparisons)), squeeze=False)
    for row, (comparison, data) in enumerate(comparisons):
        case_name = comparison["case"]["name"]
        for column, plane in enumerate(("E", "H")):
            ax = axes[row, column]
            values = data["planes"][plane]
            metrics = comparison["patterns"][plane]
            theta = data["theta"]
            ax.plot(theta, values["src_db"], color=MODAL_COLOR, lw=2.0, label="src/ MOM")
            ax.plot(theta, values["reference_db"], "--", color=REFERENCE_COLOR, lw=1.8, label="Équations PIER")
            ax.axhline(-3.0, color="0.35", ls=":", lw=1.2)
            regions = metrics["regions"]
            ax.text(
                0.03,
                0.04,
                f"HPBW src/PIER = {metrics['src_HPBW_deg']:.2f}° / {metrics['reference_HPBW_deg']:.2f}°\n"
                f"RMSE 0–30° = {regions['main_0_30']['rmse_db']:.3f} dB\n"
                f"RMSE 0–90° = {regions['all_0_90']['rmse_db']:.3f} dB",
                transform=ax.transAxes,
                fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "0.8", "alpha": 0.9},
            )
            ax.set_title(f"{CASE_LABELS[case_name]} — plan {plane}")
            ax.set_xlim(0, 90)
            ax.set_ylim(-40, 5)
            ax.set_xticks(np.arange(0, 91, 15))
            ax.set_ylabel("Directivité normalisée (dB)")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc="upper right")
            if row == len(comparisons) - 1:
                ax.set_xlabel(r"$\vartheta$ (degrés)")
    fig.suptitle("Diagrammes normalisés et largeurs à mi-puissance")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return _save_figure(fig, "pier_patterns", figures_dir)


def _infer_qtag(result):
    if result.get("quadrature_tag"):
        return result["quadrature_tag"]
    fs_kwargs = result.get("fs_kwargs")
    if isinstance(fs_kwargs, dict):
        return quadrature_tag(fs_kwargs)
    return "unspecified"


def load_rows(output_dir=DEFAULT_OUTPUT):
    """Charge les paires JSON/NPZ MOM sans fusionner les quadratures."""
    rows = []
    for path in sorted(Path(output_dir).glob("*.json")):
        result = read_json(path)
        if result.get("status") != "mom_completed" or "case" not in result:
            continue
        npz_path = path.with_suffix(".npz")
        if not npz_path.exists():
            raise FileNotFoundError(f"NPZ associé manquant : {npz_path}")
        pattern = result["pattern"]
        rows.append(
            {
                "case": result["case"]["name"],
                "quadrature_tag": _infer_qtag(result),
                "nsec": int(result["nsec"]),
                "nte": int(result["nte"]),
                "ntm": int(result["ntm"]),
                "total_modes": int(result["nte"] + result["ntm"]),
                "frequency_hz": float(result["frequency_hz"]),
                "Gamma_dB": float(result["Gamma_dB"]),
                "Gamma_arg_deg": float(result["Gamma_arg_deg"]),
                "D_dBi": float(result["D_dBi"]),
                "eta_ap": float(result["eta_ap"]),
                "HPBW_E_deg": float(pattern["HPBW_E_deg"]),
                "HPBW_H_deg": float(pattern["HPBW_H_deg"]),
                "condition": float(result["condition"]),
                "power_error": float(result["power_error"]),
                "min_eig_ReYfs": float(result["min_eig_ReYfs"]),
                "json_path": portable_path(path),
                "npz_path": portable_path(npz_path),
                "model_sha256": result.get("provenance", {}).get("src/horn.py"),
            }
        )
    return rows


def _delta(coarse, fine):
    return {
        "coarse_nsec": coarse["nsec"],
        "fine_nsec": fine["nsec"],
        "coarse_nte": coarse["nte"],
        "coarse_ntm": coarse["ntm"],
        "fine_nte": fine["nte"],
        "fine_ntm": fine["ntm"],
        "coarse_total_modes": coarse["total_modes"],
        "fine_total_modes": fine["total_modes"],
        "Gamma_dB_change": fine["Gamma_dB"] - coarse["Gamma_dB"],
        "D_dBi_change": fine["D_dBi"] - coarse["D_dBi"],
        "eta_ap_change": fine["eta_ap"] - coarse["eta_ap"],
        "HPBW_E_change_deg": fine["HPBW_E_deg"] - coarse["HPBW_E_deg"],
        "HPBW_H_change_deg": fine["HPBW_H_deg"] - coarse["HPBW_H_deg"],
    }


def _mode_family(row):
    if row["ntm"] == 0:
        return "TE_only"
    if row["nte"] == row["ntm"]:
        return "balanced_TE_TM"
    return None


def build_report(rows):
    """Construit les deltas sans mélanger sections, modes ou quadratures."""
    section_comparisons = []
    mode_comparisons = []
    series = {}
    for row in rows:
        key = (row["case"], row["quadrature_tag"], row["nte"], row["ntm"])
        series.setdefault(key, []).append(row)
    for (case, qtag, nte, ntm), group in sorted(series.items()):
        group.sort(key=lambda row: row["nsec"])
        for coarse, fine in zip(group[:-1], group[1:]):
            section_comparisons.append(
                {"case": case, "quadrature_tag": qtag, "nte": nte, "ntm": ntm, **_delta(coarse, fine)}
            )

    series = {}
    for row in rows:
        family = _mode_family(row)
        if family is None:
            continue
        key = (row["case"], row["quadrature_tag"], row["nsec"], family)
        series.setdefault(key, []).append(row)
    for (case, qtag, nsec, family), group in sorted(series.items()):
        group.sort(key=lambda row: row["total_modes"])
        for coarse, fine in zip(group[:-1], group[1:]):
            mode_comparisons.append(
                {
                    "case": case,
                    "quadrature_tag": qtag,
                    "nsec": nsec,
                    "family": family,
                    **_delta(coarse, fine),
                }
            )

    ordered = sorted(
        rows,
        key=lambda row: (row["case"], row["quadrature_tag"], row["nsec"], row["nte"], row["ntm"]),
    )
    return {
        "status": "convergence_report",
        "certification": "not_assessed",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "reference": CITATION,
        "radiation_boundary": "baffle PEC infini ; courants de paroi externe négligés",
        "rows": ordered,
        "section_comparisons": section_comparisons,
        "mode_comparisons": mode_comparisons,
        "note": "Variations numériques seulement ; ni convergence certifiée de Gamma ni validation expérimentale.",
    }


def write_csv(rows, path):
    fields = [
        "case", "quadrature_tag", "nsec", "nte", "ntm", "total_modes",
        "frequency_hz", "Gamma_dB", "Gamma_arg_deg", "D_dBi", "eta_ap",
        "HPBW_E_deg", "HPBW_H_deg", "condition", "power_error",
        "min_eig_ReYfs", "json_path", "npz_path", "model_sha256",
    ]
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_convergence(rows, comparisons, figures_dir=DEFAULT_FIGURES):
    """Trace les balayages en Ns ; les points modaux isolés ne sont pas reliés."""
    plt = _pyplot()
    cases = sorted({row["case"] for row in rows})
    families = sorted({(row["nte"], row["ntm"]) for row in rows})
    colors = {
        family: plt.cm.viridis(index / max(1, len(families) - 1))
        for index, family in enumerate(families)
    }
    styles = {"default": "-", "quick": "--", "unspecified": ":"}
    fig, axes = plt.subplots(len(cases), 2, figsize=(13, 4.5 * len(cases)), squeeze=False)
    reference_d = {
        comparison["case"]["name"]: comparison["directivity"]["reference_axis_dBi"]
        for comparison, _ in comparisons
    }
    for row_index, case in enumerate(cases):
        case_rows = [row for row in rows if row["case"] == case]
        groups = {}
        for row in case_rows:
            key = (row["quadrature_tag"], row["nte"], row["ntm"])
            groups.setdefault(key, []).append(row)
        for (qtag, nte, ntm), group in sorted(groups.items()):
            group.sort(key=lambda row: row["nsec"])
            if len(group) < 2 and qtag != "default":
                continue
            for column, metric in enumerate(("D_dBi", "Gamma_dB")):
                ax = axes[row_index, column]
                ax.plot(
                    [row["nsec"] for row in group],
                    [row[metric] for row in group],
                    styles.get(qtag, ":"),
                    marker="o",
                    ms=4,
                    color=colors[(nte, ntm)],
                    label=f"{qtag}, TE/TM={nte}/{ntm}",
                )
        for column, metric in enumerate(("D_dBi", "Gamma_dB")):
            ax = axes[row_index, column]
            if metric == "D_dBi" and case in reference_d:
                ax.axhline(reference_d[case], color=REFERENCE_COLOR, ls="-.", lw=1.4, label="Équations PIER")
            ax.set_xscale("log", base=2)
            ax.set_xticks([2, 8, 32, 64, 128, 256])
            ax.set_xticklabels(["2", "8", "32", "64", "128", "256"])
            ax.set_xlabel("Nombre de sections $N_s$")
            ax.set_ylabel("Directivité (dBi)" if metric == "D_dBi" else "$|\\Gamma|$ (dB)")
            ax.set_title(f"{CASE_LABELS[case]} — {'directivité' if metric == 'D_dBi' else 'réflexion'}")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(fontsize=8)
    fig.suptitle("Convergence numérique — séries de quadrature et troncatures distinctes")
    fig.text(
        0.01,
        0.005,
        "Les points isolés ne sont pas reliés. La stabilisation de D ne certifie pas la convergence de Gamma.",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    return _save_figure(fig, "pier_convergence", figures_dir)


def _summary_row(comparison):
    directivity = comparison["directivity"]
    efficiency = comparison["aperture_efficiency"]
    gamma = comparison["Gamma"]
    row = {
        "case": comparison["case"]["name"],
        "nsec": comparison["src_run"]["nsec"],
        "nte": comparison["src_run"]["nte"],
        "ntm": comparison["src_run"]["ntm"],
        "quadrature_tag": comparison["src_run"]["quadrature_tag"],
        "D_src_dBi": directivity["src_axis_dBi"],
        "D_PIER_dBi": directivity["reference_axis_dBi"],
        "delta_D_dB": directivity["axis_difference_dB"],
        "eta_src": efficiency["src"],
        "eta_PIER": efficiency["reference_equations"],
        "Gamma_dB": gamma["src_dB"],
        "reflected_power_percent": gamma["src_reflected_power_percent"],
    }
    for plane in ("E", "H"):
        metrics = comparison["patterns"][plane]
        row[f"HPBW_{plane}_src_deg"] = metrics["src_HPBW_deg"]
        row[f"HPBW_{plane}_PIER_deg"] = metrics["reference_HPBW_deg"]
        row[f"RMSE_{plane}_0_30_dB"] = metrics["regions"]["main_0_30"]["rmse_db"]
        row[f"RMSE_{plane}_0_90_dB"] = metrics["regions"]["all_0_90"]["rmse_db"]
    return row


def write_summary(comparisons, rows, figure_paths, output_dir):
    output_dir = Path(output_dir)
    summary_rows = [_summary_row(comparison) for comparison, _ in comparisons]
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    summary = {
        "status": "validation_comparisons_completed",
        "citation": CITATION,
        "comparisons": [comparison for comparison, _ in comparisons],
        "convergence_run_count": len(rows),
        "figures": {stem: [portable_path(path) for path in paths] for stem, paths in figure_paths.items()},
        "limits": LIMITS,
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("both", "aperture_priority", "length_priority"), default="both")
    parser.add_argument("--nsec", type=int, default=64)
    parser.add_argument("--nte", type=int, default=12)
    parser.add_argument("--ntm", type=int, default=12)
    parser.add_argument("--qtag", choices=("default", "quick"), default="default")
    parser.add_argument("--frequency", type=float, default=FREQUENCY)
    parser.add_argument("--nr", type=int, default=256, help="points radiaux pour les équations PIER")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--run-mom", action="store_true", help="recalcule explicitement les runs sélectionnés")
    parser.add_argument("--sweep", action="store_true", help="avec --run-mom, recalcule aussi toute la série prédéfinie")
    args = parser.parse_args(argv)
    if args.nsec < 1 or args.nte < 1 or args.ntm < 0 or args.nr < 1:
        parser.error("nsec, nte et nr doivent être >= 1 ; ntm >= 0")

    args.output.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)
    cases = _selected_cases(args.case)
    primary = (args.nsec, args.nte, args.ntm, args.qtag)
    selected_runs = [primary]
    if args.sweep:
        selected_runs.extend(run for run in SWEEP_RUNS if run != primary)

    # Aucun solveur n'est exécuté lors de la réutilisation des résultats.
    # Les recalculs explicites restent séquentiels : un seul MOM actif à la fois.
    for case in cases:
        if not args.run_mom:
            for path in _paths(case, *primary, args.output):
                if not path.exists():
                    raise FileNotFoundError(
                        f"{path} est absent ; utiliser --run-mom pour calculer le cas principal"
                    )
            continue
        for nsec, nte, ntm, qtag in selected_runs:
            print(f"MOM : {case.name}, Ns={nsec}, TE/TM={nte}/{ntm}, q={qtag}", flush=True)
            sol, result = run_case(
                case,
                nsec=nsec,
                nte=nte,
                ntm=ntm,
                frequency=args.frequency,
                fs_kwargs=QUICK_FS_KWARGS if qtag == "quick" else None,
                output_dir=args.output,
            )
            print(
                f"  D={result['D_dBi']:.4f} dBi, Gamma={result['Gamma_dB']:.4f} dB",
                flush=True,
            )
            del sol, result
            gc.collect()

    comparisons = []
    for case in cases:
        reference = evaluate_case(case, args.frequency, args.output, args.nr)
        print(f"PIER : {case.name}, D={reference['directivity']['D_dBi']:.4f} dBi")
        comparison, data = compare_case(
            case, args.nsec, args.nte, args.ntm, args.qtag, args.output
        )
        stem = _stem(case, args.nsec, args.nte, args.ntm, args.qtag)
        write_json(args.output / f"comparison_{stem}.json", comparison)
        comparisons.append((comparison, data))
        print(
            f"  ΔD={comparison['directivity']['axis_difference_dB']:+.4f} dB ; "
            f"HPBW E/H={comparison['patterns']['E']['src_HPBW_deg']:.3f}/"
            f"{comparison['patterns']['H']['src_HPBW_deg']:.3f} deg"
        )

    figure_paths = {
        "geometry": plot_geometry(cases, args.figures),
        "directivity": plot_directivity(comparisons, args.figures),
        "patterns": plot_patterns(comparisons, args.figures),
    }
    rows = load_rows(args.output)
    convergence = build_report(rows)
    write_json(args.output / "convergence.json", convergence)
    write_csv(convergence["rows"], args.output / "convergence.csv")
    figure_paths["convergence"] = plot_convergence(rows, comparisons, args.figures)
    summary = write_summary(comparisons, rows, figure_paths, args.output)

    print(f"Runs de convergence analysés : {len(rows)}")
    for name, paths in figure_paths.items():
        print(f"Figure {name} : {paths[0]}")
    print(f"Synthèse : {args.output / 'summary.json'}")
    print(f"Comparaisons : {len(summary['comparisons'])} ; limites : {len(LIMITS)}")
    return summary


if __name__ == "__main__":
    main()
