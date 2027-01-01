"""Évaluation indépendante des équations (1)–(4) de Aboserwal PIER B 55.

Modèle publié : ouverture TE11 avec phase sphérique, montée sur un plan PEC
infini. Ce module ne réutilise pas les fonctions de rayonnement de
``src/`` afin de fournir un témoin indépendant.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.special import jv

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.constants import c, eta0, gauss_legendre
from validation.io_utils import write_json
from validation_publi.aboserwal_pier import (
    DEFAULT_OUTPUT,
    FREQUENCY,
    geometry_cases,
    portable_path,
)

CHI11_PUBLISHED = 1.8412


def spherical_delta(rho, virtual_length):
    """Différence de chemin sphérique ``sqrt(L²+rho²)-L`` (éq. 2.1 thèse)."""
    rho = np.asarray(rho, dtype=float)
    return np.sqrt(virtual_length**2 + rho**2) - virtual_length


def aperture_integrals(theta, aperture_radius, virtual_length, frequency, nr=512):
    """Intégrales L_theta et L_phi des équations (3) et (4)."""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    k0 = 2.0 * np.pi * frequency / c
    k_rho = CHI11_PUBLISHED / aperture_radius
    rho, weights = gauss_legendre(0.0, aperture_radius, nr)
    phase = np.exp(-1j * k0 * spherical_delta(rho, virtual_length))
    J0_rho = jv(0, k_rho * rho)
    J2_rho = jv(2, k_rho * rho)
    output = []
    for angle in theta:
        # Le mode utilise k_rho*rho ; la transformée spatiale utilise k0*rho*sin(theta).
        argument = k0 * rho * np.sin(angle)
        common = rho * phase * weights
        L_theta = np.sum(
            common
            * (
                J0_rho * jv(0, argument)
                - J2_rho * jv(2, argument)
            )
        )
        L_phi = np.sum(
            common
            * (
                J0_rho * jv(0, argument)
                + J2_rho * jv(2, argument)
            )
        )
        output.append((L_theta, L_phi))
    return np.asarray(output, dtype=complex)


def far_field_components(theta, phi, case, frequency=FREQUENCY, nr=512):
    """Composantes E_theta et E_phi à ``r=1`` ; ``phi`` est en degrés."""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    phi_rad = np.deg2rad(np.atleast_1d(np.asarray(phi, dtype=float)))
    k0 = 2.0 * np.pi * frequency / c
    integrals = aperture_integrals(
        theta,
        case.aperture_radius,
        case.virtual_length,
        frequency,
        nr=nr,
    )
    L_theta = integrals[:, 0][:, None]
    L_phi = integrals[:, 1][:, None]
    phase = 1j * k0 / (2.0 * np.pi)
    E_theta = phase * np.sin(phi_rad)[None, :] * L_theta
    E_phi = (
        phase
        * np.cos(theta)[:, None]
        * np.cos(phi_rad)[None, :]
        * L_phi
    )
    return E_theta, E_phi


def pattern(case, theta, phi=(0.0, 90.0), frequency=FREQUENCY, nr=512):
    """Diagrammes normalisés au maximum pour les deux plans principaux."""
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    E_theta, E_phi = far_field_components(theta, phi, case, frequency, nr)
    power = np.abs(E_theta) ** 2 + np.abs(E_phi) ** 2
    maximum = np.max(power)
    if not np.isfinite(maximum) or maximum <= 0.0:
        raise ValueError("diagramme de référence invalide")
    return {
        "theta": theta,
        "phi": phi,
        "E_theta": E_theta,
        "E_phi": E_phi,
        "power": power,
        "normalized_db": 10.0 * np.log10(power / maximum),
    }


def directivity(case, frequency=FREQUENCY, ntheta=181, nphi=360, nr=512):
    """Directivité par intégration de la puissance dans le demi-espace avant."""
    theta, w_theta = gauss_legendre(0.0, 0.5 * np.pi, ntheta)
    phi = np.degrees(2.0 * np.pi * (np.arange(nphi) + 0.5) / nphi)
    E_theta, E_phi = far_field_components(theta, phi, case, frequency, nr)
    power_density = 0.5 * (np.abs(E_theta) ** 2 + np.abs(E_phi) ** 2) / eta0
    radiated_power = np.sum(
        power_density * np.sin(theta)[:, None] * w_theta[:, None]
    ) * (2.0 * np.pi / nphi)
    # Les nœuds de Gauss--Legendre ne contiennent pas theta=0. Évalue donc
    # l'axe explicitement au lieu d'assimiler le nœud le plus proche à l'axe.
    axis_E_theta, axis_E_phi = far_field_components(
        [0.0], phi, case, frequency, nr
    )
    axis_power_density = 0.5 * (
        np.abs(axis_E_theta) ** 2 + np.abs(axis_E_phi) ** 2
    ) / eta0
    axis_max_density = float(np.max(axis_power_density))
    global_max_density = max(float(np.max(power_density)), axis_max_density)
    if radiated_power <= 0.0 or axis_max_density <= 0.0 or global_max_density <= 0.0:
        raise ValueError("intégration de directivité invalide")
    directivity_axis = 4.0 * np.pi * axis_max_density / radiated_power
    directivity_max = 4.0 * np.pi * global_max_density / radiated_power
    return {
        "D_linear": float(directivity_axis),
        "D_dBi": float(10.0 * np.log10(directivity_axis)),
        "Dmax_linear": float(directivity_max),
        "Dmax_dBi": float(10.0 * np.log10(directivity_max)),
        "P_rad_normalized": float(radiated_power),
        "Umax_normalized": global_max_density,
    }


def evaluate_case(case, frequency=FREQUENCY, output_dir=DEFAULT_OUTPUT, nr=256):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    theta = np.linspace(0.0, 0.5 * np.pi, 181)
    patterns = {
        "E": pattern(case, theta, [90.0], frequency, nr),
        "H": pattern(case, theta, [0.0], frequency, nr),
    }
    directivity_result = directivity(case, frequency, nr=nr)
    result = {
        "status": "published_equations_evaluated",
        "case": case.as_dict(),
        "frequency_hz": float(frequency),
        "model": "PIER equations (1)-(4), TE11 avec phase sphérique, baffle PEC infini",
        "chi11": CHI11_PUBLISHED,
        "quadrature_radial_points": int(nr),
        "directivity": directivity_result,
        "note": "Évaluation indépendante des équations publiées, pas une mesure ni un calcul openEMS.",
    }
    # Utilise exactement la même puissance rayonnée intégrale que directivity().
    # Les coupes sont ainsi de vraies directivités linéaires, sans mise à l'échelle
    # arbitraire par leur maximum échantillonné.
    directivity_scale = (
        4.0
        * np.pi
        * 0.5
        / (eta0 * directivity_result["P_rad_normalized"])
    )
    directivity_cuts = {
        plane: values["power"][:, 0] * directivity_scale
        for plane, values in patterns.items()
    }
    result["patterns"] = {
        plane: {
            "max_normalized_db": float(np.max(values["normalized_db"])),
            "axis_normalized_db": float(values["normalized_db"][0, 0]),
            "axis_directivity_dBi": float(
                10.0 * np.log10(directivity_cuts[plane][0])
            ),
        }
        for plane, values in patterns.items()
    }

    tag = f"reference_{case.name}"
    json_path = output_dir / f"{tag}.json"
    npz_path = output_dir / f"{tag}.npz"
    write_json(json_path, result)
    np.savez(
        npz_path,
        theta=theta,
        E_plane_normalized_db=patterns["E"]["normalized_db"][:, 0],
        H_plane_normalized_db=patterns["H"]["normalized_db"][:, 0],
        E_plane_power=patterns["E"]["power"][:, 0],
        H_plane_power=patterns["H"]["power"][:, 0],
        E_plane_directivity=directivity_cuts["E"],
        H_plane_directivity=directivity_cuts["H"],
        D_linear=directivity_result["D_linear"],
        Dmax_linear=directivity_result["Dmax_linear"],
        P_rad_normalized=directivity_result["P_rad_normalized"],
    )
    result["json_path"] = portable_path(json_path)
    result["npz_path"] = portable_path(npz_path)
    write_json(json_path, result)
    return result
