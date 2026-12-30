"""Protocoles de convergence pour l'admittance de rayonnement.

Les fonctions de ce module sont séparées de ``FreeSpaceAdmittance.matrix()`` :
elles ne modifient pas la matrice de production. Les lois de résolution et les
estimateurs de queue sont des outils de validation, à confronter à des
raffinements indépendants ; ils ne constituent pas des bornes garanties.
"""

from __future__ import annotations

import numpy as np

from .constants import c, gauss_legendre, mu0
from .free_space import FreeSpaceAdmittance
from .modes import CircularMode


def scaled_radial_resolution(
    umax: float,
    reference_umax: float = 4.0,
    reference_nr: int = 600,
    max_nr: int | None = 8000,
) -> int:
    """Proposition de ``nr`` pour une étude de troncature.

    La résolution suit ``cosh(umax)`` afin de conserver une densité de points
    radiaux comparable lorsque ``k_t,max`` augmente. La valeur de référence
    n'est jamais diminuée et ``max_nr`` bloque les calculs accidentellement
    trop lourds. Cette loi reste à valider par doublement de ``nr``.
    """
    if not np.isfinite(umax) or umax <= 0.0:
        raise ValueError("umax doit être fini et strictement positif")
    if not np.isfinite(reference_umax) or reference_umax <= 0.0:
        raise ValueError("reference_umax doit être fini et strictement positif")
    if reference_nr < 1:
        raise ValueError("reference_nr doit être >= 1")
    nr = max(
        int(reference_nr),
        int(np.ceil(reference_nr * np.cosh(umax) / np.cosh(reference_umax))),
    )
    if max_nr is not None and nr > max_nr:
        raise ValueError(
            f"nr={nr} dépasse max_nr={max_nr} ; réduire umax ou fixer "
            "explicitement une limite plus grande"
        )
    return nr


def evanescent_panelled(
    fs: FreeSpaceAdmittance,
    umax: float,
    phase_step: float = np.pi,
    order: int = 4,
    panel_batch: int = 8,
    max_evaluations: int | None = 20000,
) -> tuple[np.ndarray, dict]:
    """Intègre la partie évanescente par panels en ``x = k_t*b``.

    Le premier panel est intégré en ``u`` pour traiter régulièrement la borne
    ``k_t=k0``. Les panels suivants utilisent
    ``x/(b*sqrt(x**2-x0**2)) dx`` et une largeur limitée en phase de
    ``exp(2*i*x)``. Les évaluations sont groupées par ``panel_batch`` panels,
    ce qui borne la mémoire des matrices de Bessel. ``max_evaluations`` est
    vérifié avant le calcul.
    """
    if not np.isfinite(umax) or umax <= 0.0:
        raise ValueError("umax doit être fini et strictement positif")
    if not np.isfinite(phase_step) or phase_step <= 0.0:
        raise ValueError("phase_step doit être fini et strictement positif")
    if order < 1 or panel_batch < 1:
        raise ValueError("order et panel_batch doivent être >= 1")

    x0 = fs.k0 * fs.b
    x_max = x0 * np.cosh(umax)
    x_first = min(x0 + phase_step, x_max)
    remaining_panels = int(np.ceil((x_max - x_first) / phase_step))
    estimated_evaluations = 2 * order + remaining_panels * order
    if max_evaluations is not None and estimated_evaluations > max_evaluations:
        raise ValueError(
            f"environ {estimated_evaluations} évaluations dépassent "
            f"max_evaluations={max_evaluations} ; augmenter phase_step pour "
            "réduire le nombre de panels, réduire umax, ou fixer explicitement "
            "une limite plus grande"
        )

    integral = np.zeros((len(fs.modes), len(fs.modes)), dtype=complex)
    batch_size = panel_batch * order

    # Premier panel en u : la mesure est régulière et la borne k_t=k0 est incluse.
    u_first = np.arccosh(x_first / x0)
    u, w_u = gauss_legendre(0.0, u_first, 2 * order)
    for start in range(0, len(u), batch_size):
        sl = slice(start, min(start + batch_size, len(u)))
        kt = fs.k0 * np.cosh(u[sl])
        K = fs.kernel_average(kt)
        weights = fs.k0 * np.cosh(u[sl]) * w_u[sl]
        integral += np.einsum("k,kij->ij", weights, K, optimize=True)

    # Panels suivants en x, avec au plus panel_batch panels par appel.
    edges = x_first + np.arange(remaining_panels + 1) * phase_step
    if len(edges) > 1:
        edges[-1] = x_max
    evaluations = len(u)
    panels = 1
    for start in range(0, remaining_panels, panel_batch):
        batch_edges = edges[start : start + panel_batch + 1]
        x_parts = []
        w_parts = []
        for left, right in zip(batch_edges[:-1], batch_edges[1:]):
            x, w_x = gauss_legendre(left, right, order)
            x_parts.append(x)
            w_parts.append(w_x)
        if not x_parts:
            continue
        x = np.concatenate(x_parts)
        w_x = np.concatenate(w_parts)
        K = fs.kernel_average(x / fs.b)
        weights = x * w_x / (fs.b * np.sqrt(x * x - x0 * x0))
        integral += np.einsum("k,kij->ij", weights, K, optimize=True)
        evaluations += len(x)
        panels += len(batch_edges) - 1

    y = 1j * integral / (2.0 * np.pi * fs.omega * mu0)
    info = {
        "evaluations": evaluations,
        "panels": panels,
        "phase_step": float(phase_step),
        "order": int(order),
        "x_max": x_max,
    }
    return y, info


def evanescent_study(
    modes: list[CircularMode],
    frequency: float,
    umaxes=(4.0, 5.0, 6.0),
    reference_umax: float = 4.0,
    reference_nr: int = 600,
    npsi: int = 128,
    nth: int = 240,
    phase_step: float = np.pi,
    order: int = 4,
    panel_batch: int = 8,
    max_nr: int | None = 8000,
    max_evaluations: int | None = 20000,
) -> dict:
    """Étude de troncature avec quadrature panelisée et mémoire bornée.

    Chaque point contient ``nr``, ``k_t,max``, le nombre d'évaluations, la
    matrice ``y`` et sa différence avec le point précédent.
    ``max_successive_delta`` mesure les variations sur les intervalles étudiés ;
    ce n'est pas une borne du reste jusqu'à l'infini.
    """
    modes = list(modes)
    if not modes:
        raise ValueError("la liste de modes est vide")
    umaxes = tuple(float(u) for u in umaxes)
    if not umaxes:
        raise ValueError("umaxes ne doit pas être vide")

    points = []
    previous = None
    max_successive_delta = 0.0
    for umax in umaxes:
        nr = scaled_radial_resolution(
            umax,
            reference_umax=reference_umax,
            reference_nr=reference_nr,
            max_nr=max_nr,
        )
        fs = FreeSpaceAdmittance(
            modes,
            frequency,
            nr=nr,
            npsi=npsi,
            nth=nth,
            nu=32,
            umax=umax,
            chunk_size=panel_batch * order,
        )
        y, info = evanescent_panelled(
            fs,
            umax,
            phase_step=phase_step,
            order=order,
            panel_batch=panel_batch,
            max_evaluations=max_evaluations,
        )
        delta = None if previous is None else y - previous
        if delta is not None:
            max_successive_delta = max(
                max_successive_delta, float(np.max(np.abs(delta)))
            )
        points.append(
            {
                "umax": umax,
                "nr": nr,
                "kt_max": fs.k0 * np.cosh(umax),
                "y": y,
                "delta_from_previous": delta,
                **info,
            }
        )
        previous = y
        del fs

    return {
        "points": points,
        "max_successive_delta": max_successive_delta,
    }


def estimate_asymptotic_tail(
    modes: list[CircularMode],
    frequency: float,
    u: float,
    npsi: int = 128,
    samples: int = 12,
    periods: float = 1.0,
    radial_density: float = 3.0,
    chunk_size: int = 8,
    max_nr: int | None = 8000,
) -> dict:
    """Estimation de queue fondée sur ``K(k_t) ~ C/k_t**3``.

    ``contribution`` utilise le coefficient moyen et la forme dominante
    ``i*C/(4*pi*omega*mu0*k_t**2)``. ``envelope_bound`` utilise le maximum local
    de ``k_t**3*abs(K)`` et la borne
    ``C/(2*pi*omega*mu0*k0**2)*(1-tanh(u))``. Cette seconde grandeur n'est une
    borne que si l'enveloppe reste valable sur toute la queue, ce qui doit être
    vérifié indépendamment. ``relative_spread`` mesure la dispersion quadratique locale et
    ``relative_standard_error`` la divise par ``sqrt(samples)``. Ces indicateurs
    ne constituent pas des bornes d'erreur.
    """
    modes = list(modes)
    if not modes:
        raise ValueError("la liste de modes est vide")
    if not np.isfinite(u) or u <= 0.0:
        raise ValueError("u doit être fini et strictement positif")
    if samples < 4 or chunk_size < 1:
        raise ValueError("samples doit être >= 4 et chunk_size >= 1")
    if periods <= 0.0 or radial_density <= 0.0:
        raise ValueError("periods et radial_density doivent être > 0")

    b = float(modes[0].radius)
    k0 = 2.0 * np.pi * frequency / c
    center = k0 * np.cosh(u)
    halfwidth = periods * 2.0 * np.pi / b
    kt = np.linspace(center - halfwidth, center + halfwidth, int(samples))
    if kt[0] <= 0.0:
        raise ValueError("la fenêtre spectrale doit rester à k_t > 0")

    nr = max(32, int(np.ceil(radial_density * kt[-1] * b)))
    if max_nr is not None and nr > max_nr:
        raise ValueError(
            f"nr={nr} dépasse max_nr={max_nr} ; réduire u, periods ou "
            "radial_density, ou fixer explicitement une limite plus grande"
        )

    fs = FreeSpaceAdmittance(
        modes,
        frequency,
        nr=nr,
        npsi=npsi,
        nth=32,
        nu=32,
        umax=u,
        chunk_size=chunk_size,
    )
    parts = []
    for start in range(0, len(kt), chunk_size):
        parts.append(fs.kernel_average(kt[start : start + chunk_size]))
    K = np.concatenate(parts, axis=0)
    coefficient_samples = kt[:, None, None] ** 3 * K
    coefficient = np.mean(coefficient_samples, axis=0)
    envelope = np.max(np.abs(coefficient_samples), axis=0)
    contribution = 1j * coefficient / (
        4.0 * np.pi * fs.omega * mu0 * center**2
    )
    envelope_bound = envelope * (1.0 - np.tanh(u)) / (
        2.0 * np.pi * fs.omega * mu0 * k0**2
    )
    scale = max(float(np.max(np.abs(coefficient))), np.finfo(float).tiny)
    centered = coefficient_samples - coefficient
    relative_spread = float(
        np.sqrt(np.mean(np.abs(centered) ** 2)) / scale
    )
    relative_standard_error = relative_spread / np.sqrt(len(kt))

    result = {
        "u": float(u),
        "kt_center": center,
        "nr": nr,
        "coefficient": coefficient,
        "contribution": contribution,
        "envelope_bound": envelope_bound,
        "relative_spread": relative_spread,
        "relative_standard_error": relative_standard_error,
    }
    del fs, K, coefficient_samples, parts
    return result
