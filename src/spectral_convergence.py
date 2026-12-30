"""Exemple léger de protocole de convergence spectrale.

Exécution depuis la racine du dépôt : ``python3 -m src.spectral_convergence``.
Le cas par défaut utilise un seul mode, trois troncatures et des panels bornés.
"""

from __future__ import annotations

from .modes import CircularMode
from .spectral_validation import estimate_asymptotic_tail, evanescent_study


def main() -> None:
    frequency = 30e9
    radius = 0.015
    modes = [CircularMode("TE", 1, 1, radius, frequency)]

    study = evanescent_study(
        modes,
        frequency,
        umaxes=(4.0, 5.0, 6.0),
        panel_batch=8,
        max_nr=8000,
        max_evaluations=20000,
    )
    for point in study["points"]:
        value = 1e3 * point["y"][0, 0].imag
        print(
            f"u_max={point['umax']:.0f}  nr={point['nr']:4d}  "
            f"evaluations={point['evaluations']:5d}  "
            f"panels={point['panels']:4d}  Im(Y11)={value:.9f} mS"
        )
    print(f"Variation successive maximale : {study['max_successive_delta']:.3e} S")

    tail = estimate_asymptotic_tail(modes, frequency, u=6.0, chunk_size=8)
    print(f"Queue estimée au-delà de u=6 : {tail['contribution'][0,0].imag:.3e} S")
    print(f"Enveloppe de queue : {tail['envelope_bound'][0,0]:.3e} S")
    print(f"Dispersion quadratique du coefficient : {tail['relative_spread']:.3e}")
    print(f"Erreur standard relative de la moyenne : {tail['relative_standard_error']:.3e}")


if __name__ == "__main__":
    main()
