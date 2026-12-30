"""Calculs du rapport sur le rayonnement du cornet circulaire bafflé.

Organisation des modules (calquée sur les chapitres du rapport) :

* ``modes``      : modes TE/TM circulaires normalisés (chapitre 1) ;
* ``junction``   : couplage modal, matrice S de jonction, Redheffer (ch. 2-3) ;
* ``free_space`` : admittance de rayonnement ``Y_fs`` (chapitre 4) ;
* ``horn``       : cascade intérieure et résolution de Galerkin (ch. 3-4) ;
* ``radiation``  : champ lointain, directivité, diagrammes (chapitre 4).
"""

from .constants import c, eps0, eta0, mu0
from .free_space import FreeSpaceAdmittance
from .horn import (
    HornSolution,
    build_modes,
    horn_radius,
    interior_s_matrix,
    mode_names,
    power_efficiencies,
    reflection_matrices,
    solve_horn,
)
from .junction import (
    coupling_matrix,
    junction_s_matrix,
    propagate_right,
    redheffer_star,
)
from .modes import CircularMode
from .radiation import (
    directivity,
    far_field_power,
    far_field_vector,
    half_power_beamwidth,
    pattern_cuts,
)
from .spectral_validation import (
    estimate_asymptotic_tail,
    evanescent_panelled,
    evanescent_study,
    scaled_radial_resolution,
)

__all__ = [
    "c", "mu0", "eps0", "eta0",
    "CircularMode",
    "coupling_matrix", "junction_s_matrix", "propagate_right", "redheffer_star",
    "FreeSpaceAdmittance",
    "mode_names", "build_modes", "horn_radius",
    "interior_s_matrix", "HornSolution", "solve_horn", "reflection_matrices",
    "power_efficiencies",
    "far_field_vector", "directivity", "far_field_power",
    "pattern_cuts", "half_power_beamwidth",
    "scaled_radial_resolution", "evanescent_panelled", "evanescent_study",
    "estimate_asymptotic_tail",
]
