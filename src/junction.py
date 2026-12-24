"""Jonctions entre deux guides circulaires et chaînage de matrices S.

Implémente les chapitres 2 et 3 du rapport :

* matrice de couplage modale ``M`` par intégrale de recouvrement ;
* matrice S d'une jonction de rayon (chapitre 2) ;
* produit de Redheffer et propagation dans une section droite (chapitre 3).
"""

from __future__ import annotations

import numpy as np

from .constants import gauss_legendre
from .modes import CircularMode


def _angular_overlap(mode1: CircularMode, mode2: CircularMode):
    """Intégrales angulaires des facteurs ``Theta_r`` et ``Theta_phi``.

    Returns
    -------
    (int_r, int_phi) : tuple of float
        ``int_0^{2pi} Theta_r^1 Theta_r^2 dtheta`` et
        ``int_0^{2pi} Theta_phi^1 Theta_phi^2 dtheta``.
        L'orthogonalité azimutale annule les termes d'ordres différents.
    """
    if mode1.n != mode2.n:
        return 0.0, 0.0
    if mode1.n == 0:
        if mode1.kind != mode2.kind:
            return 0.0, 0.0
        return (0.0, 2.0 * np.pi) if mode1.kind == "TE" else (2.0 * np.pi, 0.0)
    if mode1.parity != mode2.parity:
        return 0.0, 0.0
    sign1 = 1.0 if mode1.kind == "TE" else -1.0
    sign2 = 1.0 if mode2.kind == "TE" else -1.0
    return np.pi, np.pi * sign1 * sign2


def coupling_matrix(modes1: list[CircularMode], modes2: list[CircularMode]):
    """Matrice de couplage ``M_{mq} = int_{S_1} e_m^(1) . e_q^(2) dS``.

    Le guide 1 est le plus petit (rayon ``R1 <= R2``) ; l'intégrale porte sur
    son disque de section ``S1``.  Les modes sont déjà normalisés, si bien que
    le facteur angulaire est exact et qu'il ne reste qu'une intégrale radiale
    1D, évaluée par Gauss--Legendre.
    """
    if not modes1 or not modes2:
        raise ValueError("les listes de modes ne doivent pas être vides")
    R1 = modes1[0].radius
    R2 = modes2[0].radius
    if any(abs(m.radius - R1) > 1e-15 for m in modes1):
        raise ValueError("tous les modes du guide 1 doivent avoir le même rayon")
    if any(abs(m.radius - R2) > 1e-15 for m in modes2):
        raise ValueError("tous les modes du guide 2 doivent avoir le même rayon")
    if R1 > R2 + 1e-15:
        raise ValueError("le guide 1 doit être le plus petit (R1 <= R2)")

    r, w = gauss_legendre(0.0, R1, 128)
    wr = r * w
    er1 = np.array([m.e_r(r) for m in modes1])
    ep1 = np.array([m.e_phi(r) for m in modes1])
    er2 = np.array([m.e_r(r) for m in modes2])
    ep2 = np.array([m.e_phi(r) for m in modes2])

    M = np.zeros((len(modes1), len(modes2)), dtype=float)
    for i, m1 in enumerate(modes1):
        for j, m2 in enumerate(modes2):
            ar, ap = _angular_overlap(m1, m2)
            if ar == 0.0 and ap == 0.0:
                continue
            M[i, j] = np.sum(
                (ar * er1[i] * er2[j] + ap * ep1[i] * ep2[j]) * wr
            )
    return M


def junction_s_matrix(
    modes1: list[CircularMode],
    modes2: list[CircularMode],
    M: np.ndarray,
):
    """Matrice S d'une jonction, de la forme ``[[S11, S12], [S21, S22]]``.

    Formules du chapitre 2 avec ``K = Y1 + M Y2 M^T``.  Les ondes entrantes
    sont ``(a^+, b^-)`` et les ondes sortantes ``(a^-, b^+)``.
    """
    N1, N2 = len(modes1), len(modes2)
    Y1 = np.diag([m.Y for m in modes1])
    Y2 = np.diag([m.Y for m in modes2])

    MY2 = M @ Y2
    M_Y2_MT = MY2 @ M.T
    K = Y1 + M_Y2_MT

    S11 = np.linalg.solve(K, Y1 - M_Y2_MT)
    S12 = np.linalg.solve(K, 2.0 * MY2)
    S21 = M.T @ (np.eye(N1) + S11)
    S22 = M.T @ S12 - np.eye(N2)
    return np.block([[S11, S12], [S21, S22]])


def redheffer_star(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Produit de Redheffer ``A * B`` (port 2 de A relié au port 1 de B).

    Les deux réseaux ont le même nombre de modes à chaque port.
    """
    if A.shape[0] != A.shape[1] or B.shape[0] != B.shape[1]:
        raise ValueError("A et B doivent être des matrices carrées")
    if A.shape != B.shape or A.shape[0] % 2:
        raise ValueError("A et B doivent avoir la même taille paire")

    n = A.shape[0] // 2
    A11, A12 = A[:n, :n], A[:n, n:]
    A21, A22 = A[n:, :n], A[n:, n:]
    B11, B12 = B[:n, :n], B[:n, n:]
    B21, B22 = B[n:, :n], B[n:, n:]
    I = np.eye(n)

    L1 = I - B11 @ A22
    L2 = I - A22 @ B11
    S11 = A11 + A12 @ np.linalg.solve(L1, B11 @ A21)
    S12 = A12 @ np.linalg.solve(L1, B12)
    S21 = B21 @ np.linalg.solve(L2, A21)
    S22 = B22 + B21 @ np.linalg.solve(L2, A22 @ B12)
    return np.block([[S11, S12], [S21, S22]])


def propagate_right(S: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Insère la propagation ``W = diag(exp(-i beta_q l))`` au port 2.

    La matrice modifiée est celle du rapport (section 3.2) :
    ``[[S11, S12 W], [W S21, W S22 W]]``.  Elle se place à gauche du
    produit de Redheffer pour chaîner la jonction suivante.
    """
    n = S.shape[0] // 2
    S11, S12 = S[:n, :n], S[:n, n:]
    S21, S22 = S[n:, :n], S[n:, n:]
    return np.block(
        [[S11, S12 @ W], [W @ S21, W @ S22 @ W]]
    )
