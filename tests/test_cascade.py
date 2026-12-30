"""Tests de discrétisation et de conservation pour la cascade intérieure."""

import unittest

import numpy as np

from src.horn import interior_s_matrix


class CascadeInteriorTests(unittest.TestCase):
    frequency = 30e9
    length = 0.05

    def test_uniform_guide_has_full_length_and_no_reflection(self):
        """Chaque tronçon uniforme doit transmettre exp(-i beta L)."""
        for radius in (0.0042, 0.015):
            for nsec in (1, 2, 4, 8):
                with self.subTest(radius=radius, nsec=nsec):
                    S, modes_in, modes_out = interior_s_matrix(
                        self.frequency, radius, radius, self.length,
                        nsec, nte=2, ntm=1,
                    )
                    n = len(modes_in)
                    beta = np.array([m.beta for m in modes_in])
                    W = np.diag(np.exp(-1j * beta * self.length))

                    np.testing.assert_allclose(S[:n, :n], 0.0, atol=2e-12)
                    np.testing.assert_allclose(S[n:, n:], 0.0, atol=2e-12)
                    np.testing.assert_allclose(S[:n, n:], W, atol=2e-12)
                    np.testing.assert_allclose(S[n:, :n], W, atol=2e-12)

    def test_single_section_length_changes_transmission_phase(self):
        """Régression : nsec=1 ne doit pas rendre la longueur sans effet."""
        radius = 0.015
        S1, modes, _ = interior_s_matrix(
            self.frequency, radius, radius, self.length, 1, nte=1, ntm=0,
        )
        S2, _, _ = interior_s_matrix(
            self.frequency, radius, radius, 2.0 * self.length, 1, nte=1, ntm=0,
        )
        beta = modes[0].beta
        ratio = S2[1, 0] / S1[1, 0]
        np.testing.assert_allclose(ratio, np.exp(-1j * beta * self.length), atol=2e-12)

    def test_propagating_power_is_conserved_in_nonuniform_cascade(self):
        """Sans pertes et sans modes évanescents, S† Y S = Y."""
        for nsec in (1, 3):
            with self.subTest(nsec=nsec):
                S, modes_in, modes_out = interior_s_matrix(
                    self.frequency, 0.015, 0.020, self.length,
                    nsec, nte=2, ntm=1,
                )
                modes = modes_in + modes_out
                self.assertTrue(all(np.imag(m.beta) == 0.0 for m in modes))
                Y = np.diag([m.Y for m in modes])
                np.testing.assert_allclose(
                    S.conj().T @ Y @ S, Y, rtol=1e-9, atol=2e-12,
                )

    def test_reciprocity_with_evanescent_modes(self):
        """La réciprocité S^T Y = Y S reste valable avec modes évanescents."""
        S, modes_in, modes_out = interior_s_matrix(
            self.frequency, 0.0042, 0.015, self.length,
            3, nte=2, ntm=1,
        )
        modes = modes_in + modes_out
        self.assertTrue(any(np.imag(m.beta) < 0.0 for m in modes))
        Y = np.diag([m.Y for m in modes])
        np.testing.assert_allclose(S.T @ Y, Y @ S, rtol=1e-9, atol=2e-12)


if __name__ == "__main__":
    unittest.main()
