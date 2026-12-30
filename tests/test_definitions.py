"""Tests des définitions physiques et numériques du lot 3."""

import unittest

import numpy as np

from src.constants import c
from src.free_space import FreeSpaceAdmittance
from src.horn import HornSolution, horn_radius, power_efficiencies
from src.modes import CircularMode, cutoff_root


class DefinitionTests(unittest.TestCase):
    def test_cutoff_frequencies_at_col(self):
        radius = 0.0042
        factor = c / (2.0 * np.pi * radius) / 1e9
        expected = {
            ("TE", 1, 1): 20.916,
            ("TM", 0, 1): 27.320,
            ("TE", 2, 1): 34.697,
            ("TM", 1, 1): 43.530,
            ("TE", 1, 2): 60.567,
        }
        for (kind, n, p), frequency_ghz in expected.items():
            with self.subTest(kind=kind, n=n, p=p):
                root = cutoff_root(kind, n, p)
                self.assertAlmostEqual(factor * root, frequency_ghz, places=3)

    def test_profile_uses_local_coordinate_and_expected_slopes(self):
        a, b, length = 0.0042, 0.015, 0.05
        self.assertAlmostEqual(horn_radius(0.0, a, b, length), a)
        self.assertAlmostEqual(horn_radius(length, a, b, length), b)
        h = 1e-6
        slope_col = (horn_radius(h, a, b, length) - a) / h
        slope_open = (b - horn_radius(length - h, a, b, length)) / h
        expected_open = 1.5 * (b - a) / length
        self.assertAlmostEqual(slope_open / expected_open, 1.0, places=3)
        self.assertLess(slope_col, 0.02 * slope_open)

    def test_power_efficiencies(self):
        result = power_efficiencies(P_inc=2.0, P_ref=0.5, P_rad=1.0)
        self.assertAlmostEqual(result["P_acc"], 1.5)
        self.assertAlmostEqual(result["eta_radiation"], 2.0 / 3.0)
        self.assertAlmostEqual(result["eta_mismatch"], 0.75)
        self.assertAlmostEqual(result["eta_total"], 0.5)
        self.assertAlmostEqual(
            result["eta_radiation"] * result["eta_mismatch"],
            result["eta_total"],
        )

    def test_lossless_mismatch_has_unit_radiation_efficiency_only(self):
        result = power_efficiencies(P_inc=2.0, P_ref=0.5, P_rad=1.5)
        self.assertAlmostEqual(result["eta_radiation"], 1.0)
        self.assertAlmostEqual(result["eta_mismatch"], 0.75)
        self.assertAlmostEqual(result["eta_total"], 0.75)

    def test_solution_properties_and_historical_alias(self):
        sol = object.__new__(HornSolution)
        sol.P_inc = 2.0
        sol.P_ref = 0.5
        sol.P_rad = 1.0
        self.assertAlmostEqual(sol.P_acc, 1.5)
        self.assertAlmostEqual(sol.eta_radiation, 2.0 / 3.0)
        self.assertAlmostEqual(sol.eta_mismatch, 0.75)
        self.assertAlmostEqual(sol.eta_total, 0.5)
        self.assertAlmostEqual(sol.eta_rad, sol.eta_total)

    def test_invalid_powers_are_rejected(self):
        with self.assertRaises(ValueError):
            power_efficiencies(P_inc=0.0, P_ref=0.0, P_rad=0.0)
        with self.assertRaises(ValueError):
            power_efficiencies(P_inc=1.0, P_ref=1.0, P_rad=0.0)
        with self.assertRaises(ValueError):
            power_efficiencies(P_inc=1.0, P_ref=-0.1, P_rad=0.5)

    def test_zero_order_te_tm_are_uncoupled(self):
        frequency = 30e9
        radius = 0.015
        modes = [
            CircularMode("TE", 0, 1, radius, frequency),
            CircularMode("TM", 0, 1, radius, frequency),
        ]
        fs = FreeSpaceAdmittance(
            modes, frequency, nr=64, npsi=32, nth=32, nu=32,
            umax=1.5, chunk_size=8,
        )
        y = fs.matrix()
        self.assertLess(abs(y[0, 1]), 1e-10)
        self.assertLess(abs(y[1, 0]), 1e-10)


if __name__ == "__main__":
    unittest.main()
