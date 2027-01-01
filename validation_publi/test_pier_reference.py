"""Tests des équations published de Aboserwal PIER B 55."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from validation_publi.aboserwal_pier import FREQUENCY, geometry_cases
from validation_publi.pier_reference import (
    aperture_integrals,
    directivity,
    evaluate_case,
    far_field_components,
    pattern,
    spherical_delta,
)


class PierReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = geometry_cases()["aperture_priority"]

    def test_spherical_delta(self):
        L = self.case.virtual_length
        self.assertEqual(spherical_delta(0.0, L), 0.0)
        rho = np.array([0.01, 0.02])
        np.testing.assert_allclose(
            spherical_delta(rho, L),
            np.sqrt(L**2 + rho**2) - L,
        )
        self.assertTrue(np.all(spherical_delta(rho, L) > 0.0))

    def test_integrals_are_equal_on_axis(self):
        values = aperture_integrals(
            [0.0],
            self.case.aperture_radius,
            self.case.virtual_length,
            FREQUENCY,
            nr=64,
        )
        self.assertAlmostEqual(values[0, 0], values[0, 1])

    def test_plane_components_vanish_as_published(self):
        E_theta, E_phi = far_field_components(
            [0.2], [0.0, 90.0], self.case, FREQUENCY, nr=64
        )
        self.assertAlmostEqual(E_theta[0, 0], 0.0)
        self.assertAlmostEqual(E_phi[0, 1], 0.0)
        self.assertNotAlmostEqual(E_theta[0, 1], 0.0)
        self.assertNotAlmostEqual(E_phi[0, 0], 0.0)

    def test_pattern_is_normalized(self):
        result = pattern(
            self.case,
            np.linspace(0.0, np.pi / 2.0, 19),
            [90.0],
            FREQUENCY,
            nr=64,
        )
        self.assertAlmostEqual(float(np.max(result["normalized_db"])), 0.0)
        self.assertTrue(np.all(np.isfinite(result["normalized_db"])))

    def test_pattern_decays_at_grazing_angle(self):
        result = pattern(
            self.case,
            [0.0, np.pi / 2.0],
            [90.0],
            FREQUENCY,
            nr=128,
        )
        self.assertLess(result["normalized_db"][-1, 0], -20.0)

    def test_directivity_is_positive_and_max_is_not_below_axis(self):
        result = directivity(
            self.case,
            FREQUENCY,
            ntheta=19,
            nphi=36,
            nr=64,
        )
        self.assertGreater(result["D_linear"], 0.0)
        self.assertGreaterEqual(result["Dmax_linear"], result["D_linear"])
        self.assertGreater(result["P_rad_normalized"], 0.0)

    def test_axis_is_evaluated_at_zero_not_at_nearest_gauss_node(self):
        nphi = 36
        nr = 64
        result = directivity(
            self.case,
            FREQUENCY,
            ntheta=19,
            nphi=nphi,
            nr=nr,
        )
        phi = np.degrees(2.0 * np.pi * (np.arange(nphi) + 0.5) / nphi)
        E_theta, E_phi = far_field_components([0.0], phi, self.case, FREQUENCY, nr)
        from src.constants import eta0
        density = 0.5 * (np.abs(E_theta) ** 2 + np.abs(E_phi) ** 2) / eta0
        expected = 4.0 * np.pi * float(np.max(density)) / result["P_rad_normalized"]
        self.assertAlmostEqual(result["D_linear"], expected)

    def test_evaluate_case_writes_absolute_directivity_cuts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            result = evaluate_case(self.case, FREQUENCY, output, nr=32)
            with np.load(output / f"reference_{self.case.name}.npz") as data:
                for plane in ("E", "H"):
                    values = data[f"{plane}_plane_directivity"]
                    self.assertEqual(values.shape, (181,))
                    self.assertTrue(np.all(values > 0.0))
                    axis_dBi = 10.0 * np.log10(values[0])
                    self.assertAlmostEqual(
                        axis_dBi,
                        result["directivity"]["D_dBi"],
                        places=5,
                    )


if __name__ == "__main__":
    unittest.main()
