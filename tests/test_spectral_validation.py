"""Tests légers des quadratures et du protocole de convergence spectrale."""

import unittest

import numpy as np
from numpy.polynomial.legendre import leggauss as numpy_leggauss

from src.constants import gauss_legendre
from src.free_space import FreeSpaceAdmittance
from src.modes import CircularMode
from src.spectral_validation import (
    estimate_asymptotic_tail,
    evanescent_panelled,
    evanescent_study,
    scaled_radial_resolution,
)


class SpectralValidationTests(unittest.TestCase):
    frequency = 30e9
    radius = 0.015

    def make_modes(self, count=1):
        kinds = ("TE", "TM")
        return [
            CircularMode(kinds[i], 1, 1, self.radius, self.frequency)
            for i in range(count)
        ]

    def test_gauss_legendre_matches_numpy(self):
        for n in (1, 2, 8, 32):
            with self.subTest(n=n):
                x, w = gauss_legendre(-0.3, 0.7, n)
                x_numpy, w_numpy = numpy_leggauss(n)
                np.testing.assert_allclose(
                    x, -0.3 + 0.5 * (x_numpy + 1.0), rtol=1e-12, atol=1e-13,
                )
                np.testing.assert_allclose(w, 0.5 * w_numpy, rtol=1e-12, atol=1e-13)
        x, w = gauss_legendre(0.0, 1.0, 512)
        self.assertAlmostEqual(float(np.sum(w)), 1.0, places=13)
        np.testing.assert_allclose(x, 1.0 - x[::-1], atol=2e-14)
        np.testing.assert_allclose(w, w[::-1], atol=2e-14)

    def test_chunking_matches_single_block(self):
        modes = self.make_modes(2)
        fs = FreeSpaceAdmittance(
            modes, self.frequency, nr=64, npsi=16, nth=24, nu=24,
            umax=1.5, chunk_size=64,
        )
        np.testing.assert_allclose(
            fs.propagative(chunk_size=1), fs.propagative(chunk_size=64),
            rtol=1e-11, atol=1e-13,
        )
        np.testing.assert_allclose(
            fs.evanescent(chunk_size=1), fs.evanescent(chunk_size=64),
            rtol=1e-11, atol=1e-13,
        )
        np.testing.assert_allclose(
            fs.matrix(chunk_size=1), fs.matrix(chunk_size=64),
            rtol=1e-11, atol=1e-13,
        )

    def test_radial_chunking_matches_single_block(self):
        modes = self.make_modes(2)
        kt = np.linspace(0.5, 2.0, 5) * 2.0 * np.pi * self.frequency / 299792458.0
        whole = FreeSpaceAdmittance(
            modes, self.frequency, nr=64, npsi=16, nth=8, nu=8,
            umax=1.5, radial_chunk_size=1000,
        )
        blocked = FreeSpaceAdmittance(
            modes, self.frequency, nr=64, npsi=16, nth=8, nu=8,
            umax=1.5, radial_chunk_size=7,
        )
        for whole_mode, blocked_mode in zip(
            whole.hankel_transforms(kt), blocked.hankel_transforms(kt)
        ):
            self.assertEqual(whole_mode.keys(), blocked_mode.keys())
            for order in whole_mode:
                np.testing.assert_allclose(
                    whole_mode[order], blocked_mode[order], rtol=1e-12, atol=1e-14,
                )

    def test_panelled_matches_global_on_small_case(self):
        fs = FreeSpaceAdmittance(
            self.make_modes(1), self.frequency, nr=96, npsi=32,
            nth=32, nu=64, umax=1.5, chunk_size=16,
        )
        reference = fs.evanescent()
        y, info = evanescent_panelled(
            fs, 1.5, phase_step=np.pi / 2, order=6,
            panel_batch=4, max_evaluations=2000,
        )
        np.testing.assert_allclose(y, reference, rtol=2e-4, atol=1e-12)
        self.assertLessEqual(info["evaluations"], 2000)
        self.assertGreater(info["panels"], 1)

    def test_scaled_radial_resolution_and_guards(self):
        self.assertEqual(scaled_radial_resolution(4.0), 600)
        self.assertEqual(scaled_radial_resolution(5.0), 1631)
        with self.assertRaises(ValueError):
            scaled_radial_resolution(5.0, max_nr=1000)
        with self.assertRaises(ValueError):
            scaled_radial_resolution(0.0)

    def test_short_panelled_study(self):
        result = evanescent_study(
            self.make_modes(1), self.frequency, umaxes=(1.0, 1.5),
            reference_umax=1.0, reference_nr=64, npsi=16, nth=16,
            phase_step=np.pi / 2, order=4, panel_batch=2,
            max_nr=512, max_evaluations=2000,
        )
        self.assertEqual(len(result["points"]), 2)
        self.assertIsNone(result["points"][0]["delta_from_previous"])
        self.assertEqual(result["points"][1]["delta_from_previous"].shape, (1, 1))
        self.assertGreaterEqual(result["max_successive_delta"], 0.0)
        self.assertGreater(
            result["points"][1]["evaluations"],
            result["points"][0]["evaluations"],
        )
        for point in result["points"]:
            self.assertTrue(np.all(np.isfinite(point["y"])))

    def test_tail_estimate_api_and_guards(self):
        result = estimate_asymptotic_tail(
            self.make_modes(1), self.frequency, u=1.5, npsi=16,
            samples=8, periods=0.5, radial_density=1.0,
            chunk_size=4, max_nr=512,
        )
        self.assertEqual(result["contribution"].shape, (1, 1))
        self.assertTrue(np.all(np.isfinite(result["contribution"])))
        self.assertTrue(np.all(result["envelope_bound"] >= 0.0))
        self.assertGreaterEqual(result["relative_spread"], 0.0)
        self.assertGreaterEqual(result["relative_standard_error"], 0.0)
        with self.assertRaises(ValueError):
            estimate_asymptotic_tail(
                self.make_modes(1), self.frequency, u=1.5,
                samples=8, max_nr=1,
            )

    def test_reference_te11_evanescent_value(self):
        fs = FreeSpaceAdmittance(
            self.make_modes(1), self.frequency, nr=600, npsi=128,
            nth=240, nu=400, umax=4.0, chunk_size=32,
            radial_chunk_size=1024,
        )
        y = fs.evanescent()
        np.testing.assert_allclose(
            y[0, 0].imag, 5.588619127e-05, rtol=2e-5, atol=1e-12,
        )
        self.assertAlmostEqual(y[0, 0].real, 0.0, places=12)

    def test_evaluation_guard_prevents_heavy_study(self):
        fs = FreeSpaceAdmittance(
            self.make_modes(1), self.frequency, nr=32, npsi=8,
            nth=8, nu=8, umax=2.0, chunk_size=4,
        )
        with self.assertRaises(ValueError):
            evanescent_panelled(fs, 2.0, max_evaluations=1)


if __name__ == "__main__":
    unittest.main()
