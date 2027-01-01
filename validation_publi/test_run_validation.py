"""Tests du pilote unique, sans exécuter de calcul MOM."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from validation.io_utils import write_json
from validation_publi.aboserwal_pier import FREQUENCY, geometry_cases
from validation_publi import run_validation as driver


def _row(case="aperture_priority", qtag="default", nsec=64, nte=3, ntm=3, d=20.0):
    return {
        "case": case,
        "quadrature_tag": qtag,
        "nsec": nsec,
        "nte": nte,
        "ntm": ntm,
        "total_modes": nte + ntm,
        "frequency_hz": FREQUENCY,
        "Gamma_dB": -30.0,
        "Gamma_arg_deg": 0.0,
        "D_dBi": d,
        "eta_ap": 0.5,
        "HPBW_E_deg": 14.0,
        "HPBW_H_deg": 16.0,
        "condition": 10.0,
        "power_error": 1e-14,
        "min_eig_ReYfs": 0.0,
        "json_path": "unused.json",
        "npz_path": "unused.npz",
        "model_sha256": "abc",
    }


class DriverTests(unittest.TestCase):
    def setUp(self):
        self.case = geometry_cases()["aperture_priority"]
        self.theta = np.linspace(0.0, np.pi / 2.0, 181)
        self.directivity = 100.0 * np.exp(-((self.theta / 0.22) ** 2))

    def _write_src(self, output):
        stem = driver._stem(self.case, 64, 12, 12, "default")
        result = {
            "status": "mom_completed",
            "case": self.case.as_dict(),
            "frequency_hz": FREQUENCY,
            "nsec": 64,
            "nte": 12,
            "ntm": 12,
            "quadrature_tag": "default",
            "D_dBi": 20.0,
            "eta_ap": 0.5,
            "Gamma": [0.1, 0.0],
            "Gamma_dB": -20.0,
            "Gamma_arg_deg": 0.0,
            "pattern": {"HPBW_E_deg": 14.0, "HPBW_H_deg": 16.0},
            "condition": 10.0,
            "power_error": 1e-14,
            "min_eig_ReYfs": 0.0,
            "provenance": {"src/horn.py": "abc"},
        }
        write_json(output / f"{stem}.json", result)
        np.savez(
            output / f"{stem}.npz",
            pattern_theta=self.theta,
            pattern_E=self.directivity,
            pattern_H=self.directivity,
        )
        return result

    def _reference(self):
        return {
            "status": "published_equations_evaluated",
            "case": self.case.as_dict(),
            "frequency_hz": FREQUENCY,
            "model": "PIER equations (1)-(4), test synthétique",
            "quadrature_radial_points": 32,
            "directivity": {
                "D_linear": 100.0,
                "D_dBi": 20.0,
                "Dmax_linear": 100.0,
                "Dmax_dBi": 20.0,
            },
        }

    def _write_reference(self, output):
        reference = self._reference()
        write_json(output / f"reference_{self.case.name}.json", reference)
        np.savez(
            output / f"reference_{self.case.name}.npz",
            theta=self.theta,
            E_plane_directivity=self.directivity,
            H_plane_directivity=self.directivity,
        )
        return reference

    def test_gamma_accepts_mom_and_openems_keys(self):
        self.assertEqual(driver._gamma_complex({"Gamma": [1.0, 2.0]}), 1.0 + 2.0j)
        self.assertEqual(driver._gamma_complex({"Gamma_col": [3.0, 4.0]}), 3.0 + 4.0j)
        with self.assertRaises(KeyError):
            driver._gamma_complex({})

    def test_compare_case_uses_absolute_directivity_cuts(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self._write_src(output)
            self._write_reference(output)
            comparison, data = driver.compare_case(self.case, output_dir=output)
        self.assertAlmostEqual(comparison["directivity"]["axis_difference_dB"], 0.0)
        self.assertAlmostEqual(comparison["directivity"]["max_difference_dB"], 0.0)
        self.assertAlmostEqual(comparison["Gamma"]["src_reflected_power_percent"], 1.0)
        wavelength = driver.c / FREQUENCY
        uniform_directivity = (
            4.0 * np.pi**2 * self.case.aperture_radius**2 / wavelength**2
        )
        self.assertAlmostEqual(
            comparison["aperture_efficiency"]["reference_equations"],
            100.0 / uniform_directivity,
        )
        self.assertLess(comparison["aperture_efficiency"]["reference_equations"], 1.0)
        self.assertAlmostEqual(comparison["patterns"]["E"]["regions"]["all_0_90"]["rmse_db"], 0.0)
        self.assertAlmostEqual(data["planes"]["E"]["src_absolute_db"][0], 20.0)
        self.assertAlmostEqual(data["planes"]["E"]["reference_absolute_db"][0], 20.0)

    def test_aperture_efficiency_uses_axis_not_cut_maximum(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self._write_src(output)
            reference = self._write_reference(output)
            reference["directivity"]["D_linear"] = 81.0
            reference["directivity"]["D_dBi"] = 10.0 * np.log10(81.0)
            write_json(output / f"reference_{self.case.name}.json", reference)
            comparison, _ = driver.compare_case(self.case, output_dir=output)
        wavelength = driver.c / FREQUENCY
        uniform_directivity = (
            4.0 * np.pi**2 * self.case.aperture_radius**2 / wavelength**2
        )
        self.assertAlmostEqual(
            comparison["aperture_efficiency"]["reference_equations"],
            81.0 / uniform_directivity,
        )
        self.assertAlmostEqual(comparison["directivity"]["src_max_dBi"], 20.0)
        self.assertAlmostEqual(comparison["directivity"]["reference_max_dBi"], 20.0)

    def test_compare_case_rejects_frequency_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            self._write_src(output)
            reference = self._write_reference(output)
            reference["frequency_hz"] = FREQUENCY + 1.0
            write_json(output / f"reference_{self.case.name}.json", reference)
            with self.assertRaisesRegex(ValueError, "fréquences"):
                driver.compare_case(self.case, output_dir=output)

    def test_convergence_separates_mode_families_and_quadratures(self):
        rows = [
            _row(nsec=64, nte=3, ntm=3),
            _row(nsec=128, nte=3, ntm=3, d=20.1),
            _row(nsec=64, nte=6, ntm=6, d=20.2),
            _row(nsec=64, nte=3, ntm=3, qtag="quick", d=19.0),
            _row(nsec=64, nte=6, ntm=0, d=21.0),
            _row(nsec=64, nte=12, ntm=0, d=21.1),
        ]
        report = driver.build_report(rows)
        self.assertEqual(len(report["section_comparisons"]), 1)
        section = report["section_comparisons"][0]
        self.assertEqual((section["coarse_nsec"], section["fine_nsec"]), (64, 128))
        self.assertEqual(len(report["mode_comparisons"]), 2)
        for comparison in report["mode_comparisons"]:
            self.assertLess(comparison["coarse_total_modes"], comparison["fine_total_modes"])
            self.assertEqual(comparison["quadrature_tag"], "default")
        families = {comparison["family"] for comparison in report["mode_comparisons"]}
        self.assertEqual(families, {"balanced_TE_TM", "TE_only"})

    def test_main_generates_all_outputs_without_mom(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            figures = root / "figures"
            output.mkdir()
            self._write_src(output)

            def fake_reference(case, frequency, output_dir, nr):
                self.assertEqual(case.name, self.case.name)
                return self._write_reference(Path(output_dir))

            with mock.patch.object(driver, "evaluate_case", side_effect=fake_reference), mock.patch.object(
                driver, "run_case", side_effect=AssertionError("MOM ne doit pas être exécuté")
            ):
                summary = driver.main(
                    [
                        "--case", "aperture_priority",
                        "--output", str(output),
                        "--figures", str(figures),
                    ]
                )
            self.assertEqual(summary["status"], "validation_comparisons_completed")
            for stem in ("pier_geometry", "pier_directivity", "pier_patterns", "pier_convergence"):
                for suffix in (".pdf", ".png"):
                    path = figures / f"{stem}{suffix}"
                    self.assertTrue(path.exists(), path)
                    self.assertGreater(path.stat().st_size, 0)
            for name in ("summary.json", "summary.csv", "convergence.json", "convergence.csv"):
                self.assertTrue((output / name).exists(), name)
            convergence = json.loads((output / "convergence.json").read_text())
            self.assertEqual(convergence["certification"], "not_assessed")

    def test_main_missing_run_requires_explicit_mom(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaisesRegex(FileNotFoundError, "--run-mom"):
                driver.main(
                    [
                        "--case", "aperture_priority",
                        "--output", str(root / "output"),
                        "--figures", str(root / "figures"),
                    ]
                )


if __name__ == "__main__":
    unittest.main()
