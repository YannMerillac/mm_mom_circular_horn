"""Tests de géométrie et de profil du benchmark Aboserwal."""

import unittest

import numpy as np

from validation_publi.aboserwal_pier import (
    DEFAULT_FS_KWARGS,
    FEED_RADIUS,
    INCH,
    PUBLISHED_APERTURE_RADIUS,
    PUBLISHED_VIRTUAL_LENGTH,
    SEMI_Flare,
    geometry_cases,
    linear_profile,
    quadrature_tag,
    QUICK_FS_KWARGS,
)


class AboserwalGeometryTests(unittest.TestCase):
    def test_aperture_priority_endpoints_and_length(self):
        case = geometry_cases()["aperture_priority"]
        tangent = np.tan(SEMI_Flare)
        self.assertEqual(case.feed_radius, FEED_RADIUS)
        self.assertEqual(case.aperture_radius, PUBLISHED_APERTURE_RADIUS)
        self.assertAlmostEqual(case.virtual_length, PUBLISHED_APERTURE_RADIUS / tangent)
        self.assertAlmostEqual(
            case.physical_length,
            (PUBLISHED_APERTURE_RADIUS - FEED_RADIUS) / tangent,
        )
        profile = linear_profile(case)
        self.assertAlmostEqual(profile(0.0), case.feed_radius)
        self.assertAlmostEqual(profile(case.physical_length), case.aperture_radius)
        midpoint = profile(case.physical_length / 2.0)
        self.assertAlmostEqual(
            midpoint,
            (case.feed_radius + case.aperture_radius) / 2.0,
        )

    def test_length_priority_endpoints_and_published_aperture_difference(self):
        case = geometry_cases()["length_priority"]
        tangent = np.tan(SEMI_Flare)
        self.assertEqual(case.virtual_length, PUBLISHED_VIRTUAL_LENGTH)
        self.assertAlmostEqual(case.aperture_radius, PUBLISHED_VIRTUAL_LENGTH * tangent)
        self.assertAlmostEqual(
            case.physical_length,
            PUBLISHED_VIRTUAL_LENGTH - FEED_RADIUS / tangent,
        )
        profile = linear_profile(case)
        self.assertAlmostEqual(profile(0.0), case.feed_radius)
        self.assertAlmostEqual(profile(case.physical_length), case.aperture_radius)
        self.assertNotAlmostEqual(case.aperture_radius, PUBLISHED_APERTURE_RADIUS)

    def test_quadrature_tags_preserve_distinct_series(self):
        self.assertEqual(quadrature_tag(None), "default")
        self.assertEqual(quadrature_tag(DEFAULT_FS_KWARGS), "default")
        self.assertEqual(quadrature_tag(QUICK_FS_KWARGS), "quick")
        custom = dict(QUICK_FS_KWARGS, nr=241)
        self.assertTrue(quadrature_tag(custom).startswith("q"))
        self.assertNotEqual(quadrature_tag(custom), quadrature_tag(QUICK_FS_KWARGS))
        self.assertEqual(quadrature_tag(custom), quadrature_tag(dict(custom)))

    def test_published_values_are_not_silently_identical(self):
        cases = geometry_cases()
        self.assertNotAlmostEqual(
            cases["aperture_priority"].virtual_length,
            cases["length_priority"].virtual_length,
        )
        self.assertNotAlmostEqual(
            cases["aperture_priority"].aperture_radius,
            cases["length_priority"].aperture_radius,
        )
        self.assertAlmostEqual(PUBLISHED_VIRTUAL_LENGTH / INCH, 8.2)
        self.assertAlmostEqual(PUBLISHED_APERTURE_RADIUS * 2.0 / INCH, 5.36)


if __name__ == "__main__":
    unittest.main()
