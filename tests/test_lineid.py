"""
Line identification: depth estimates, which lines are marked, and the
tooltip descriptions
"""
import unittest

import numpy as np
import pandas as pd

from elspec.lineid import (
    GAUSS_FWHM_AREA,
    LineMarks,
    mark_positions,
    predicted_depth,
    visible_lines,
)
from elspec.linelist import select_lines
from elspec.model import IonModel
from elspec.params import GlobalParams
from elspec.spectrum import vac_to_air

X01 = (3850.0, 4100.0)
K_AIR, H_AIR = vac_to_air(np.array([3934.777, 3969.591]))


def marks_for(ion, logA, x01=X01, emission=False, **g):
    im = IonModel(ion, emission, logA)
    g = GlobalParams(**g)
    return LineMarks(im, im.model(x01, g), g)


class TestDepths(unittest.TestCase):
    def test_thin_unresolved_limit(self):
        lines = select_lines("CaII", X01, 10000, 0, 500)
        W = 1e-6 * lines.strength.to_numpy()
        d = predicted_depth(lines, -6, 0.5, 2.0)
        np.testing.assert_allclose(d, W / (GAUSS_FWHM_AREA * 2.0), rtol=1e-6)

    def test_saturation_limited(self):
        lines = select_lines("CaII", X01, 10000, 0, 500)
        self.assertLessEqual(predicted_depth(lines, 8, 0.5, 0.01).max(), 1.0)

    def test_matches_model_for_isolated_line(self):
        # A weak isolated line: the estimate agrees with the model's depth
        im = IonModel("CaII", logA=-1)
        g = GlobalParams()
        M = im.model(X01, g)
        visible = visible_lines(im.lines, im.logA, im.wl, g.res, M)
        K = visible.iloc[0]
        self.assertAlmostEqual(K.depth, 1 - M.interp(K.lam), delta=0.1 * K.depth)

    def test_min_depth(self):
        im = IonModel("FeII", logA=4)
        M = im.model(X01, GlobalParams())
        visible = visible_lines(im.lines, 4, 0.5, 2.0, M, min_depth=0.05)
        self.assertTrue(len(visible) > 0 and visible.depth.min() >= 0.05)


class TestMarks(unittest.TestCase):
    def test_ca_h_and_k(self):
        positions = marks_for("CaII", 2).positions()
        for line in (K_AIR, H_AIR):
            self.assertTrue(np.any(np.abs(positions - line) < 0.05))

    def test_rv_shift(self):
        shift = np.sqrt((1 + 100 / 2.998e5) / (1 - 100 / 2.998e5))
        positions = marks_for("CaII", 2, rv=100.0).positions()
        self.assertTrue(np.any(np.abs(positions - K_AIR * shift) < 0.05))

    def test_more_marks_at_higher_abundance(self):
        self.assertGreater(len(marks_for("FeII", 4).positions()),
                           len(marks_for("FeII", 2).positions()))

    def test_separated_and_limited(self):
        marks = marks_for("FeII", 4)
        positions = marks.positions()
        self.assertTrue(np.all(np.diff(np.sort(positions)) > 1.0))  # res/2
        self.assertEqual(len(marks.positions(max_marks=3)), 3)

    def test_mark_positions_greedy(self):
        visible = pd.DataFrame({"lam": [4000.0, 4000.5, 4002.0]})  # Strongest first
        np.testing.assert_array_equal(mark_positions(visible, 2.0), [4000.0, 4002.0])


class TestDescriptions(unittest.TestCase):
    def test_near_k(self):
        text = marks_for("CaII", 2).describe_near(K_AIR + 0.3, 0.0)
        self.assertIn("CaII (air wavelengths), feature depth", text)
        self.assertIn("3933.66 Å", text)
        self.assertIn("E_low = 0.00 eV", text)
        self.assertNotIn("rest", text)

    def test_far_from_lines(self):
        self.assertIsNone(marks_for("CaII", 2).describe_near(4050.0, 0.0))

    def test_tolerance(self):
        marks = marks_for("CaII", 2, res=0.2)
        self.assertIsNone(marks.describe_near(K_AIR + 0.5, 0.0))
        self.assertIsNotNone(marks.describe_near(K_AIR + 0.5, 1.0))

    def test_rest_wavelength_with_rv(self):
        shift = np.sqrt((1 + 100 / 2.998e5) / (1 - 100 / 2.998e5))
        text = marks_for("CaII", 2, rv=100.0).describe_near(K_AIR * shift, 0.0)
        self.assertIn("(rest 3933.66)", text)

    def test_vacuum(self):
        text = marks_for("CaII", 2, wave="vac").describe_near(3934.78, 0.0)
        self.assertIn("(vac wavelengths)", text)
        self.assertIn("3934.78 Å", text)

    def test_emission_height(self):
        marks = marks_for("HI", 8, x01=(4000, 4400), emission=True)
        text = marks.describe_near(float(vac_to_air(4341.69)), 0.0)
        self.assertIn("feature height", text)
        self.assertIn("4340.4", text)


if __name__ == "__main__":
    unittest.main()
