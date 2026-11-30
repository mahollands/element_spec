"""
Line selection, opacity and model spectra: regression against stored
reference models, and the behaviour of each stage (including caching)
"""
import json
import unittest

import numpy as np

from elspec.linelist import ModelError, available_ions, select_lines
from elspec.model import (
    MIN_CUTOFF_FWHM,
    TAU_CUTOFF,
    IonModel,
    combine_models,
    compute_opacity,
    cutoff_half_width,
    cutoff_logA,
    line_width,
    lorentzian,
)
from elspec.params import GlobalParams
from elspec.spectrum import Spectrum, vac_to_air
from tests import make_reference

G = GlobalParams()
X01 = (3900.0, 4000.0)


class TestReference(unittest.TestCase):
    """
    The models, line marks and tooltip texts match those stored in
    tests/data (see tests/make_reference.py)
    """
    def test_reference_cases(self):
        with open(make_reference.CASES_FILE) as F:
            cases = json.load(F)
        ref = np.load(make_reference.MODELS_FILE)
        for i, case in enumerate(cases):
            with self.subTest(case=case):
                im, M, positions, texts = make_reference.compute(case)
                np.testing.assert_array_equal([M.x[0], M.x[-1], len(M)], ref[f"{i}_grid"])
                # Stored as float32
                np.testing.assert_allclose(M.y, ref[f"{i}_y"], rtol=1e-6, atol=1e-30)
                np.testing.assert_allclose(positions, ref[f"{i}_marks"], rtol=1e-12)
                self.assertEqual(texts, list(ref[f"{i}_texts"]))
                self.assertEqual(im.n_lines, ref[f"{i}_nlines"])


class TestSelectLines(unittest.TestCase):
    def test_errors(self):
        with self.assertRaisesRegex(ModelError, "No atomic data"):
            select_lines("Xyz", X01, 10000, 0, 500)
        with self.assertRaisesRegex(ModelError, "No HeII lines"):
            select_lines("HeII", X01, 10000, 0, 500)

    def test_strongest_first_and_N(self):
        lines = select_lines("FeII", (3000, 6000), 10000, 0, 50)
        self.assertEqual(len(lines), 50)
        self.assertTrue(np.all(np.diff(lines["strength"]) <= 0))

    def test_wavelengths(self):
        rv = 100.0
        shift = np.sqrt((1 + rv / 2.998e5) / (1 - rv / 2.998e5))
        for wave, K_rest in [("vac", 3934.777), ("air", float(vac_to_air(3934.777)))]:
            with self.subTest(wave=wave):
                K = select_lines("CaII", X01, 10000, rv, 1, wave=wave).iloc[0]
                self.assertAlmostEqual(K.lam_rest, K_rest, places=2)
                self.assertAlmostEqual(K.lam, K_rest * shift, places=2)

    def test_temperature_dependence(self):
        # Excited lines strengthen relative to ground-state ones as T rises
        def ratio(Teff):
            lines = select_lines("FeI", (3800, 4500), Teff, 0, 2000)
            low = lines[lines.E_low == 0].strength.max()
            high = lines[lines.E_low > 20000].strength.max()
            return high / low
        self.assertGreater(ratio(10000), ratio(5000))

    def test_available_ions_ordered_by_ionnum(self):
        ions = available_ions()
        self.assertEqual(len(ions), len(set(ions)))
        self.assertEqual(ions[:4], ["HI", "HeI", "HeII", "LiI"])
        self.assertLess(ions.index("CaIV"), ions.index("ScI"))
        self.assertLess(ions.index("FeII"), ions.index("FeIII"))
        self.assertEqual(ions[-3:], ["BaII", "CH", "C2"])  # Molecules last


class TestOpacity(unittest.TestCase):
    def test_lorentzian_normalised(self):
        x = np.linspace(-2000, 2000, 2000001)
        area = np.sum(lorentzian(x, 0.0, 1.0)) * (x[1] - x[0])
        self.assertAlmostEqual(area, 1, places=3)

    def test_cutoff_logA(self):
        values = [-0.5, 0.0, 0.05, 2.0, 2.0000000001, 1.9999999999, -5.0]
        self.assertEqual([cutoff_logA(v) for v in values], [0, 0, 1, 2, 2, 2, -5])

    def test_cutoff_half_width(self):
        width = np.array([0.3, 0.3])
        d = cutoff_half_width(np.array([1e-6, 1.0]), width, 2.0)
        # Weak line: the minimum; strong line: optical depth TAU_CUTOFF there
        self.assertEqual(d[0], MIN_CUTOFF_FWHM * 0.3)
        tau = 100 * 1.0 * lorentzian(np.array([d[1]]), 0.0, 0.3)[0]
        self.assertAlmostEqual(tau / TAU_CUTOFF, 1, places=9)

    def test_window_matches_full_profiles(self):
        lines = select_lines("CaII", X01, 10000, 0, 500)
        xm, kappa = compute_opacity(X01, lines, 0.5, 5.0, 2)
        full = np.zeros_like(xm)
        half = cutoff_half_width(lines.strength.to_numpy(), line_width(lines.lam.to_numpy(), 0.5), 2)
        for lam, s, h in zip(lines.lam, lines.strength, half):
            inside = np.abs(xm - lam) <= h
            full[inside] += s * lorentzian(xm[inside], lam, line_width(lam, 0.5))
        np.testing.assert_allclose(kappa, full, rtol=1e-12, atol=0)

    def test_stronger_lines_extend_further(self):
        lines = select_lines("CaII", X01, 10000, 0, 500)
        K = lines.iloc[0].lam
        xm, k_lo = compute_opacity(X01, lines, 0.5, 5.0, 0)
        _, k_hi = compute_opacity(X01, lines, 0.5, 5.0, 4)
        i = np.argmin(np.abs(xm - (K - 20)))  # 20 Å from K (~65 FWHM)
        self.assertEqual(k_lo[i], 0)
        self.assertGreater(1e4 * k_hi[i], TAU_CUTOFF)

    def test_grid_resolves_lines(self):
        xm, _ = compute_opacity(X01, select_lines("CaII", X01, 10000, 0, 500), 0.1, 50.0, 0)
        self.assertLessEqual(np.max(np.diff(xm)), line_width(X01[1], 0.1) / 2 * 1.001)


class TestIonModel(unittest.TestCase):
    def test_defaults(self):
        im = IonModel("FeII")
        self.assertEqual((im.emission, im.logA, im.wl, im.N, im.include),
                         (False, 0.0, 0.5, 500, True))

    def test_stages_cached(self):
        im = IonModel("CaII", logA=1.2)
        M = im.model(X01, G)
        self.assertIs(im.model(X01, G), M)
        opacity = im._cache["opacity"]
        im.logA = 1.8  # Same whole dex: only the final stage recomputes
        M2 = im.model(X01, G)
        self.assertIs(im._cache["opacity"], opacity)
        self.assertLess(M2.y.min(), M.y.min())
        im.logA = 2.5  # Wider line cut-offs needed
        im.model(X01, G)
        self.assertIsNot(im._cache["opacity"], opacity)
        lines = im._cache["lines"]
        im.model(X01, GlobalParams(res=1.0, scale=3.0))  # res: builder only
        self.assertIs(im._cache["lines"], lines)

    def test_errors_cached_and_raised(self):
        im = IonModel("HeII")
        for _ in range(2):
            with self.assertRaises(ModelError):
                im.model(X01, G)
        self.assertIsNone(im.lines)

    def test_emission_linear_in_abundance(self):
        im = IonModel("HI", emission=True, logA=0.0)
        y0 = im.model((4000, 4400), G).y.copy()
        im.logA = 1.0
        # (FFT round-off leaves values of ~1e-23 far from the lines)
        np.testing.assert_allclose(im.model((4000, 4400), G).y, 10 * y0,
                                   rtol=1e-12, atol=1e-15 * y0.max())

    def test_copy_and_adopt_cache(self):
        im = IonModel("CaII")
        other = im.copy()
        other.model(X01, G)
        self.assertNotIn("model", im._cache)
        im.adopt_cache(other)
        self.assertIs(im.model(X01, G), other.model(X01, G))

    def test_dict_round_trip(self):
        im = IonModel("FeI", True, 2.5, 0.7, 300, include=False)
        new = IonModel.from_dict(im.to_dict())
        self.assertEqual(new.to_dict(), im.to_dict())


class TestCombine(unittest.TestCase):
    def test_absorption_multiplies_emission_adds(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        a1 = (IonModel("A"), Spectrum([1, 2, 3], [0.5, 0.5, 0.5]))
        a2 = (IonModel("B"), Spectrum([2, 3, 4], [0.5, 0.5, 0.5]))
        em = (IonModel("C", emission=True), Spectrum([3, 4], [1.0, 1.0]))
        np.testing.assert_allclose(combine_models([a1, a2, em], x),
                                   [0.5, 0.25, 1.25, 1.5])


if __name__ == "__main__":
    unittest.main()
