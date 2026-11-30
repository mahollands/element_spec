"""
Spectrum: reading files, joining, interpolation, convolution, and the
wavelength utilities
"""
import unittest

import numpy as np

from elspec.spectrum import Spectrum, convolve_gaussian, logarange, vac_to_air
from tests.helpers import TempDirTestCase

# np.trapz was renamed np.trapezoid in numpy 2
trapezoid = getattr(np, "trapezoid", None) or np.trapz


class TestFromTxt(TempDirTestCase):
    def write(self, fname, text):
        with open(fname, "w") as F:
            F.write(text)
        return fname

    def test_plain_columns(self):
        S = Spectrum.from_txt("data.dat")
        self.assertEqual(S.x01, (3800.0, 4499.5))
        self.assertTrue(np.all(S.y == 1.0))

    def test_comments_headers_and_first_row_kept(self):
        fname = self.write("h.txt", "# comment\nwave flux err\n# more\n"
                           "4000 0.5 0.1\n\n4001 0.6 0.1  # note\n")
        S = Spectrum.from_txt(fname)
        np.testing.assert_array_equal(S.x, [4000, 4001])
        np.testing.assert_array_equal(S.y, [0.5, 0.6])

    def test_csv(self):
        S = Spectrum.from_txt(self.write("a.csv", "lam,flux\n4000,1\n4001,2\n"))
        np.testing.assert_array_equal(S.y, [1, 2])

    def test_ragged_rows_and_sorting(self):
        S = Spectrum.from_txt(self.write("r.txt", "4002 3 0.1\n4000 1\n4001 2 0.1\n"))
        np.testing.assert_array_equal(S.x, [4000, 4001, 4002])
        np.testing.assert_array_equal(S.y, [1, 2, 3])

    def test_non_finite_rows_removed(self):
        S = Spectrum.from_txt(self.write("n.txt", "4000 1\n4001 nan\n4002 3\n"))
        np.testing.assert_array_equal(S.x, [4000, 4002])

    def test_errors(self):
        for text, message in [("", "no numeric data"),
                              ("4000\n4001\n", "two columns"),
                              ("4000 1\nabc def\n", "non-numeric")]:
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, message):
                    Spectrum.from_txt(self.write("bad.txt", text))


class TestFromFiles(TempDirTestCase):
    def test_no_files(self):
        self.assertIsNone(Spectrum.from_files([]))

    def test_join_sorted(self):
        np.savetxt("red.dat", [[5000, 2], [5001, 2]])
        S = Spectrum.from_files(["red.dat", "data.dat"])
        self.assertEqual(S.x01, (3800.0, 5001.0))
        self.assertTrue(np.all(np.diff(S.x) > 0))

    def test_missing_files_listed(self):
        with self.assertRaisesRegex(FileNotFoundError, "a.dat, b.dat"):
            Spectrum.from_files(["a.dat", "data.dat", "b.dat"])

    def test_unreadable_file_named(self):
        with open("bad.txt", "w") as F:
            F.write("nothing here\n")
        with self.assertRaisesRegex(ValueError, "bad.txt"):
            Spectrum.from_files(["bad.txt"])


class TestSpectrum(unittest.TestCase):
    def test_arithmetic_and_indexing(self):
        S = Spectrum([1, 2, 3], 2.0)
        np.testing.assert_array_equal((S * 3).y, [6, 6, 6])
        np.testing.assert_array_equal((1 + S).y, [3, 3, 3])
        self.assertEqual(len(S[1:]), 2)

    def test_interp(self):
        S = Spectrum([1, 2], [0, 1])
        np.testing.assert_array_equal(S.interp([0, 1.5, 3]), [0, 0.5, 1])
        np.testing.assert_array_equal(S.interp([0, 3], left=9, right=8), [9, 8])


class TestConvolution(unittest.TestCase):
    def gaussian_line(self, x, depth=0.5, x0=4000.0, sigma=0.2):
        return 1 - depth * np.exp(-0.5 * ((x - x0) / sigma) ** 2)

    def test_zero_width_unchanged(self):
        y = np.random.default_rng(1).random(50)
        np.testing.assert_array_equal(convolve_gaussian(np.arange(50.0), y, 0), y)

    def test_flat_unchanged(self):
        x = logarange(3900, 4100, 40000)
        np.testing.assert_allclose(convolve_gaussian(x, np.ones_like(x), 2.0), 1)

    def test_equivalent_width_conserved_and_width_matches(self):
        # Uniform and non-uniform (log-spaced) grids
        for x in [np.arange(3950, 4050, 0.01), logarange(3950, 4050, 400000)]:
            y = self.gaussian_line(x)
            yc = Spectrum(x, y).convolve_gaussian(2.0).y
            W, Wc = trapezoid(1 - y, x), trapezoid(1 - yc, x)
            self.assertAlmostEqual(Wc / W, 1, places=4)
            # Convolved Gaussian: sigma^2 adds
            sigma = np.sqrt(0.2**2 + (2.0 / 2.3548200450309493) ** 2)
            self.assertAlmostEqual((1 - yc).max(), W / (np.sqrt(2 * np.pi) * sigma), places=4)

    def test_unsorted_input(self):
        x = np.arange(3950, 4050, 0.05)
        y = self.gaussian_line(x)
        order = np.random.default_rng(2).permutation(len(x))
        yc = convolve_gaussian(x[order], y[order], 1.0)
        np.testing.assert_allclose(yc, convolve_gaussian(x, y, 1.0)[order])


class TestWavelengths(unittest.TestCase):
    def test_vac_to_air(self):
        # Ca II K: 3934.777 (vacuum) is 3933.66 in air
        self.assertAlmostEqual(float(vac_to_air(3934.777)), 3933.66, places=2)

    def test_logarange(self):
        x = logarange(4000, 5000, 1e4)
        np.testing.assert_allclose(x[1:] / np.diff(x), 1e4, rtol=1e-3)
        self.assertAlmostEqual(x[0], 4000)
        self.assertLess(x[-1], 5000)


if __name__ == "__main__":
    unittest.main()
