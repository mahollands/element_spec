"""
The window: models drawn for the parameters set, the saved ion set, the
session file, line marks and tooltips, and background calculation. Runs
offscreen (see helpers.qt_app).
"""
import contextlib
import io
import json
import os.path
import time
import unittest

import numpy as np

from elspec.constants import NO_DATA_RANGE
from elspec.model import IonModel
from elspec.params import GlobalParams
from elspec.spectrum import vac_to_air
from tests.helpers import (
    DATA_RANGE,
    TempDirTestCase,
    make_window,
    qt_app,
    set_ion,
    settle,
    wait,
)

DATA_X01 = (DATA_RANGE[0], DATA_RANGE[1] - 0.5)  # Of the synthetic data file
K_AIR, H_AIR = vac_to_air(np.array([3934.777, 3969.591]))


def ref(ion, logA=0.0, emission=False, wl=0.5, N=500, x01=DATA_X01, **g):
    """
    The model computed directly
    """
    return IonModel(ion, emission, logA, wl, N).model(x01, GlobalParams(**g))


def interp(M, x, fill=1.0):
    return np.interp(x, M.x, M.y, left=fill, right=fill)


class GuiTestCase(TempDirTestCase):
    @classmethod
    def setUpClass(cls):
        from matplotlib.backends.qt_compat import QtCore, QtWidgets
        cls.app = qt_app()
        cls.Qt = QtCore.Qt
        cls.QtWidgets = QtWidgets

    def setUp(self):
        super().setUp()
        self.windows = []

    def tearDown(self):
        for w in self.windows:
            w.close()
        super().tearDown()

    def window(self, *args, **kwargs):
        w = make_window(*args, **kwargs)
        self.windows.append(w)
        return w

    def red(self, w):
        return w.model_line.get_ydata()

    def blue(self, w):
        return w.combined_line.get_ydata()

    def items(self, w):
        return [w.saved_list.item(i).text() for i in range(w.saved_list.count())]


class TestModels(GuiTestCase):
    def test_red_is_the_model_for_the_parameters_set(self):
        cases = [
            dict(ion="CaII", logA=2.0, Teff=10000.0, rv=0.0, res=2.0, wave="air"),
            dict(ion="FeII", logA=3.0, wl=1.0, N=1000, Teff=7000.0, rv=50.0, res=1.0, wave="vac"),
            dict(ion="HI", emission=True, logA=1.0, Teff=20000.0),
        ]
        for case in cases:
            with self.subTest(case=case):
                w = self.window(**case)
                M = ref(**case)
                np.testing.assert_array_equal(w.model_line.get_xdata(), M.x)
                np.testing.assert_array_equal(
                    self.red(w), 1 + M.y if case.get("emission") else M.y)
                w.close()

    def test_global_changes_recompute_all(self):
        w = self.window()
        w.abundance.spin.setValue(2.0)
        w.save_current()
        set_ion(w, "FeII")
        w.abundance.spin.setValue(3.0)
        w.ion_spins["wl"].setValue(1.0)
        w.save_current()
        set_ion(w, "MgII")  # wl=1.0 carries over from FeII
        w.abundance.slider.setValue(w.abundance.slider.value() - 10)
        self.assertAlmostEqual(w.abundance.value(), -0.5)
        self.assertAlmostEqual(w.current.logA, -0.5)

        def blue_expected(**g):
            x = w.M.x
            return interp(ref("CaII", 2.0, **g), x) * interp(ref("FeII", 3.0, wl=1.0, **g), x)

        g = {}
        for name, value in [("Teff", 7000.0), ("rv", 50.0), ("res", 1.0)]:
            w.global_spins[name].setValue(value)
            g[name] = value
            np.testing.assert_array_equal(self.red(w), ref("MgII", -0.5, wl=1.0, **g).y)
            np.testing.assert_allclose(self.blue(w), blue_expected(**g))
        w.wave_box.setCurrentIndex(w.wave_box.findData("vac"))
        g["wave"] = "vac"
        np.testing.assert_array_equal(self.red(w), ref("MgII", -0.5, wl=1.0, **g).y)
        np.testing.assert_allclose(self.blue(w), blue_expected(**g))
        w.global_spins["scale"].setValue(0.9)
        np.testing.assert_allclose(self.red(w), 0.9 * ref("MgII", -0.5, wl=1.0, **g).y)
        np.testing.assert_allclose(self.blue(w), 0.9 * blue_expected(**g))
        self.assertAlmostEqual(w.ax.get_ylim()[1], 1.08)

    def test_combined_absorption_and_emission(self):
        w = self.window(logA=4.0)
        w.save_current()
        set_ion(w, "HI")
        w.emission_box.setChecked(True)
        w.save_current()
        w.emission_box.setChecked(False)
        set_ion(w, "MgII")
        x = w.M.x
        np.testing.assert_allclose(
            self.blue(w), interp(ref("CaII", 4.0), x) + interp(ref("HI", 0.0, True), x, 0.0))

    def test_no_lines_unknown_ion_and_recovery(self):
        w = self.window()
        set_ion(w, "HeII")
        self.assertIn("No HeII lines", w.status.currentMessage())
        self.assertFalse(w.model_line.get_visible() or w.save_button.isEnabled())
        set_ion(w, "Xyz")
        self.assertEqual(w.current.ion, "HeII")
        self.assertEqual(w.ion_box.currentText(), "HeII")
        set_ion(w, "CaII")
        self.assertTrue(w.model_line.get_visible() and w.save_button.isEnabled())

    def test_no_data(self):
        w = self.window(fnames=())
        self.assertIsNone(w.S)
        self.assertEqual(w.x01, NO_DATA_RANGE)
        self.assertEqual(w.ax.get_xlim(), NO_DATA_RANGE)
        self.assertIsNotNone(w.M)


class TestIons(GuiTestCase):
    def test_saved_ion_set(self):
        w = self.window()
        w.abundance.spin.setValue(2.0)
        w.save_current()
        set_ion(w, "FeII")
        w.abundance.spin.setValue(3.0)
        w.ion_spins["wl"].setValue(1.0)
        w.save_current()
        with open("session.json") as F:
            saved = [(d["ion"], d["logA"], d["wl"]) for d in json.load(F)["ions"]]
        self.assertEqual(saved, [("CaII", 2.0, 0.5), ("FeII", 3.0, 1.0)])

        # Switching to a saved ion loads it, and marks it as being edited
        set_ion(w, "CaII")
        self.assertEqual((w.abundance.value(), w.ion_spins["wl"].value()), (2.0, 0.5))
        self.assertTrue(self.items(w)[0].endswith("(editing)"))

        # Unticking FeII leaves nothing in blue (CaII is shown in red)
        w.saved_list.item(1).setCheckState(self.Qt.CheckState.Unchecked)
        self.assertFalse(w.combined_line.get_visible())
        with open("session.json") as F:
            self.assertIs(json.load(F)["ions"][1]["include"], False)
        w._set_all_saved(True)
        self.assertTrue(w.combined_line.get_visible())

        set_ion(w, "MgII")
        w.save_current()
        w.saved_list.setCurrentRow(0)
        w._edit_selected()
        self.assertEqual(w.current.ion, "CaII")
        w.abundance.spin.setValue(4.0)
        self.assertEqual(w.session.saved[0].logA, 2.0)  # Until saved
        w.save_current()
        self.assertEqual([im.logA for im in w.session.saved], [4.0, 3.0, 0.0])
        w.saved_list.setCurrentRow(2)
        w._remove_selected()
        self.assertEqual([im.ion for im in w.session.saved], ["CaII", "FeII"])

    def test_new_ions_start_at_default_abundance(self):
        w = self.window(ion="MgII", logA=2.5)
        w.save_current()
        w.abundance.spin.setValue(4.0)
        w.ion_spins["wl"].setValue(0.7)
        set_ion(w, "SiII")
        self.assertEqual((w.current.logA, w.abundance.value(), w.current.wl), (0.0, 0.0, 0.7))
        self.assertEqual(w.abundance.slider.value(), 100)
        np.testing.assert_array_equal(self.red(w), ref("SiII", 0.0, wl=0.7).y)
        w.emission_box.setChecked(True)
        w.abundance.spin.setValue(1.0)
        w.emission_box.setChecked(False)
        self.assertEqual(w.current.logA, 0.0)
        set_ion(w, "MgII")
        self.assertEqual((w.current.logA, w.abundance.value()), (2.5, 2.5))


class TestSessionFile(GuiTestCase):
    def test_not_created_unless_ions_saved(self):
        w = self.window(ion="FeII", Teff=8000.0)
        w.close()
        self.assertFalse(os.path.exists("session.json"))

    def test_restart_where_left_off(self):
        w = self.window(ion="MgII", logA=1.0, Teff=7000.0, rv=50.0, res=1.0)
        w.save_current()
        set_ion(w, "FeII")
        w.emission_box.setChecked(True)
        w.abundance.spin.setValue(3.3)
        w.ion_spins["wl"].setValue(0.9)
        w.ion_spins["N"].setValue(700)
        w.global_spins["scale"].setValue(0.8)
        w.close()
        with open("session.json") as F:
            d = json.load(F)
        self.assertEqual(d["globals"], {"Teff": 7000.0, "rv": 50.0, "res": 1.0, "dx": 5.0,
                                        "scale": 0.8, "wave": "air"})
        self.assertEqual(d["current"], {"ion": "FeII", "emission": True, "logA": 3.3,
                                        "wl": 0.9, "N": 700})

        w = self.window()
        self.assertEqual(w.global_params(), GlobalParams(7000.0, 50.0, 1.0, 5.0, 0.8, "air"))
        self.assertEqual([(im.ion, im.logA) for im in w.session.saved], [("MgII", 1.0)])
        self.assertEqual((w.ion_box.currentText(), w.emission_box.isChecked(),
                          w.abundance.value(), w.ion_spins["wl"].value(),
                          w.ion_spins["N"].value()), ("FeII", True, 3.3, 0.9, 700))
        np.testing.assert_allclose(
            self.red(w), 1 + 0.8 * ref("FeII", 3.3, True, 0.9, 700, Teff=7000.0, rv=50.0,
                                       res=1.0).y)
        self.assertAlmostEqual(w.ax.get_ylim()[1], 0.96)

    def test_starts_on_saved_initial_ion(self):
        w = self.window(logA=4.0)
        w.save_current()
        w.close()
        with open("session.json") as F:
            d = json.load(F)
        del d["current"]  # As in session files from older versions
        with open("session.json", "w") as F:
            json.dump(d, F)
        w = self.window()
        self.assertEqual((w.current.ion, w.abundance.value()), ("CaII", 4.0))


class TestLineMarks(GuiTestCase):
    def marks(self, w):
        return np.sort([seg[0][0] for seg in w.line_marks.get_segments()])

    def hover(self, w, lam):
        """
        Move the mouse to wavelength lam (mid-height), and return the tooltip
        text ('' if none)
        """
        from matplotlib.backend_bases import MouseEvent
        w.canvas.draw()
        px, py = w.ax.transData.transform((lam, 0.5 * w.ax.get_ylim()[1]))
        w.canvas.callbacks.process(
            "motion_notify_event", MouseEvent("motion_notify_event", w.canvas, px, py))
        wait(0.6)  # Qt hides tooltips after a short fade
        QToolTip = self.QtWidgets.QToolTip
        return QToolTip.text() if QToolTip.isVisible() else ""

    def check_marks_and_tooltips(self, background):
        w = self.window(ion="CaII", logA=2.0, background=background)
        m = self.marks(w)
        self.assertTrue(np.any(np.abs(m - K_AIR) < 0.05) and np.any(np.abs(m - H_AIR) < 0.05))
        tip = self.hover(w, K_AIR + 0.3)
        self.assertIn("3933.66 Å", tip)
        self.assertIn("log gf", tip)
        self.assertEqual(self.hover(w, 4300.0), "")

        w.global_spins["rv"].setValue(100.0)
        settle(w)
        shift = np.sqrt((1 + 100 / 2.998e5) / (1 - 100 / 2.998e5))
        self.assertTrue(np.any(np.abs(self.marks(w) - K_AIR * shift) < 0.05))
        self.assertIn("(rest 3933.66)", self.hover(w, K_AIR * shift))

        set_ion(w, "HeII")
        settle(w)
        self.assertEqual(len(self.marks(w)), 0)
        self.assertEqual(self.hover(w, 4100.0), "")

    def test_marks_and_tooltips(self):
        self.check_marks_and_tooltips(background=False)

    def test_marks_and_tooltips_background(self):
        self.check_marks_and_tooltips(background=True)

    def test_zoomed_in_tolerance(self):
        w = self.window(ion="CaII", logA=2.0, res=0.2)
        w.ax.set_xlim(3930, 3937)
        self.assertEqual(self.hover(w, K_AIR + 0.5), "")
        self.assertIn("3933.66", self.hover(w, K_AIR + 0.02))


class TestBackground(GuiTestCase):
    """
    Models computed in a background thread, using a slow case (no data, so
    1000-10000 Å, with many lines and several saved ions)
    """
    IONS = ["FeI", "FeII", "CaII", "MgII", "SiII", "TiII"]

    def setUp(self):
        super().setUp()
        w = self.window(fnames=(), N=3000)
        for ion in self.IONS:
            set_ion(w, ion)
            w.abundance.spin.setValue(2.0)
            w.save_current()
        w.close()

    def slow_window(self, background):
        return self.window(fnames=(), ion="NiII", logA=0.0, N=3000,
                           background=background)

    def blue_expected(self, w, **g):
        return np.prod([interp(ref(ion, 2.0, N=3000, x01=NO_DATA_RANGE, **g), w.M.x)
                        for ion in self.IONS], axis=0)

    def test_responsive_and_identical(self):
        from matplotlib.backends.qt_compat import QtCore

        def longest_freeze(w):
            """
            Longest gap between 10 ms timer ticks while Teff is changed
            """
            ticks = []
            timer = QtCore.QTimer()
            timer.setInterval(10)
            timer.timeout.connect(lambda: ticks.append(time.perf_counter()))
            timer.start()
            QtCore.QTimer.singleShot(50, lambda: w.global_spins["Teff"].setValue(7000.0))
            wait(0.1)
            settle(w)
            wait(0.05)
            timer.stop()
            return np.max(np.diff(ticks))

        w_sync = self.slow_window(background=False)
        freeze_sync = longest_freeze(w_sync)
        w_bg = self.slow_window(background=True)
        freeze_bg = longest_freeze(w_bg)
        self.assertLess(freeze_bg, freeze_sync / 3)
        np.testing.assert_array_equal(self.red(w_bg), self.red(w_sync))
        np.testing.assert_array_equal(self.blue(w_bg), self.blue(w_sync))
        np.testing.assert_array_equal(
            self.red(w_bg), ref("NiII", 0.0, N=3000, x01=NO_DATA_RANGE, Teff=7000.0).y)
        np.testing.assert_allclose(self.blue(w_bg), self.blue_expected(w_bg, Teff=7000.0))

    def test_changes_during_a_job_coalesced(self):
        w = self.slow_window(background=True)
        starts = []
        start_job = w._start_job

        def counting_start():
            starts.append(w.abundance.value())
            start_job()

        w._start_job = counting_start
        w.global_spins["Teff"].setValue(9000.0)  # Slow: all ions recompute
        self.assertTrue(w.busy)
        for _ in range(40):  # A fast slider drag
            w.abundance.slider.setValue(w.abundance.slider.value() + 1)
            self.app.processEvents()
        settle(w)
        self.assertLessEqual(len(starts), 4)
        np.testing.assert_array_equal(
            self.red(w), ref("NiII", w.abundance.value(), N=3000, x01=NO_DATA_RANGE,
                             Teff=9000.0).y)
        np.testing.assert_allclose(self.blue(w), self.blue_expected(w, Teff=9000.0))

        # Caches computed in the background were kept: a slider move is quick
        t0 = time.perf_counter()
        w.abundance.spin.setValue(w.abundance.value() + 0.2)
        settle(w)
        self.assertLess(time.perf_counter() - t0, 0.5)

        # Saving while a job runs saves the current parameters
        w.global_spins["Teff"].setValue(9500.0)
        w.save_current()
        settle(w)
        self.assertEqual(w.session.find(("NiII", False)).logA, w.current.logA)

    def test_failed_job(self):
        from elspec import jobs
        w = self.slow_window(background=True)
        compute = jobs.ModelJob._compute
        jobs.ModelJob._compute = lambda self: 1 / 0
        try:
            # The traceback is printed to stderr, for debugging
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                w.global_spins["rv"].setValue(10.0)
                settle(w)
        finally:
            jobs.ModelJob._compute = compute
        self.assertIn("failed: ZeroDivisionError", w.status.currentMessage())
        self.assertIn("Traceback", stderr.getvalue())
        self.assertFalse(w.busy)
        w.global_spins["rv"].setValue(0.0)
        settle(w)
        self.assertIn("lines", w.status.currentMessage())

    def test_busy_message_and_close_during_job(self):
        w = self.slow_window(background=True)
        w.global_spins["Teff"].setValue(6000.0)
        messages = set()
        while w.busy:
            self.app.processEvents()
            messages.add(w.status.currentMessage())
            time.sleep(0.005)
        self.assertIn("Computing...", messages)
        w.global_spins["Teff"].setValue(6500.0)
        t0 = time.perf_counter()
        w.close()
        self.assertLess(time.perf_counter() - t0, 0.5)


if __name__ == "__main__":
    unittest.main()
