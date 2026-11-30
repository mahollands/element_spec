"""
Shared test utilities: temporary working directories, a synthetic data file,
and building/driving the GUI window without displaying it.
"""
import os
import tempfile
import time
import unittest

import numpy as np

DATA_RANGE = (3800.0, 4500.0)  # Range of the synthetic data spectrum


def write_flat_spectrum(fname, x01=DATA_RANGE, step=0.5):
    """
    A flat (normalised) spectrum with uncertainties, as a text file
    """
    x = np.arange(x01[0], x01[1], step)
    np.savetxt(fname, np.column_stack([x, np.ones_like(x), np.full_like(x, 0.01)]))


class TempDirTestCase(unittest.TestCase):
    """
    Runs each test in a fresh temporary working directory (where session
    files are written), containing a synthetic spectrum 'data.dat'.
    """
    def setUp(self):
        self._old_cwd = os.getcwd()
        self._tmp = tempfile.TemporaryDirectory()
        os.chdir(self._tmp.name)
        write_flat_spectrum("data.dat")

    def tearDown(self):
        os.chdir(self._old_cwd)
        self._tmp.cleanup()


# .............................................................................
# GUI

def qt_app():
    """
    The QApplication, created on first use (offscreen unless told otherwise)
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from matplotlib.backends.qt_compat import QtWidgets
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def make_window(fnames=("data.dat",), session_file="session.json",
                background=False, ion=None, emission=False, logA=None,
                wave=None, **params):
    """
    A window as the program would create it, then with parameters set through
    the widgets (as a user would), and computed (see settle).
    """
    app = qt_app()
    from elspec.gui import ElementSpecWindow
    from elspec.params import GLOBAL_PARAMS, ION_PARAMS
    from elspec.session import Session
    from elspec.spectrum import Spectrum

    # The first calculation starts during construction, so the mode is set on
    # the class (and then on the instance, for later calculations)
    ElementSpecWindow.run_in_background = background
    w = ElementSpecWindow(Spectrum.from_files(list(fnames)),
                          Session.load(session_file))
    w.run_in_background = background
    ElementSpecWindow.run_in_background = True
    w.resize(1400, 800)
    w.show()
    app.processEvents()
    if wave is not None:
        w.wave_box.setCurrentIndex(w.wave_box.findData(wave))
    for spec in GLOBAL_PARAMS:
        if spec.name in params:
            w.global_spins[spec.name].setValue(params[spec.name])
    if ion is not None:
        set_ion(w, ion)
    if emission:
        w.emission_box.setChecked(True)
    for spec in ION_PARAMS:
        if spec.name in params:
            w.ion_spins[spec.name].setValue(params[spec.name])
    if logA is not None:
        w.abundance.spin.setValue(logA)
    settle(w)
    return w


def set_ion(w, ion):
    """
    Type an ion name into the ion box
    """
    w.ion_box.setCurrentText(ion)
    w._ion_changed()


def settle(w, timeout=120):
    """
    Process events until no model calculation is running or due
    """
    app = qt_app()
    t0 = time.perf_counter()
    while w.busy and time.perf_counter() - t0 < timeout:
        app.processEvents()
        time.sleep(0.002)
    app.processEvents()


def wait(seconds):
    """
    Process events for a while
    """
    app = qt_app()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        app.processEvents()
        time.sleep(0.005)
