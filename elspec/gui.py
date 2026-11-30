"""
The Qt interface: a matplotlib plot of the data with the current ion's model
(red) and the combined model of the saved ions (blue), plus controls for the
global and per-ion parameters and the saved ion set.
"""
import sys
import threading
import time

import matplotlib

matplotlib.use("QtAgg")
# A user matplotlibrc may enable LaTeX, which is slow and fails without a full
# TeX installation; plain text labels are all that is needed here.
matplotlib.rcParams["text.usetex"] = False
from matplotlib.backends.qt_compat import QtGui, QtWidgets, QtCore
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure

from .constants import NO_DATA_RANGE
from .jobs import ModelJob
from .lineid import LineMarks
from .linelist import available_ions
from .model import combine_models
from .params import GLOBAL_PARAMS, ION_PARAMS, LOGA, WAVE_OPTIONS, GlobalParams

Qt = QtCore.Qt
PANEL_WIDTH = 290
JOB_POLL_MS = 10  # How often to check whether a background job has finished
BUSY_MESSAGE_DELAY = 0.3  # [s] Show "Computing..." for jobs slower than this
MARK_Y = (0.93, 0.985)  # Vertical extent of line marks [axes fraction]
HOVER_PIXELS = 6  # Lines within this many pixels of the cursor are described


def make_spin(spec, value):
    """
    Spin box for a ParamSpec. Updates only on Enter/arrows, not per keystroke.
    """
    if spec.is_int:
        spin = QtWidgets.QSpinBox()
    else:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setDecimals(spec.decimals)
    spin.setRange(spec.minimum, spec.maximum)
    spin.setSingleStep(spec.step)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    spin.setToolTip(spec.tooltip)
    return spin


class blocked_signals:
    """
    Context manager to change widgets without triggering their callbacks
    """
    def __init__(self, *widgets):
        self.widgets = widgets

    def __enter__(self):
        for widget in self.widgets:
            widget.blockSignals(True)

    def __exit__(self, *exc):
        for widget in self.widgets:
            widget.blockSignals(False)


class AbundanceControl(QtWidgets.QWidget):
    """
    log10 abundance slider with a linked spin box for exact values (ranges
    from the LOGA ParamSpec). on_change(logA) is called when the user
    changes either.
    """
    def __init__(self, logA, on_change):
        super().__init__()
        self.on_change = on_change
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel(LOGA.label))

        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, round((LOGA.maximum - LOGA.minimum) / LOGA.step))
        layout.addWidget(self.slider, stretch=1)

        self.spin = make_spin(LOGA, logA)
        layout.addWidget(self.spin)

        self.set_value(logA)
        self.slider.valueChanged.connect(
            lambda i: self._changed(LOGA.minimum + i * LOGA.step))
        self.spin.valueChanged.connect(self._changed)

    def value(self):
        return self.spin.value()

    def set_value(self, logA):
        """
        Set both widgets, without calling on_change
        """
        with blocked_signals(self.slider, self.spin):
            self.spin.setValue(logA)
            self.slider.setValue(round((logA - LOGA.minimum) / LOGA.step))

    def _changed(self, logA):
        self.set_value(logA)
        self.on_change(self.value())


class ElementSpecWindow(QtWidgets.QMainWindow):
    """
    Main window. S is the (joined) data Spectrum, or None to show the models
    alone over NO_DATA_RANGE. session is the Session (global parameters,
    saved ions and current ion), which the window edits.

    Models are computed in a background thread, one job at a time. Changes
    made while a job is running are collected into a single follow-up job, so
    rapid changes (e.g. dragging the slider) never queue up.
    """
    # Set False to compute in the GUI thread (e.g. for testing/debugging)
    run_in_background = True

    def __init__(self, S, session):
        super().__init__()
        self.setWindowTitle("element_spec")
        self.S = S
        self.x01 = S.x01 if S is not None else NO_DATA_RANGE
        self.session = session

        self.M = None  # The current ion's most recently drawn model
        self._marks = None  # Its LineMarks, for hover tooltips

        self._job = None  # The running ModelJob
        self._job_started = 0.0
        self._job_pending = False  # Whether another job is needed after it
        self._job_timer = QtCore.QTimer(self)
        self._job_timer.setInterval(JOB_POLL_MS)
        self._job_timer.timeout.connect(self._check_job)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        layout.addLayout(self._build_plot_area(), stretch=1)
        controls = QtWidgets.QVBoxLayout()
        layout.addLayout(controls)
        controls.addWidget(self._build_global_panel())
        controls.addWidget(self._build_ion_panel())
        controls.addWidget(self._build_saved_panel(), stretch=1)
        self.status = self.statusBar()

        self._fill_saved_list()
        self.update_models()

    @property
    def current(self):
        """
        The IonModel being edited
        """
        return self.session.current

    # .........................................................................
    # Layout

    def _build_plot_area(self):
        area = QtWidgets.QVBoxLayout()
        self.fig = Figure(figsize=(10, 6), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        area.addWidget(NavigationToolbar2QT(self.canvas, self))
        area.addWidget(self.canvas, stretch=1)
        self.abundance = AbundanceControl(self.current.logA, self._logA_changed)
        area.addWidget(self.abundance)

        self.ax = self.fig.add_subplot()
        if self.S is not None:
            self.ax.plot(self.S.x, self.S.y, c="grey", drawstyle="steps-mid",
                         zorder=1)
        (self.combined_line,) = self.ax.plot([], [], "C0-", zorder=2)
        (self.model_line,) = self.ax.plot([], [], "r-", zorder=3)
        # Marks for the current ion's lines: x in data, y in axes coordinates
        self.line_marks = LineCollection(
            [], colors="r", linewidths=0.5, zorder=4,
            transform=self.ax.get_xaxis_transform())
        self.ax.add_collection(self.line_marks, autolim=False)
        self.canvas.mpl_connect("motion_notify_event", self._on_hover)
        self.ax.set_xlabel(r"Wavelength [Å]")
        self.ax.set_ylabel(r"Normalised flux")
        self.ax.set_xlim(*self.x01)
        self.ax.set_ylim(0, 1.2 * self.session.globals.scale)
        return area

    def _build_global_panel(self):
        box = QtWidgets.QGroupBox("All ions")
        box.setFixedWidth(PANEL_WIDTH)
        form = QtWidgets.QFormLayout(box)
        g = self.session.globals

        self.wave_box = QtWidgets.QComboBox()
        for text, wave in WAVE_OPTIONS:
            self.wave_box.addItem(text, wave)
        self.wave_box.setCurrentIndex(self.wave_box.findData(g.wave))
        self.wave_box.setToolTip(
            "Wavelength convention of the models (should match the data)")
        self.wave_box.currentIndexChanged.connect(self._global_changed)
        form.addRow("Wavelengths", self.wave_box)

        self.global_spins = {}
        for spec in GLOBAL_PARAMS:
            spin = make_spin(spec, getattr(g, spec.name))
            spin.valueChanged.connect(self._global_changed)
            self.global_spins[spec.name] = spin
            form.addRow(spec.label, spin)
        return box

    def _build_ion_panel(self):
        box = QtWidgets.QGroupBox("Current ion (red)")
        box.setFixedWidth(PANEL_WIDTH)
        form = QtWidgets.QFormLayout(box)

        self.ion_box = QtWidgets.QComboBox()
        self.ion_box.setEditable(True)
        self.ion_box.addItems(available_ions())
        self.ion_box.setInsertPolicy(QtWidgets.QComboBox.InsertPolicy.NoInsert)
        completer = self.ion_box.completer()
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setCompletionMode(
            QtWidgets.QCompleter.CompletionMode.PopupCompletion)
        self.ion_box.setCurrentText(self.current.ion)
        self.ion_box.lineEdit().editingFinished.connect(self._ion_changed)
        self.ion_box.activated.connect(self._ion_changed)
        form.addRow("Ion", self.ion_box)

        self.emission_box = QtWidgets.QCheckBox("Emission lines")
        self.emission_box.setChecked(self.current.emission)
        self.emission_box.toggled.connect(self._emission_changed)
        form.addRow(self.emission_box)

        self.ion_spins = {}
        for spec in ION_PARAMS:
            spin = make_spin(spec, getattr(self.current, spec.name))
            spin.valueChanged.connect(
                lambda value, name=spec.name: self._ion_param_changed(name, value))
            self.ion_spins[spec.name] = spin
            form.addRow(spec.label, spin)

        self.save_button = QtWidgets.QPushButton("Save to ion set")
        self.save_button.setToolTip(
            "Add the current ion to the saved ions (or update it if already saved)")
        self.save_button.clicked.connect(self.save_current)
        form.addRow(self.save_button)
        return box

    def _build_saved_panel(self):
        box = QtWidgets.QGroupBox("Saved ions (blue)")
        box.setFixedWidth(PANEL_WIDTH)
        layout = QtWidgets.QVBoxLayout(box)

        self.saved_list = QtWidgets.QListWidget()
        self.saved_list.setToolTip(
            "Tick to include in the blue model. Double-click to edit.")
        self.saved_list.itemChanged.connect(self._saved_item_changed)
        self.saved_list.itemDoubleClicked.connect(
            lambda item: self._edit(self._saved_index(item)))
        layout.addWidget(self.saved_list)

        buttons = QtWidgets.QGridLayout()
        layout.addLayout(buttons)
        for i, (text, slot) in enumerate([
            ("All", lambda: self._set_all_saved(True)),
            ("None", lambda: self._set_all_saved(False)),
            ("Edit", self._edit_selected),
            ("Remove", self._remove_selected),
        ]):
            button = QtWidgets.QPushButton(text)
            button.clicked.connect(slot)
            buttons.addWidget(button, i // 2, i % 2)
        return box

    # .........................................................................
    # Parameters

    def global_params(self):
        """
        The GlobalParams set in the widgets
        """
        values = {name: spin.value() for name, spin in self.global_spins.items()}
        return GlobalParams(wave=self.wave_box.currentData(), **values)

    def _logA_changed(self, logA):
        self.current.logA = logA
        self.update_models()

    def _global_changed(self, *_):
        self.session.globals = self.global_params()
        self.ax.set_ylim(0, 1.2 * self.session.globals.scale)
        self.update_models()

    def _ion_param_changed(self, name, value):
        setattr(self.current, name, value)
        self.update_models()

    def _ion_changed(self, *_):
        ion = self.ion_box.currentText().strip()
        if ion == self.current.ion:
            return
        if ion not in available_ions():
            self.status.showMessage(f"No atomic data for '{ion}'")
            self.ion_box.setCurrentText(self.current.ion)
            return
        self._switch_current(ion, self.current.emission)

    def _emission_changed(self, emission):
        self._switch_current(self.current.ion, emission)

    def _switch_current(self, ion, emission):
        self.session.switch_current(ion, emission)
        self._current_replaced()

    def _edit(self, i):
        """
        Make saved ion i the current one
        """
        self.session.edit(i)
        self._current_replaced()

    def _current_replaced(self):
        """
        Show the current ion's parameters in the widgets, and its model
        """
        im = self.current
        with blocked_signals(self.ion_box, self.emission_box,
                             *self.ion_spins.values()):
            self.ion_box.setCurrentText(im.ion)
            self.emission_box.setChecked(im.emission)
            for name, spin in self.ion_spins.items():
                spin.setValue(getattr(im, name))
        self.abundance.set_value(im.logA)
        self._fill_saved_list()
        self.update_models()

    # .........................................................................
    # Models

    @property
    def busy(self):
        """
        Whether models are being computed (or are due to be)
        """
        return self._job is not None or self._job_pending

    def update_models(self):
        """
        Recompute (where needed) and redraw the current and saved models.
        If a job is already running, another follows it with the parameters
        as they are then.
        """
        self._job_pending = True
        if self._job is None:
            self._start_job()

    def _start_job(self):
        self._job_pending = False
        self._job = ModelJob(self.current, self.session.shown_saved(), self.x01,
                             self.session.globals)
        self._job_started = time.perf_counter()
        if self.run_in_background:
            threading.Thread(target=self._job.run, daemon=True).start()
            self._job_timer.start()
        else:
            self._job.run()
            self._finish_job()

    def _check_job(self):
        if self._job.done.is_set():
            self._job_timer.stop()
            self._finish_job()
        elif time.perf_counter() - self._job_started > BUSY_MESSAGE_DELAY:
            self.status.showMessage("Computing...")

    def _finish_job(self):
        job, self._job = self._job, None
        if job.error is not None:
            print(job.error, file=sys.stderr)
            self.status.showMessage(
                "Model calculation failed: " + job.error.strip().splitlines()[-1])
        else:
            job.adopt_caches()
            self._draw(job.result)
        # Results are drawn even if parameters have since changed, which gives
        # feedback during e.g. slider drags; the follow-up job catches up.
        if self._job_pending:
            self._start_job()

    def _draw(self, result):
        """
        Show a ModelResult: the current ion in red, the saved ions combined
        in blue
        """
        scale = self.session.globals.scale
        M = self.M = result.M
        if M is not None:
            y = M.y * scale
            self.model_line.set_data(M.x, 1 + y if result.current.emission else y)
            messages = [f"{result.current.label}: {result.current.n_lines} lines, "
                        f"{len(M)} px"]
        else:
            messages = [result.current_error]
        self.model_line.set_visible(M is not None)
        self.save_button.setEnabled(M is not None)
        self._set_marks(result)

        if result.combined:
            x = M.x if M is not None else result.combined[0][1].x
            self.combined_line.set_data(x, combine_models(result.combined, x) * scale)
        self.combined_line.set_visible(bool(result.combined))

        messages += [f"{label} has no lines in range" for label in result.skipped]
        messages.append(f"{len(result.combined)} saved ions shown")
        messages.append(f"{result.elapsed:.2f} s")
        self.status.showMessage(" | ".join(messages))
        self.canvas.draw_idle()

    # .........................................................................
    # Line marks and tooltips

    def _set_marks(self, result):
        """
        Mark the visible lines of the current ion's model, and keep them for
        hover tooltips
        """
        if result.M is None or result.current.lines is None:
            self._marks = None
            positions = []
        else:
            self._marks = LineMarks(result.current, result.M, result.g)
            positions = self._marks.positions()
        self.line_marks.set_segments(
            [[(x, MARK_Y[0]), (x, MARK_Y[1])] for x in positions])

    def _on_hover(self, event):
        """
        Tooltip describing the current ion's lines near the cursor
        """
        text = None
        if event.inaxes is self.ax and self._marks is not None:
            x0, x1 = self.ax.get_xlim()
            per_pixel = abs(x1 - x0) / max(self.ax.bbox.width, 1)
            text = self._marks.describe_near(event.xdata, HOVER_PIXELS * per_pixel)
        if text is None:
            QtWidgets.QToolTip.hideText()
        else:
            QtWidgets.QToolTip.showText(QtGui.QCursor.pos(), text, self.canvas)

    # .........................................................................
    # Saved ions

    def _fill_saved_list(self):
        with blocked_signals(self.saved_list):
            self.saved_list.clear()
            for i, im in enumerate(self.session.saved):
                editing = im.key == self.current.key
                text = f"{im.label}   log A={im.logA:.2f}"
                item = QtWidgets.QListWidgetItem(
                    text + ("  (editing)" if editing else ""))
                item.setData(Qt.ItemDataRole.UserRole, i)
                item.setToolTip(f"Lorentz FWHM={im.wl} Å, N={im.N}")
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked if im.include else Qt.CheckState.Unchecked)
                if editing:
                    # Shown in red instead, so not part of the blue model
                    font = item.font()
                    font.setItalic(True)
                    item.setFont(font)
                    item.setForeground(QtGui.QColor("grey"))
                self.saved_list.addItem(item)

    @staticmethod
    def _saved_index(item):
        return item.data(Qt.ItemDataRole.UserRole)

    def _selected_index(self):
        item = self.saved_list.currentItem()
        if item is None:
            self.status.showMessage("Select a saved ion first")
            return None
        return self._saved_index(item)

    def _saved_item_changed(self, item):
        im = self.session.saved[self._saved_index(item)]
        im.include = item.checkState() == Qt.CheckState.Checked
        # The list already shows the change (and must not be rebuilt from
        # within its own signal)
        self._saved_set_changed(refill=False)

    def _set_all_saved(self, include):
        self.session.set_all_included(include)
        self._saved_set_changed()

    def _edit_selected(self):
        i = self._selected_index()
        if i is not None:
            self._edit(i)

    def _remove_selected(self):
        i = self._selected_index()
        if i is None:
            return
        im = self.session.remove(i)
        self._saved_set_changed()
        self.status.showMessage(f"Removed {im.label} from the saved ions")

    def save_current(self):
        """
        Add the current ion to the saved ions, replacing any saved version
        """
        im = self.session.save_current()
        self._saved_set_changed()
        self.status.showMessage(
            f"Saved {im.label} (log A={im.logA:.2f}) to {self.session.fname}")

    def _saved_set_changed(self, refill=True):
        if refill:
            self._fill_saved_list()
        self.session.write()
        self.update_models()

    def closeEvent(self, event):
        # Any running job is abandoned (its thread is a daemon)
        self._job_timer.stop()
        self._job_pending = False
        # Keep the parameters for next time, but don't create a session file
        # if nothing was ever saved
        if self.session.in_use:
            self.session.write()
        super().closeEvent(event)


def run_gui(S, session):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    window = ElementSpecWindow(S, session)
    window.resize(1400, 800)
    window.show()
    return app.exec()
