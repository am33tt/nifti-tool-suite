"""Scan Correction: the five-step chain from raw scan to binary volume.

The left panel holds the choice of steps and their settings, the tab the run
buttons and one plot per step. The work is done by niftitool.core.ctchain,
which streams the volume from disk and writes every intermediate result next
to its input, so the loaded volume is never changed.
"""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
    QMessageBox, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget,
)

from ..config import ACCENT, BG, BORDER, ERR, PANEL, PANEL2, TEXT, TEXT_DIM
from ..deps import HAS_MPL
from .controls import _field_row, _hint, _ToolPanel
from .figure_viewer import click_hint, enable_click_to_enlarge
from .widgets import CollapsibleSection, styled_btn, styled_entry

#: Plot key and selector label, in step order.
CHAIN_PLOTS = (
    ("axial", "Axial"),
    ("depth", "Depth"),
    ("rings", "Rings"),
    ("slices", "Before / after"),
    ("surface", "Near surface"),
    ("binary", "Binary"),
)

#: (settings field, label, kind). kind: int, float, a list length, or
#: 'optional float' for fields that may stay empty.
CHAIN_FIELDS = {
    1: (("factor", "Factor", "int"),),
    2: (("corner", "Air corner (vox)", "int"),
        ("centre_half", "Centre box (vox)", "int"),
        ("stride", "Sample stride", "int"),
        ("smooth_z", "Smooth z (slices)", "int"),
        ("crop", "Crop x0,x1,y0,y1", "list4")),
    3: (("ref_depth_mm", "Reference depth", "float"),
        ("min_bin_voxels", "Samples per bin", "int"),
        ("air", "Air level", "optional float"),
        ("ring_step", "Ring slice step", "int"),
        ("ring_deep_mm", "Ring min. depth", "float"),
        ("ring_centre_near", "Near x,y,span", "list3"),
        ("ring_centre", "Impose centre x,y", "list2")),
    4: (("porosity", "Fraction below", "float"),
        ("deep_mm", "Interior depth", "optional float")),
    5: (("threshold", "Threshold", "optional float"),
        ("min_keep_mm3", "Keep above (mm³)", "float"),
        ("cube", "Centre cube (vox)", "int")),
}

CHAIN_CHECKS = {
    2: (("legacy_smoothing", "Median smoothing only (older runs)", False),),
    3: (("rings", "Correct rings", True),
        ("remove_background", "Set background to 0", True),
        ("fit_only", "Fit only, write no volume", False)),
    5: (("remove_floating", "Remove floating pieces", True),),
}

CHAIN_HINTS = {
    1: "Averages blocks of voxels. Skip it if the scan is already binned or "
       "to work at the native resolution.",
    2: "Removes the grey-value steps of a scan stacked from several "
       "acquisitions.",
    3: "Beam hardening against depth, rings about the scanner axis.",
    4: "The fraction must come from a reference specimen: 0.409 means that "
       "40.9 % of the interior is not load-bearing.",
    5: "Empty threshold: the value of step 4 is used.",
}

_SELECTOR_QSS = (
    f"QPushButton {{ background: transparent; color: {TEXT_DIM}; border: none; "
    f"padding: 4px 10px; font-weight: 600; min-width: 0px; "
    f"border-bottom: 2px solid transparent; }}"
    f"QPushButton:hover {{ color: {TEXT}; }}"
    f"QPushButton:disabled {{ color: #C9BDA6; }}"
    f"QPushButton:checked {{ color: {ACCENT}; border-bottom: 2px solid {ACCENT}; }}"
)


def _parse(text, kind, label):
    """Field text to a setting; raises ValueError naming the field."""
    text = text.strip()
    if not text:
        if kind.startswith("optional") or kind.startswith("list"):
            return None
        raise ValueError(f"'{label}' is empty.")
    try:
        if kind.startswith("list"):
            values = [float(v) for v in text.replace(";", ",").split(",") if v.strip()]
            if kind != "list" and len(values) != int(kind[4:]):
                raise ValueError
            return values
        value = float(text)
        if kind == "int":
            if value != int(value):
                raise ValueError
            return int(value)
        return value
    except ValueError:
        want = {"int": "a whole number", "list": "numbers separated by commas"}.get(
            kind, f"{kind[4:]} numbers separated by commas" if kind.startswith("list")
            else "a number")
        raise ValueError(f"'{label}' must be {want}, not '{text}'.") from None


def _show_value(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ", ".join(f"{v:g}" for v in value)
    return f"{value:g}" if isinstance(value, float) else str(value)


class ScanCorrectionMixin:
    """Adds the Scan Correction panel and tab to :class:`NiftiApp`."""

    # --- left panel ----------------------------------------------------

    def _build_scan_correction_panel(self):
        from ..core.ctchain import ChainSettings, STEPS
        defaults = ChainSettings()
        sec = _ToolPanel("🧱  Scan Correction")
        self._tool_panels["scan_correction"] = sec
        lay = sec.content_layout
        lay.addWidget(_hint(
            "Raw scan to binary volume in five steps, for scans where stacked "
            "acquisitions, rings and beam hardening hide a small grey-value "
            "difference. Works on the file on disk; every step writes a new "
            "file.", sec.content))
        lay.addWidget(styled_btn(sec.content, "Suggest from scan",
                                 self._do_chain_suggest, small=True),
                      alignment=Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(_hint(
            "Fits the sizes below to this scan's voxels and shape. The defaults "
            "suit a 40 mm prism at 50 µm.", sec.content))

        self._chain_entries, self._chain_checks, self._chain_steps = {}, {}, {}

        def check(parent, label, on):
            box = QCheckBox(label, parent)
            box.setChecked(on)
            box.setFont(QFont("Segoe UI", 9))
            box.setStyleSheet(f"color: {TEXT}; background-color: transparent;")
            return box

        def section(title):
            box = CollapsibleSection(sec.content, title, start_open=False)
            # Labels are frames too; the border belongs to the box alone.
            box.content.setObjectName("chainBox")
            box.content.setStyleSheet(
                f"QFrame#chainBox {{ background-color: {PANEL}; "
                f"border: 1px solid {BORDER}; }}")
            return box

        def entry(parent, name, label, kind, layout):
            wide = kind.startswith("list")
            e = styled_entry(parent, width=15 if wide else 9)
            e.setText(_show_value(getattr(defaults, name)))
            if kind.startswith("optional") or wide:
                e.setPlaceholderText("auto" if name != "crop" else "none")
            self._chain_entries[name] = (e, label, kind)
            layout.addWidget(_field_row(parent, label, e, label_width=122))

        for n, (_cmd, title) in STEPS.items():
            on = check(sec.content, f"{n}. {title}", True)
            on.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            lay.addWidget(on)
            self._chain_steps[n] = on
            box = section("Settings")
            box.content_layout.addWidget(_hint(CHAIN_HINTS[n], box.content))
            for name, label, kind in CHAIN_FIELDS[n]:
                entry(box.content, name, label, kind, box.content_layout)
            for name, label, state in CHAIN_CHECKS.get(n, ()):
                c = check(box.content, label, state)
                self._chain_checks[name] = c
                box.content_layout.addWidget(c)
            if n == 3:
                for name, label, items in (
                        ("method", "Method", ("mode_edt", "poly_frame")),
                        ("corrected_dtype", "Output dtype",
                         ("auto", "int16", "float32"))):
                    combo = QComboBox(box.content)
                    combo.addItems(items)
                    self._chain_entries[name] = (combo, label, "combo")
                    box.content_layout.addWidget(
                        _field_row(box.content, label, combo, label_width=122))
                self._chain_params_path = None
                self._chain_params_btn = styled_btn(
                    box.content, "Reuse a fit...", self._pick_chain_params, small=True)
                box.content_layout.addWidget(
                    self._chain_params_btn, alignment=Qt.AlignmentFlag.AlignLeft)
            lay.addWidget(box)

        box = section("Scan and output")
        entry(box.content, "segments_mm", "Boundaries (mm)", "list", box.content_layout)
        box.content_layout.addWidget(_hint(
            "z positions where one acquisition ends and the next begins. Empty: "
            "they are detected from the air level.", box.content))
        entry(box.content, "voxel_mm", "Voxel size (mm)", "optional float",
              box.content_layout)
        self._chain_out_dir = None
        self._chain_out_btn = styled_btn(box.content, "Output: next to the scan",
                                         self._pick_chain_out_dir, small=True)
        box.content_layout.addWidget(self._chain_out_btn,
                                     alignment=Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(box)

        row = QWidget(sec.content)
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 6, 0, 0)
        rl.setSpacing(4)
        rl.addWidget(styled_btn(row, "▶  Run", self._do_chain_run, accent=True,
                                small=True))
        rl.addWidget(styled_btn(row, "Defaults", self._reset_chain_settings,
                                small=True))
        rl.addStretch(1)
        lay.addWidget(row)

    # --- tab -----------------------------------------------------------

    def _build_scan_correction_tab(self, parent):
        self._chain_result = None
        root = QVBoxLayout(parent)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        bar = QWidget(parent)
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(8, 6, 8, 6)
        bl.setSpacing(6)
        bl.addWidget(styled_btn(bar, "▶ Run Selected Steps", self._do_chain_run,
                                accent=True))
        self._chain_load_btn = styled_btn(bar, "Load Result", self._load_chain_result,
                                          teal=True)
        self._chain_load_btn.setVisible(False)
        bl.addWidget(self._chain_load_btn)
        bl.addStretch(1)
        root.addWidget(bar)

        self._chain_summary = QLabel(
            "Open a raw .nii scan, choose the steps in the Scan Correction panel "
            "on the left, then click  ▶ Run Selected Steps.", parent)
        self._chain_summary.setFont(QFont("Consolas", 9))
        self._chain_summary.setStyleSheet(
            f"color: {TEXT_DIM}; background-color: {PANEL2}; padding: 6px 10px;")
        self._chain_summary.setWordWrap(True)
        root.addWidget(self._chain_summary)

        if not HAS_MPL:
            note = QLabel("matplotlib not installed", parent)
            note.setStyleSheet(f"color: {ERR}; background-color: {BG};")
            note.setAlignment(Qt.AlignmentFlag.AlignCenter)
            root.addWidget(note, 1)
            return
        selector = QWidget(parent)
        sl = QHBoxLayout(selector)
        sl.setContentsMargins(8, 4, 8, 0)
        sl.setSpacing(2)
        self._chain_stack = QStackedWidget(parent)
        self._chain_nav = {}
        group = QButtonGroup(selector)
        group.setExclusive(True)
        for i, (key, label) in enumerate(CHAIN_PLOTS):
            page = QWidget()
            pl = QVBoxLayout(page)
            pl.setContentsMargins(0, 0, 0, 0)
            self._chain_stack.addWidget(page)
            b = QPushButton(label, selector)
            b.setCheckable(True)
            b.setEnabled(False)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setFont(QFont("Segoe UI", 9))
            b.setStyleSheet(_SELECTOR_QSS)
            b.clicked.connect(lambda _c, k=i: self._chain_stack.setCurrentIndex(k))
            group.addButton(b)
            sl.addWidget(b)
            self._chain_nav[key] = b
        hint = click_hint(selector)
        hint.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        sl.addWidget(hint, 1)
        root.addWidget(selector)
        root.addWidget(self._chain_stack, 1)

    def _clear_chain_plots(self):
        if not HAS_MPL:
            return
        for i, (key, _label) in enumerate(CHAIN_PLOTS):
            lay = self._chain_stack.widget(i).layout()
            while lay.count():
                old = lay.takeAt(0).widget()
                if old is not None:
                    old.deleteLater()
            self._chain_nav[key].setEnabled(False)

    def _show_chain_plot(self, plot, select=True):
        """Draw one plot of a finished step into its page."""
        if not HAS_MPL:
            return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        index = [k for k, _ in CHAIN_PLOTS].index(plot.key)
        lay = self._chain_stack.widget(index).layout()
        while lay.count():
            old = lay.takeAt(0).widget()
            if old is not None:
                old.deleteLater()
        fig = Figure(facecolor=BG, layout="constrained")
        canvas = FigureCanvasQTAgg(fig)
        plot.render(fig)
        for ax in fig.axes:
            ax.title.set_fontsize(9)
            ax.title.set_color(TEXT)
            for text in (ax.xaxis.label, ax.yaxis.label):
                text.set_fontsize(8)
                text.set_color(TEXT_DIM)
            ax.tick_params(colors=TEXT_DIM, labelsize=8)
        enable_click_to_enlarge(canvas, fig, self)
        lay.addWidget(canvas)
        button = self._chain_nav[plot.key]
        button.setEnabled(True)
        if select:
            button.setChecked(True)
            self._chain_stack.setCurrentIndex(index)
        canvas.draw_idle()

    # --- settings ------------------------------------------------------

    def _chain_settings(self):
        """(steps, ChainSettings) from the panel; ValueError on bad input."""
        from ..core.ctchain import ChainSettings
        values = {}
        for name, (widget, label, kind) in self._chain_entries.items():
            values[name] = (widget.currentText() if kind == "combo"
                            else _parse(widget.text(), kind, label))
        for name, box in self._chain_checks.items():
            values[name] = box.isChecked()
        values["params_json"] = self._chain_params_path
        steps = [n for n, box in self._chain_steps.items() if box.isChecked()]
        return steps, ChainSettings.from_dict(values)

    def _set_chain_settings(self, settings):
        for name, (widget, _label, kind) in self._chain_entries.items():
            value = getattr(settings, name)
            if kind == "combo":
                widget.setCurrentText(value)
            else:
                widget.setText(_show_value(value))
        for name, box in self._chain_checks.items():
            box.setChecked(bool(getattr(settings, name)))

    def _reset_chain_settings(self):
        from ..core.ctchain import ChainSettings
        self._set_chain_settings(ChainSettings())
        self._chain_params_path = None
        self._chain_params_btn.setText("Reuse a fit...")
        for box in self._chain_steps.values():
            box.setChecked(True)

    def _pick_chain_params(self):
        """Choose an earlier correction_params.json; cancelling clears it."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Reuse a fit (Cancel: fit this scan)", "",
            "Correction fit (*.json);;All files (*.*)")
        self._chain_params_path = path or None
        self._chain_params_btn.setText(
            f"Fit: {Path(path).name}" if path else "Reuse a fit...")

    def _pick_chain_out_dir(self):
        """Choose the output folder; cancelling returns to the scan's own."""
        path = QFileDialog.getExistingDirectory(
            self, "Output folder (Cancel: next to the scan)")
        self._chain_out_dir = path or None
        self._chain_out_btn.setText(
            f"Output: {Path(path).name or path}" if path else "Output: next to the scan")

    # --- actions -------------------------------------------------------

    def _chain_ready(self):
        """(steps, settings) if a run can start, else None after a message."""
        if not self._require_img():
            return None
        if self.tasks_running() and "Scan correction" in self._active_tasks:
            QMessageBox.information(self, "Scan Correction",
                                    "A run is in progress. Stop it first.")
            return None
        try:
            return self._chain_settings()
        except ValueError as ex:
            QMessageBox.warning(self, "Check the settings", str(ex))
            return None

    def _do_chain_suggest(self):
        ready = self._chain_ready()
        if ready is None:
            return
        steps, settings = ready
        path = self._path

        def _run():
            from ..core.ctchain import ChainError, suggest_settings
            from ..utils import OperationCancelled
            self._log_sep("Scan correction: settings for this scan")
            self._set_status("Measuring the scan...", busy=True)
            try:
                new = suggest_settings(
                    path, steps, settings, cancelled=self.cancel_requested,
                    log=lambda t, tag="": self._append_log("  " + t, tag))
                self.after(0, self._set_chain_settings, new)
                self._set_status("Settings suggested.", busy=False)
            except OperationCancelled:
                self._set_status("Stopped.", busy=False)
            except ChainError as ex:
                self._append_log(f"  {ex}", "err")
                self._set_status("No settings suggested, see the log.", busy=False)
            except Exception as ex:
                self._append_log(f"  Settings error: {ex}", "err")
                self._set_status("Settings error.", busy=False)

        self._run_task("Suggest settings", _run)

    def _do_chain_run(self):
        ready = self._chain_ready()
        if ready is None:
            return
        steps, settings = ready
        from ..core.ctchain.pipeline import planned_outputs
        path, out_dir = self._path, self._chain_out_dir
        outputs = planned_outputs(path, steps, settings, out_dir) if steps else []
        if any(p.resolve() == Path(path).resolve() for p in outputs):
            QMessageBox.warning(
                self, "Scan Correction",
                "This run would overwrite the file that is open. Open the input "
                "of that step instead, or choose another output folder.")
            return
        existing = [p for p in outputs if p.exists()]
        if existing:
            names = "\n".join(p.name for p in existing)
            if QMessageBox.question(
                    self, "Replace earlier results?",
                    f"These files exist and will be replaced:\n\n{names}",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return

        self._chain_result = None
        self._chain_load_btn.setVisible(False)
        self._clear_chain_plots()
        self._chain_summary.setText("Running...")
        self._show_tab("scan_correction")

        def _log(text, level=""):
            if level == "head":
                self._log_sep(text)
            else:
                self._append_log("  " + text, level)

        def _progress(what, done, total):
            self._set_status(f"{what}...  {done}/{total}", busy=True)

        def _run():
            from ..core.ctchain import ChainError, run_chain
            from ..utils import OperationCancelled
            try:
                result = run_chain(
                    path, steps, settings, out_dir=out_dir, log=_log,
                    progress=_progress, cancelled=self.cancel_requested,
                    on_plot=lambda p: self.after(0, self._show_chain_plot, p))
                self.after(0, self._show_chain_result, result)
                self._set_status("Scan correction finished.", busy=False)
            except OperationCancelled:
                self._append_log("  Scan correction stopped. Steps that had "
                                 "finished keep their files.", "warn")
                self.after(0, self._chain_summary.setText, "Stopped.")
                self._set_status("Stopped.", busy=False)
            except (ChainError, MemoryError, OSError) as ex:
                text = str(ex) or type(ex).__name__
                self._append_log(f"  {text}", "err")
                self.after(0, self._chain_summary.setText, text)
                self._set_status("Scan correction failed, see the log.", busy=False)
            except Exception as ex:
                import traceback
                self._append_log(f"  Scan correction error: {ex}\n"
                                 f"{traceback.format_exc()}", "err")
                self.after(0, self._chain_summary.setText,
                           f"Error: {ex}. Details are in the log.")
                self._set_status("Scan correction error.", busy=False)

        self._run_task("Scan correction", _run)

    def _show_chain_result(self, result):
        self._chain_result = result
        parts = []
        params = next((p.data["params"] for p in result.figures if p.key == "depth"), None)
        if params and params.get("ring"):
            cx, cy = params["ring"]["centre_voxels"]
            parts.append(f"ring centre ({cx:.0f}, {cy:.0f})")
        if result.threshold is not None:
            parts.append(f"threshold {result.threshold:.7g}")
        binary = next((p.data for p in result.figures if p.key == "binary"), None)
        if binary:
            parts.append(f"not load-bearing {100 * binary['total']:.2f} %")
        parts.append(f"{result.minutes:.1f} min")
        last = result.volume or result.params_path
        if last is not None:
            parts.append(f"→ {last.name}")
        self._chain_summary.setText("    ".join(parts))
        self._chain_load_btn.setVisible(result.volume is not None)

    def _load_chain_result(self):
        if self._chain_result is not None and self._chain_result.volume is not None:
            self._load_path(str(self._chain_result.volume))
            self._show_tab("triplanar")
