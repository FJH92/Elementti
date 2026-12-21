"""Assemble the pages and coordinate navigation, generation and builds."""

import ctypes
import os
import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QFileDialog, QLayout, QWizard

from elementti.build import build_exe, exe_path, main_script, needs_internet
from elementti.engine import ProcessingEngine
from elementti.gui.areas import AreaAnalysisIntroPage, AreaAnalysisPage
from elementti.gui.display import DisplaySettingsPage
from elementti.gui.generate import GeneratePage
from elementti.gui.imports import UploadPage
from elementti.gui.lines import LineProfileIntroPage, LineProfilePage
from elementti.gui.masking import MaskingIntroPage, MaskingSettingsPage
from elementti.gui.names import RenamePage
from elementti.gui.outputs import OutputsPage
from elementti.gui.preprocessing import ProcessingSettingsPage
from elementti.gui.steps import PageIds, Progress, StepList
from elementti.gui.welcome import WelcomePage
from elementti.gui.widgets import INTERACTION_STYLE, app_icon, ui
from elementti.gui.workers import run_in_worker
from elementti.metadata import APP_NAME, APP_VERSION
from elementti.paths import cleanup_demo_sample_folder
from elementti.settings import AppState


class ElementtiWizard(QWizard, PageIds):
    """Coordinate the wizard pages, shared engine and output generation."""

    def __init__(self):
        super().__init__()

        self.state = AppState()
        self.engine = ProcessingEngine(self.state)

        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.setStyleSheet(INTERACTION_STYLE)
        self.setWizardStyle(QWizard.ModernStyle)

        self.setWindowFlags(
            Qt.Window
            | Qt.WindowTitleHint
            | Qt.WindowSystemMenuHint
            | Qt.WindowMinimizeButtonHint
            | Qt.WindowMaximizeButtonHint
            | Qt.WindowCloseButtonHint
        )

        self.setPage(self.PAGE_WELCOME, WelcomePage())
        self.setPage(self.PAGE_UPLOAD, UploadPage())
        self.setPage(self.PAGE_RENAME, RenamePage())
        self.setPage(self.PAGE_OUTPUTS, OutputsPage())
        self.setPage(self.PAGE_PROCESSING, ProcessingSettingsPage())
        self.setPage(self.PAGE_MASKING_INTRO, MaskingIntroPage())
        self.setPage(self.PAGE_MASKING_SETTINGS, MaskingSettingsPage())
        self.setPage(self.PAGE_DISPLAY, DisplaySettingsPage())
        self.setPage(self.PAGE_LINE_PROFILE_INTRO, LineProfileIntroPage())
        self.setPage(self.PAGE_LINE_PROFILE, LineProfilePage())
        self.setPage(self.PAGE_AREA_ANALYSIS_INTRO, AreaAnalysisIntroPage())
        self.setPage(self.PAGE_AREA_ANALYSIS, AreaAnalysisPage())
        self.setPage(self.PAGE_GENERATE, GeneratePage())

        self.setStartId(self.PAGE_WELCOME)
        self.setWindowIcon(app_icon())
        self.setOption(QWizard.NoBackButtonOnStartPage, True)

        self.steps = StepList()
        self.steps.on_click = self.go_to_step
        self.setSideWidget(self.steps)
        self.currentIdChanged.connect(self._show_steps)

        self.setButtonLayout(
            [
                QWizard.Stretch,
                QWizard.BackButton,
                QWizard.NextButton,
                QWizard.CustomButton1,
                QWizard.FinishButton,
                QWizard.CancelButton,
            ]
        )
        self.button(QWizard.CustomButton1).clicked.connect(lambda *_: self.make_exe())
        self.currentIdChanged.connect(lambda *_: self._exe_button())

        if self.layout() is not None:
            self.layout().setSizeConstraint(QLayout.SizeConstraint.SetDefaultConstraint)

        self.setMinimumSize(1000, 600)
        self.setMaximumSize(16777215, 16777215)
        self.resize(1220, 720)

        self.setButtonText(QWizard.FinishButton, "Generate")
        self.setButtonText(QWizard.CancelButton, "Close")

    # Steps: the page shown for each of the nine steps, and the step of each page.
    @property
    def step_pages(self):
        """Group wizard pages by the numbered steps shown to the user."""
        return {
            1: self.PAGE_UPLOAD,
            2: self.PAGE_RENAME,
            3: self.PAGE_OUTPUTS,
            4: self.PAGE_PROCESSING,
            5: self.PAGE_MASKING_INTRO,
            6: self.PAGE_DISPLAY,
            7: self.PAGE_LINE_PROFILE_INTRO,
            8: self.PAGE_AREA_ANALYSIS_INTRO,
            9: self.PAGE_GENERATE,
        }

    def step_of_page(self, page_id: int) -> int:
        """Find the visible step corresponding to a page identifier."""
        extra = {
            self.PAGE_MASKING_SETTINGS: 5,
            self.PAGE_LINE_PROFILE: 7,
            self.PAGE_AREA_ANALYSIS: 8,
        }
        if page_id in extra:
            return extra[page_id]
        return next((n for n, p in self.step_pages.items() if p == page_id), 0)

    def _show_steps(self, *_):
        current = self.currentId()
        self.steps.setVisible(current != self.PAGE_WELCOME)
        step = self.step_of_page(current)
        skipped = set()
        if step > 5 and not self.state.masking_and_noise_settings.enabled:
            skipped.add(5)
        if step > 7 and not self.state.line_profile_settings.enabled:
            skipped.add(7)
        if step > 8 and not self.state.area_analysis_settings.enabled:
            skipped.add(8)
        self.steps.show_state(step, skipped)

    def go_to_step(self, number: int):
        """Go back to an earlier step (Next brings you forward again, step by step)."""
        target = self.step_pages.get(number)
        if (
            target is None
            or target not in self.visitedIds()
            or number >= self.step_of_page(self.currentId())
        ):
            return
        while self.currentId() != target:
            self.back()

    def set_state(self, state: AppState):
        """Use another set of settings (an opened project)."""
        self.state = state
        self.engine = ProcessingEngine(state)

    def showEvent(self, event):
        """Apply the initial window layout when the wizard appears."""
        super().showEvent(event)
        self._show_steps()
        self._exe_button()

    # -- the program file (Elementti.exe) --
    def _exe_button(self):
        """'Create Elementti.exe' between Start and Close, on the welcome page, when running from the .py file."""
        show = self.currentId() == self.PAGE_WELCOME and main_script() is not None
        self.setOption(QWizard.HaveCustomButton1, show)
        self.button(QWizard.CustomButton1).setVisible(
            show
        )  # never an empty button on the other pages
        if show:
            self.setButtonText(QWizard.CustomButton1, "Create Elementti.exe")
            self.button(QWizard.CustomButton1).setToolTip(
                "Make one program file that starts without Python"
            )

    def make_exe(self):
        """Ask for a destination and start the Windows build."""
        script = main_script()
        if script is None:
            ui.warn(
                self,
                "Create Elementti.exe",
                "This is already the built program; create it from the Python file.",
            )
            return
        start = QStandardPaths.writableLocation(QStandardPaths.DesktopLocation) or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Choose where to save Elementti.exe", start)
        if not folder:
            return
        text = "This takes about 3 to 5 minutes"
        text += " and needs an internet connection." if needs_internet() else "."
        if exe_path(script, folder).exists():
            text += "\n\nThe Elementti.exe already in this folder will be replaced."
        if not ui.ask(
            self, "Create Elementti.exe", text, yes="Create", no="Cancel", default_yes=True
        ):
            return
        try:
            path, note = run_in_worker(
                self,
                "Creating Elementti.exe (about 3 to 5 minutes)",
                lambda: build_exe(script, out_dir=folder),
            )
        except Exception as exc:
            ui.warn(self, "Elementti.exe not created", exc)
            return
        if ui.ask(
            self,
            "Elementti.exe created",
            f"Elementti.exe was saved here:\n\n{path}\n\n{note}",
            yes="Open the folder",
            no="Close",
            default_yes=True,
        ):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))

    def cleanup_demo_data(self):
        """Release temporary demonstration files when they are no longer needed."""
        cleanup_demo_sample_folder(self.state.sample_data_folder)
        self.state.sample_data_folder = ""
        self.state.sample_data_seed = None
        if self.state.sample_data_mode == "demo":
            self.state.sample_data_mode = ""

    def reject(self):
        """Handle cancellation and clean up the demo folder."""
        self.cleanup_demo_data()
        super().reject()

    def closeEvent(self, event):
        """Handle a window close and release temporary demo data."""
        self.cleanup_demo_data()
        super().closeEvent(event)

    def accept(self):
        """Generate the requested outputs and report completion or failure."""
        progress = Progress(self, "Generating the outputs", 1)
        try:
            project_path, report_path = self.engine.generate_outputs(progress=progress)
        except Exception as e:
            progress.close()
            ui.warn(
                self, "Generation failed", f"The app could not generate the outputs.\n\n{str(e)}"
            )
            return
        progress.close()

        msg_lines = [
            "The outputs were saved in this folder:",
            os.path.abspath(self.state.output_folder),
            "",
            *([f"Word report: {os.path.basename(report_path)}"] if report_path else []),
            f"Project file: {os.path.basename(project_path)} (open it later with 'Open project' in step 1)",
        ]
        if self.state.save_png:
            msg_lines.append(f"Figure files were saved as .{self.state.figure_format}.")
        if self.state.save_csv:
            msg_lines.append("Processed CSV files were saved.")
        if self.state.masking_and_noise_settings.enabled:
            msg_lines.append("Masking and noise-removal settings were applied.")
        if self.state.line_profile_settings.enabled:
            msg_lines.append(
                "Line-profile outputs were saved according to the selected save options."
            )
        if self.state.area_analysis_settings.enabled:
            msg_lines.append(
                "Area-analysis outputs were saved according to the selected save options."
            )
        msg_lines += [
            "",
            "Elementti stays open, so you can go back, change settings and generate again.",
        ]

        if ui.ask(
            self,
            "Finished",
            "\n".join(msg_lines),
            yes="Open the folder",
            no="Close",
            default_yes=True,
        ):
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.abspath(self.state.output_folder)))


def set_windows_app_user_model_id() -> None:
    """Help Windows show Elementti's own icon instead of the generic Python icon."""
    if sys.platform != "win32":
        return
    try:
        app_id = f"AboAkademi.Elementti.{APP_VERSION}"
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass
