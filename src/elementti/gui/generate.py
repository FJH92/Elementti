"""Choose the output files and check the final wizard settings."""

import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWizardPage,
)

from elementti.gui.steps import step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout
from elementti.metadata import APP_CITATION_HTML, APP_CITATION_TEXT, APP_NAME
from elementti.settings import AppState


class GeneratePage(QWizardPage):
    """Collect the export folder, filename prefix and output choices."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(9, "Generate"))
        self.setSubTitle("Save outputs.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Choose export folder, file options, image format, and DPI.",
            "Generate/export help",
            "Use this page to choose where Elementti will save the results from the current run. Select an output folder and optionally enter a project name. If a project name is provided, it is added to the beginning of exported file names.\n\n"
            "You can save figure files, processed CSV files, or both. Figure files use the selected format and DPI. Processed CSV files contain the numerical arrays after scaling and active numerical processing rules. Ratio and formula CSV files contain the calculated values, with non-finite values stored as NaN.\n\n"
            "When a line profile or an area analysis was made, its figures and CSV files are saved as well.\n\n"
            "Tick Save Word report to include Detailed explanations.docx with embedded maps and charts. Untick it to skip Word. The Word report explains every step of the run in words, formulas and tables, with what each rule changed, and ends with a description of the run that can be adapted for the methods section of a paper. Project.elementti.json is the project file: it records every setting, and 'Open project' in step 1 reads it back to make the same outputs again or to use the same settings with new maps.\n\n"
            "After clicking Generate, the app saves the outputs and remains open, so you can go back, change settings, and generate another set of outputs.",
        )

        row = QHBoxLayout()
        row.addWidget(QLabel("Output folder:"))
        self.output_folder_edit = QLineEdit()
        self.output_folder_edit.setPlaceholderText("Choose a folder")
        self.output_folder_edit.textChanged.connect(self.on_output_folder_changed)
        self.browse_button = QPushButton("Choose folder")
        self.browse_button.clicked.connect(self.choose_output_folder)
        row.addWidget(self.output_folder_edit)
        row.addWidget(self.browse_button)
        layout.addLayout(row)

        row = QHBoxLayout()
        row.addWidget(QLabel("Project name (optional):"))
        self.project_name_edit = QLineEdit()
        self.project_name_edit.setPlaceholderText("Example: corrosion_run_01")
        self.project_name_edit.textChanged.connect(self.on_project_name_changed)
        row.addWidget(self.project_name_edit)
        layout.addLayout(row)

        self.save_png_checkbox = QCheckBox("Save figure files")
        self.save_png_checkbox.setChecked(True)
        self.save_png_checkbox.stateChanged.connect(self.on_save_options_changed)

        self.save_csv_checkbox = QCheckBox("Save processed CSV files")
        self.save_csv_checkbox.setChecked(True)
        self.save_csv_checkbox.stateChanged.connect(self.on_save_options_changed)

        layout.addWidget(self.save_png_checkbox)
        layout.addWidget(self.save_csv_checkbox)
        self.save_word_checkbox = QCheckBox("Save Word report (.docx)")
        self.save_word_checkbox.setChecked(True)
        self.save_word_checkbox.setToolTip(
            "Include detailed explanations, maps and charts in a Word report. Uncheck to skip Word."
        )
        self.save_word_checkbox.stateChanged.connect(self.on_save_options_changed)
        layout.addWidget(self.save_word_checkbox)

        row = QHBoxLayout()
        row.addWidget(QLabel("Figure format:"))
        self.figure_format_combo = QComboBox()
        self.figure_format_combo.addItems(["png", "jpg", "jpeg", "tif", "tiff"])
        self.figure_format_combo.currentTextChanged.connect(self.on_figure_options_changed)
        row.addWidget(self.figure_format_combo)

        row.addWidget(QLabel("DPI:"))
        self.dpi_edit = QLineEdit()
        self.dpi_edit.setPlaceholderText("300")
        self.dpi_edit.textChanged.connect(self.on_figure_options_changed)
        row.addWidget(self.dpi_edit)
        row.addStretch()
        layout.addLayout(row)

        self.summary_label = QLabel("")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        self.citation_title_label = QLabel(f"Citation for {APP_NAME}:")
        self.citation_title_label.setStyleSheet("font-weight: bold;")
        self.citation_title_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.citation_title_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        citation_row = QHBoxLayout()
        self.citation_title_label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Maximum)
        citation_row.addWidget(self.citation_title_label)
        citation_row.addSpacing(10)
        self.copy_citation_button = QPushButton("Copy citation")
        self.copy_citation_button.setToolTip("Copy the citation to the clipboard")
        self.copy_citation_button.clicked.connect(self.copy_citation)
        citation_row.addWidget(self.copy_citation_button)
        citation_row.addStretch()
        layout.addLayout(citation_row)

        self.citation_label = QLabel(APP_CITATION_HTML)
        self.citation_label.setTextFormat(Qt.RichText)
        self.citation_label.setWordWrap(True)
        self.citation_label.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.citation_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        self.citation_label.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.citation_label.setOpenExternalLinks(True)
        layout.addWidget(self.citation_label)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the project settings for this export."""
        return self.wizard().state

    def initializePage(self):
        """Restore output options and the run summary."""
        self._initializing = True
        try:
            self.output_folder_edit.setText(self.state.output_folder)
            self.project_name_edit.setText(self.state.project_name)
            self.save_png_checkbox.setChecked(self.state.save_png)
            self.save_csv_checkbox.setChecked(self.state.save_csv)
            self.save_word_checkbox.setChecked(self.state.save_word)
            self.figure_format_combo.setCurrentText(self.state.figure_format)
            self.dpi_edit.setText(str(self.state.figure_dpi))
        finally:
            self._initializing = False
        self.sync_to_state()
        self.update_summary()

    def isComplete(self):
        """Report whether the final page considers its inputs complete."""
        return self.output_folder_edit.text().strip() != ""

    def copy_citation(self):
        """Copy the software citation to the clipboard."""
        QGuiApplication.clipboard().setText(APP_CITATION_TEXT.replace("\n", " "))
        self.copy_citation_button.setText("Copied")

    def sync_to_state(self):
        """Read the output choices into the project state."""
        if getattr(self, "_initializing", False) or self.wizard() is None:
            return
        self.state.output_folder = self.output_folder_edit.text().strip()
        self.state.project_name = self.project_name_edit.text().strip()
        self.state.save_png = self.save_png_checkbox.isChecked()
        self.state.save_csv = self.save_csv_checkbox.isChecked()
        self.state.save_word = self.save_word_checkbox.isChecked()
        self.state.figure_format = self.figure_format_combo.currentText().strip()

        dpi_text = self.dpi_edit.text().strip()
        if dpi_text:
            try:
                self.state.figure_dpi = int(dpi_text)
            except ValueError:
                pass

    def on_output_folder_changed(self, _text):
        """Record a change to the destination field."""
        self.sync_to_state()
        self.update_summary()
        self.completeChanged.emit()

    def on_project_name_changed(self, _text):
        """Record a change to the filename prefix."""
        self.sync_to_state()
        self.update_summary()

    def on_save_options_changed(self, _state):
        """Update dependent controls and the export summary."""
        self.sync_to_state()
        self.update_summary()

    def on_figure_options_changed(self, *_args):
        """Apply changes to figure formatting options."""
        self.sync_to_state()
        self.update_summary()

    def choose_output_folder(self):
        """Ask for an output directory."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "Choose output folder",
            self.output_folder_edit.text().strip() or "",
        )
        if folder:
            self.output_folder_edit.setText(folder)
            self.sync_to_state()
            self.update_summary()
            self.completeChanged.emit()

    def validatePage(self):
        """Check the output selection, destination and resolution when validation runs."""
        self.sync_to_state()

        if self.state.output_folder == "":
            QMessageBox.warning(self, "Missing output folder", "Please choose an output folder.")
            return False

        if not self.state.save_png and not self.state.save_csv and not self.state.save_word:
            QMessageBox.warning(
                self,
                "Nothing to save",
                "Please select at least one output type: figure files, processed CSV files or a Word report.",
            )
            return False

        if self.state.save_png:
            dpi_text = self.dpi_edit.text().strip()
            if dpi_text == "":
                QMessageBox.warning(self, "Missing DPI", "Please enter a DPI value.")
                return False

            try:
                dpi_value = int(dpi_text)
                if dpi_value <= 0:
                    raise ValueError
            except ValueError:
                QMessageBox.warning(
                    self, "Invalid DPI", "DPI must be a whole number greater than 0."
                )
                return False

            self.state.figure_dpi = dpi_value

        try:
            os.makedirs(self.state.output_folder, exist_ok=True)
        except Exception as e:
            QMessageBox.warning(
                self,
                "Cannot create output folder",
                f"The app could not create or access the output folder.\n\n{str(e)}",
            )
            return False

        return True

    def update_summary(self):
        """Refresh the summary of requested outputs."""
        folder = self.output_folder_edit.text().strip()
        fig_text = "Yes" if self.save_png_checkbox.isChecked() else "No"
        csv_text = "Yes" if self.save_csv_checkbox.isChecked() else "No"
        word_text = "Yes" if self.save_word_checkbox.isChecked() else "No"
        fmt = self.figure_format_combo.currentText().strip()
        dpi = self.dpi_edit.text().strip() or "(not set yet)"
        masking_text = "Yes" if self.state.masking_and_noise_settings.enabled else "No"
        line_profile_text = "Yes" if self.state.line_profile_settings.enabled else "No"
        area_settings = self.state.area_analysis_settings
        area_analysis_text = (
            f"Yes ({len(area_settings.regions)} regions)" if area_settings.enabled else "No"
        )

        self.summary_label.setText(
            f"Summary:\n"
            f"- Selected maps: {len(self.state.selected_maps)}\n"
            f"- Selected ratios: {len(self.state.selected_ratios)}\n"
            f"- Selected formulas: {len(self.state.selected_formulas)}\n"
            f"- Masking and noise removal enabled: {masking_text}\n"
            f"- Line profile enabled: {line_profile_text}\n"
            f"- Area analysis enabled: {area_analysis_text}\n"
            f"- Save figure files: {fig_text}\n"
            f"- Save processed CSV files: {csv_text}\n"
            f"- Save Word report with figures: {word_text}\n"
            f"- Figure format: {fmt}\n"
            f"- DPI: {dpi}\n"
            f"- Output folder: {folder if folder else '(not chosen yet)'}\n"
            f"- Project file: Project.elementti.json"
        )
