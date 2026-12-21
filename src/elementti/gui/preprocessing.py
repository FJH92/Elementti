"""Select the rows, columns, scale factors and calibration for each input."""

import os
from dataclasses import asdict

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWizardPage,
)

from elementti.calibration import detect_pixel_size_um_from_file, parse_pixel_size_text_to_um
from elementti.gui.imports import ImportSuggestionsDialog
from elementti.gui.steps import step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout
from elementti.gui.workers import run_in_worker
from elementti.inspection import inspect_import_files
from elementti.numbers import format_detected_float, parse_float_user_text
from elementti.readers import parse_manual_index_list
from elementti.settings import AppState, FileReadSettings, is_grayscale_name


class ProcessingSettingsPage(QWizardPage):
    """Configure the crop, multiplier and calibration for every input."""

    def review_import_suggestions(self):
        """Review detected settings before applying them to the table."""
        paths = [self.table.item(row, 0).data(Qt.UserRole) for row in range(self.table.rowCount())]
        if not paths:
            return
        infos = run_in_worker(
            self,
            "Inspecting import metadata and grid",
            lambda: inspect_import_files(paths, self.state),
        )
        ImportSuggestionsDialog(self, infos).exec()

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(4, "Preprocessing and pixel size"))
        self.setSubTitle("Set row/column removal, scale factors, and optional pixel sizes.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Remove unwanted rows/columns, set scale factors, and check detected pixel sizes.",
            "Preprocessing help",
            "Use this page to clean the raw CSV table before numerical processing. Many SEM-EDS exports contain header rows, labels, or extra columns that are not part of the numerical map. Those rows or columns must be removed before Elementti can convert the remaining cells into an array.\n\n"
            "Row and column numbers are 1-based, meaning the first row is 1 and the first column is 1. To remove a continuous range, use brackets such as [1-5]. You can also combine ranges and single values, for example [1-5], 17, 28, [94-102], 140, 143. Leave a box blank if no rows or columns should be removed.\n\n"
            "The scale factor is applied after row/column removal. A greyscale image usually uses scale factor 1.0. Elemental maps exported as atomic percent multiplied by 100 often use scale factor 0.01, so that a stored value of 250 becomes 2.5.\n\n"
            "The pixel-size field is optional and is used only if you later choose to export scale-bar figures. Elementti tries to detect pixel size automatically from metadata/header text in each CSV file. If the metadata uses nm, µm/um, mm, cm, or m per pixel, Elementti converts the detected value to µm/pixel before filling the box. For example, 'Pixel Size 1874.568 nm' becomes 1.874568. If Elementti cannot find it, the field stays blank and you can type the value manually if you know it. You can also type values with units, such as 1874.568 nm/pixel or 0.001874568 mm/pixel; they are converted to µm/pixel when you continue.\n\n"
            "All thresholds used later for masking, low-value protection, and conditional replacement are interpreted after the scale-factor step.",
            how_keys=[("preprocessing", "How preprocessing works")],
        )

        suggest_row = QHBoxLayout()
        self.import_suggestions_button = QPushButton("Review import suggestions…")
        self.import_suggestions_button.clicked.connect(self.review_import_suggestions)
        suggest_row.addWidget(self.import_suggestions_button)
        suggest_hint = QLabel(
            "Optional: detect header rows, label/index columns, scale factors, and pixel sizes."
        )
        suggest_hint.setWordWrap(True)
        suggest_row.addWidget(suggest_hint, 1)
        layout.addLayout(suggest_row)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(
            [
                "Renamed file",
                "Rows to remove",
                "Columns to remove",
                "Scale factor",
                "Pixel size (µm/pixel)",
            ]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.verticalHeader().setVisible(False)
        layout.addWidget(self.table)

        self.status_label = QLabel(
            "Set preprocessing values. Pixel size is optional unless you later export scale-bar figures. Pixel-size entries may include nm, µm/um, mm, cm, or m and are stored as µm/pixel."
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the current import settings."""
        return self.wizard().state

    def initializePage(self):
        """Restore preprocessing fields for each selected path."""
        self.populate_table()

    def default_scale_for_name(self, name: str) -> str:
        """Suggest an initial multiplier from the map name."""
        return "1.0" if is_grayscale_name(name) else "0.01"

    def ensure_defaults(self):
        """Supply initial values for newly selected files."""
        for path in self.state.selected_file_paths:
            if path not in self.state.file_processing_settings:
                name = self.state.renamed_names_by_path.get(path, "")
                self.state.file_processing_settings[path] = FileReadSettings(
                    manual_rows="[1-5]",
                    manual_columns="",
                    scale_factor=self.default_scale_for_name(name),
                    pixel_size_um=detect_pixel_size_um_from_file(path),
                )

    def populate_table(self):
        """Show the current row, column, scale and calibration settings."""
        self.ensure_defaults()
        self.table.setRowCount(0)

        for path in self.state.selected_file_paths:
            row = self.table.rowCount()
            self.table.insertRow(row)

            renamed = self.state.renamed_names_by_path.get(path, os.path.basename(path))
            settings = self.state.file_processing_settings[path]

            name_item = QTableWidgetItem(renamed)
            name_item.setFlags(name_item.flags() & ~Qt.ItemIsEditable)
            name_item.setData(Qt.UserRole, path)
            self.table.setItem(row, 0, name_item)

            rows_edit = QLineEdit(settings.manual_rows)
            rows_edit.setPlaceholderText("Example: [1-5], 17, [94-102]")
            self.table.setCellWidget(row, 1, rows_edit)

            cols_edit = QLineEdit(settings.manual_columns)
            cols_edit.setPlaceholderText("Example: [1-3], 8, [12-15]")
            self.table.setCellWidget(row, 2, cols_edit)

            scale_edit = QLineEdit(settings.scale_factor)
            self.table.setCellWidget(row, 3, scale_edit)

            pixel_size_edit = QLineEdit(settings.pixel_size_um)
            pixel_size_edit.setPlaceholderText("optional, e.g. 1.874568 or 1874.568 nm/pixel")
            self.table.setCellWidget(row, 4, pixel_size_edit)

    def validatePage(self):
        """Check the crop lists, multipliers and pixel sizes before continuing."""
        result: dict[str, FileReadSettings] = {}

        for row in range(self.table.rowCount()):
            name_item = self.table.item(row, 0)
            path = name_item.data(Qt.UserRole)
            renamed = name_item.text()

            manual_rows = self.table.cellWidget(row, 1).text().strip()
            manual_columns = self.table.cellWidget(row, 2).text().strip()
            scale_text = self.table.cellWidget(row, 3).text().strip()
            pixel_size_text = self.table.cellWidget(row, 4).text().strip()

            try:
                parse_manual_index_list(manual_rows, "Rows to remove")
            except ValueError as e:
                QMessageBox.warning(self, "Invalid rows", f"For '{renamed}':\n\n{str(e)}")
                return False

            try:
                parse_manual_index_list(manual_columns, "Columns to remove")
            except ValueError as e:
                QMessageBox.warning(self, "Invalid columns", f"For '{renamed}':\n\n{str(e)}")
                return False

            if scale_text == "":
                QMessageBox.warning(
                    self, "Missing scale factor", f"Please enter the scale factor for '{renamed}'."
                )
                return False

            try:
                scale_value = parse_float_user_text(scale_text, "Scale factor")
                scale_text = format_detected_float(scale_value)
            except ValueError:
                QMessageBox.warning(
                    self, "Invalid scale factor", f"Scale factor for '{renamed}' must be a number."
                )
                return False

            if pixel_size_text:
                try:
                    pixel_size_value = parse_pixel_size_text_to_um(pixel_size_text, "Pixel size")
                    if pixel_size_value <= 0:
                        raise ValueError
                    pixel_size_text = format_detected_float(pixel_size_value)
                except ValueError:
                    QMessageBox.warning(
                        self,
                        "Invalid pixel size",
                        f"Pixel size for '{renamed}' must be a number greater than zero, or left blank. "
                        "Accepted units are nm, µm/um, mm, cm, and m per pixel.",
                    )
                    return False

            result[path] = FileReadSettings(
                manual_rows=manual_rows,
                manual_columns=manual_columns,
                scale_factor=scale_text,
                pixel_size_um=pixel_size_text,
            )

        old_settings = {
            path: asdict(settings) for path, settings in self.state.file_processing_settings.items()
        }
        new_settings = {path: asdict(settings) for path, settings in result.items()}

        self.state.file_processing_settings = result

        if old_settings != new_settings:
            self.state.clear_display_results_only()

        return True
