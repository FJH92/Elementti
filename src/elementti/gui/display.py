"""Edit colour maps, manual bins, display limits and scale bars."""

import copy
from typing import List, Optional

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure
from PySide6.QtCore import QRegularExpression, Qt, QTimer
from PySide6.QtGui import QIntValidator, QRegularExpressionValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWizardPage,
)

from elementti.gui.exports import run_quick_export
from elementti.gui.help import how_button
from elementti.gui.steps import step_title
from elementti.gui.widgets import add_compact_help_row, set_compact_layout, set_page_layout
from elementti.numbers import (
    LABEL_FONT_SIZE_MAX,
    LABEL_FONT_SIZE_MIN,
    format_detected_float,
    format_table_number_4dp,
    normalize_label_font_size,
    parse_bins_text,
    parse_float_user_text,
    split_numeric_list_text,
)
from elementti.settings import (
    AppState,
    OutputDisplaySettings,
    ScaleBarSettings,
    default_colorbar_label,
    is_grayscale_name,
)


class GroupFormattingDialog(QDialog):
    """Copy selected display fields once and allow the target rows to be edited independently."""

    def __init__(self, page):
        super().__init__(page)
        self.page = page
        self.setWindowTitle("Group formatting")
        self.resize(560, 550)
        layout = QVBoxLayout(self)
        intro = QLabel("Copy appearance settings from one output to the outputs you check below.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        source_row = QHBoxLayout()
        source_row.addWidget(QLabel("Copy from:"))
        self.source_combo = QComboBox()
        for row in range(page.table.rowCount()):
            self.source_combo.addItem(page.table.item(row, 0).text(), row)
        self.source_combo.setCurrentIndex(max(0, page.current_preview_row()))
        source_row.addWidget(self.source_combo, 1)
        layout.addLayout(source_row)

        layout.addWidget(QLabel("Settings to copy:"))
        self.property_checks = {}
        for key, label, _column, checked in page.GROUP_FORMAT_FIELDS:
            check = QCheckBox(label)
            check.setChecked(checked)
            self.property_checks[key] = check
            layout.addWidget(check)
            check.toggled.connect(self.update_apply_button)
        note = QLabel(
            "Colormaps apply only to Continuous outputs. Manual-bin colors, labels, "
            "display limits, and data settings stay as entered for each output."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        layout.addWidget(QLabel("Apply to (choose one or more):"))
        self.targets_list = QListWidget()
        for row in range(page.table.rowCount()):
            item = QListWidgetItem(page.table.item(row, 0).text())
            item.setData(Qt.UserRole, row)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.targets_list.addItem(item)
        layout.addWidget(self.targets_list, 1)
        target_buttons = QHBoxLayout()
        self.select_all_button = QPushButton("Select all targets")
        self.clear_button = QPushButton("Clear targets")
        self.select_all_button.clicked.connect(lambda: self.set_targets_checked(True))
        self.clear_button.clicked.connect(lambda: self.set_targets_checked(False))
        target_buttons.addWidget(self.select_all_button)
        target_buttons.addWidget(self.clear_button)
        target_buttons.addStretch()
        layout.addLayout(target_buttons)

        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.apply_button = buttons.addButton(
            "Apply to selected outputs", QDialogButtonBox.AcceptRole
        )
        buttons.accepted.connect(self.apply_formatting)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.targets_list.itemChanged.connect(self.update_apply_button)
        self.source_combo.currentIndexChanged.connect(self.update_source)
        self.update_source()

    def selected_target_rows(self):
        """Return the rows selected to receive formatting."""
        return [
            self.targets_list.item(i).data(Qt.UserRole)
            for i in range(self.targets_list.count())
            if self.targets_list.item(i).flags() & Qt.ItemIsEnabled
            and self.targets_list.item(i).checkState() == Qt.Checked
        ]

    def selected_fields(self):
        """Return the display fields selected for copying."""
        return [
            key
            for key, check in self.property_checks.items()
            if check.isEnabled() and check.isChecked()
        ]

    def set_targets_checked(self, checked):
        """Set or clear the target checkboxes."""
        self.targets_list.blockSignals(True)
        try:
            for i in range(self.targets_list.count()):
                item = self.targets_list.item(i)
                item.setCheckState(
                    Qt.Checked if checked and item.flags() & Qt.ItemIsEnabled else Qt.Unchecked
                )
        finally:
            self.targets_list.blockSignals(False)
        self.update_apply_button()

    def update_source(self, *_args):
        """Update the formatting source shown in the dialog."""
        source_row = self.source_combo.currentData()
        self.targets_list.blockSignals(True)
        try:
            for i in range(self.targets_list.count()):
                item = self.targets_list.item(i)
                row = item.data(Qt.UserRole)
                is_source = row == source_row
                item.setText(
                    self.page.table.item(row, 0).text() + (" (source)" if is_source else "")
                )
                if is_source:
                    item.setCheckState(Qt.Unchecked)
                    item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
                else:
                    item.setFlags(item.flags() | Qt.ItemIsEnabled)
        finally:
            self.targets_list.blockSignals(False)
        for key, label, column, _checked in self.page.GROUP_FORMAT_FIELDS:
            widget = self.page.table.cellWidget(source_row, column)
            value = widget.currentText() if isinstance(widget, QComboBox) else widget.text()
            self.property_checks[key].setText(f"{label}: {value}")
        cmap_check = self.property_checks["colormap"]
        continuous = self.page.table.cellWidget(source_row, 1).currentText() == "Continuous"
        cmap_check.setEnabled(continuous)
        if not continuous:
            cmap_check.setChecked(False)
        self.update_apply_button()

    def update_apply_button(self, *_args):
        # Checkboxes are connected while constructing the dialog, before buttons exist.
        """Enable applying a valid formatting selection."""
        if not hasattr(self, "apply_button"):
            return
        rows = self.selected_target_rows()
        fields = self.selected_fields()
        eligible = [
            row
            for row in rows
            if any(
                key != "colormap"
                or self.page.table.cellWidget(row, 1).currentText() == "Continuous"
                for key in fields
            )
        ]
        self.apply_button.setEnabled(bool(eligible))
        if not rows:
            self.status_label.setText(
                "No target outputs selected. Nothing changes until you click Apply."
            )
        elif not fields:
            self.status_label.setText("Choose at least one setting to copy.")
        else:
            self.status_label.setText(
                f"{len(eligible)} of {len(rows)} selected outputs will receive the chosen settings."
            )

    def apply_formatting(self):
        """Copy the chosen fields and show any validation error."""
        try:
            self.page.apply_group_formatting(
                self.source_combo.currentData(), self.selected_target_rows(), self.selected_fields()
            )
        except ValueError as error:
            self.status_label.setText(str(error))
            return
        self.accept()


class DisplaySettingsPage(QWizardPage):
    """Edit visual settings and preview individual output maps."""

    GROUP_FORMAT_FIELDS = (
        ("tick_label_size", "Colorbar number size", 11, True),
        ("text_label_size", "Colorbar text size", 12, True),
        ("colorbar_side", "Colorbar side", 3, False),
        ("colormap", "Colormap", 2, False),
    )

    def open_group_formatting(self):
        """Open the dialog for copying formatting across maps."""
        if self.table.rowCount() < 2:
            return
        GroupFormattingDialog(self).exec()

    def apply_group_formatting(self, source_row, target_rows, fields):
        """Change only selected appearance widgets, preserving pending per-map edits."""
        definitions = {
            key: (label, column) for key, label, column, _default in self.GROUP_FORMAT_FIELDS
        }
        if not fields or any(key not in definitions for key in fields):
            raise ValueError("Choose at least one available appearance setting.")
        if not isinstance(source_row, int) or not 0 <= source_row < self.table.rowCount():
            raise ValueError("Choose a source output.")
        targets = list(dict.fromkeys(target_rows))
        if not targets or any(
            not isinstance(row, int) or not 0 <= row < self.table.rowCount() or row == source_row
            for row in targets
        ):
            raise ValueError("Choose one or more target outputs other than the source.")

        # Validate every selected value before touching any target widget.
        values = {}
        for key in fields:
            label, column = definitions[key]
            widget = self.table.cellWidget(source_row, column)
            value = widget.currentText() if isinstance(widget, QComboBox) else widget.text()
            if key in ("tick_label_size", "text_label_size"):
                value = value.strip()
                if (
                    not value.isascii()
                    or not value.isdigit()
                    or not LABEL_FONT_SIZE_MIN <= int(value) <= LABEL_FONT_SIZE_MAX
                ):
                    raise ValueError(
                        f"{label} in the source output must be a whole number from "
                        f"{LABEL_FONT_SIZE_MIN} to {LABEL_FONT_SIZE_MAX}. Edit it in the table and try again."
                    )
                value = str(int(value))
            if (
                key == "colormap"
                and self.table.cellWidget(source_row, 1).currentText() != "Continuous"
            ):
                raise ValueError("Choose a Continuous source output to copy its colormap.")
            values[key] = value

        updates = []
        changed_rows = set()
        for row in targets:
            for key, value in values.items():
                if (
                    key == "colormap"
                    and self.table.cellWidget(row, 1).currentText() != "Continuous"
                ):
                    continue
                widget = self.table.cellWidget(row, definitions[key][1])
                if isinstance(widget, QComboBox) and widget.findText(value) < 0:
                    raise ValueError(
                        "The source appearance setting is not available for a selected output."
                    )
                updates.append((widget, value))
                changed_rows.add(row)
        if not updates:
            raise ValueError(
                "The selected setting does not apply to the checked outputs. "
                "Colormaps can only be copied to Continuous outputs."
            )

        was_suppressed = self._preview_suppress
        self._preview_suppress = True
        try:
            for widget, value in updates:
                if isinstance(widget, QComboBox):
                    widget.setCurrentText(value)
                else:
                    widget.setText(value)
        finally:
            self._preview_suppress = was_suppressed
        source_name = self.table.item(source_row, 0).text()
        self.status_label.setText(
            f"Group formatting applied from {source_name} to {len(changed_rows)} output(s). "
            "You can still edit every output individually."
        )
        self.schedule_preview_update()

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(6, "Display settings"))
        self.setSubTitle("Set visualization parameters.")

        layout = QVBoxLayout()
        set_compact_layout(layout)

        add_compact_help_row(
            layout,
            self,
            "Choose colormaps, limits, colorbar labels, and optional manual bins.",
            "Display settings help",
            "Use this page to control how each selected output will appear in the exported figures. Each row corresponds to one direct map, ratio map, or custom formula map selected earlier.\n\n"
            "Continuous mode displays the map using a Matplotlib colormap and a minimum/maximum range. If the Disp min or Disp max field is left blank, Elementti uses the data minimum or maximum calculated for that output, shown in the Data min and Data max columns (rounded to at most four decimals). The Disp min and Disp max fields also accept at most four decimals. If values are clipped by a manual Disp min or Disp max, the colorbar endpoint is labeled with ≤ or ≥, for example ≥21, so the figure makes clear that values at and above the chosen maximum share the top color.\n\n"
            "Manual-bin mode groups values into user-defined intervals. Enter boundary values separated by commas, for example 0, 0.5, 1, 1.5, 2. If you use decimal commas, separate bin boundaries with semicolons, for example 0; 0,5; 1,0. You must provide one fewer color than the number of boundaries, because each interval needs one color.\n\n"
            "Colors can be common color names such as white, black, gray, red, orange, yellow, green, cyan, blue, purple, magenta, or brown. Hex colors are also accepted, for example #FFFFFF, #000000, #FF0000, #00FF00, #0000FF, and #FFA500.\n\n"
            "Colorbar labels and colorbar side can be adjusted for each output. These settings are saved in the project file and described in Detailed explanations.docx, so the figure preparation is traceable.\n\n"
            "Individual row editing is the default. The optional Group formatting button copies only the appearance settings you choose from one output to checked targets. Nothing is applied until you click Apply, and each row remains independently editable afterward. Colormap copying applies only to Continuous outputs; manual bins keep their own colors.\n\n"
            "The Tick size column sets the font size of the colorbar numbers for each output separately. It shows the size as a whole number (the normal size is 10); type any whole number from 8 to 20 to make the numbers smaller or larger. Each output can use its own tick size.\n\n"
            "The Text size column works the same way but sets the font size of the colorbar text label (the descriptive guide-bar label) for each output. It shows the size as a whole number (normally 10); type any whole number from 8 to 20.\n\n"
            "This page also lets you choose whether Elementti should export additional figures with physical scale bars. Pixel sizes are entered per input file in Step 4 and stored internally as µm/pixel. Step 4 can auto-convert clear metadata or typed entries using nm, µm/um, mm, cm, or m per pixel. If a scale-bar length is left blank, Elementti automatically chooses a clean rounded length close to one fifth to one fourth of each map width, using readable labels such as 500 nm, 20 µm, or 1 mm. If you enter a manual length, it must be large enough to be visible and not too large for the image.",
            how_keys=[("colour_scales", "How the colour scales work")],
        )

        scale_row_1 = QHBoxLayout()
        scale_row_1.addWidget(QLabel("Export additional figures with scale bar:"))
        self.scale_bar_enable_combo = QComboBox()
        self.scale_bar_enable_combo.addItems(["No", "Yes"])
        self.scale_bar_enable_combo.currentTextChanged.connect(self.update_scale_bar_controls)
        self.scale_bar_enable_combo.currentTextChanged.connect(self.schedule_preview_update)
        scale_row_1.addWidget(self.scale_bar_enable_combo)
        scale_row_1.addSpacing(10)
        scale_row_1.addWidget(QLabel("Scale-bar length (µm, optional):"))
        self.scale_bar_length_edit = QLineEdit()
        self.scale_bar_length_edit.setPlaceholderText("blank = automatic, e.g. 50")
        self.scale_bar_length_edit.setMaximumWidth(170)
        self.scale_bar_length_edit.textChanged.connect(self.schedule_preview_update)
        scale_row_1.addWidget(self.scale_bar_length_edit)
        scale_row_1.addSpacing(10)
        scale_row_1.addWidget(QLabel("Color:"))
        self.scale_bar_color_combo = QComboBox()
        self.scale_bar_color_combo.addItems(["white", "black", "yellow", "red", "blue"])
        self.scale_bar_color_combo.currentTextChanged.connect(self.schedule_preview_update)
        scale_row_1.addWidget(self.scale_bar_color_combo)
        scale_row_1.addSpacing(10)
        scale_row_1.addWidget(QLabel("Position:"))
        self.scale_bar_position_combo = QComboBox()
        self.scale_bar_position_combo.addItems(
            ["lower right", "lower left", "upper right", "upper left"]
        )
        self.scale_bar_position_combo.currentTextChanged.connect(self.schedule_preview_update)
        scale_row_1.addWidget(self.scale_bar_position_combo)
        scale_row_1.addSpacing(10)
        scale_row_1.addWidget(how_button(self, "scale_bar", "How the scale bar works"))
        scale_row_1.addStretch()
        layout.addLayout(scale_row_1)

        group_row = QHBoxLayout()
        self.group_format_button = QPushButton("Group formatting…")
        self.group_format_button.setToolTip(
            "Optionally copy selected appearance settings to checked outputs."
        )
        self.group_format_button.setEnabled(False)
        self.group_format_button.clicked.connect(self.open_group_formatting)
        group_row.addWidget(self.group_format_button)
        group_hint = QLabel(
            "Optional: copy appearance settings to several outputs. Each row stays editable."
        )
        group_hint.setWordWrap(True)
        group_row.addWidget(group_hint, 1)
        layout.addLayout(group_row)

        self.table = QTableWidget(0, 13)
        self.table.setHorizontalHeaderLabels(
            [
                "Output",
                "Mode",
                "Colormap",
                "Bar side",
                "Bar label",
                "Data min",
                "Data max",
                "Disp min",
                "Disp max",
                "Bins",
                "Bin colors",
                "Tick size",
                "Text size",
            ]
        )
        header = self.table.horizontalHeader()
        for col in range(13):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        # Bins and Bin colors stretch to absorb the remaining width.
        header.setSectionResizeMode(9, QHeaderView.Stretch)
        header.setSectionResizeMode(10, QHeaderView.Stretch)
        # The Disp min/max and Tick/Text size cells hold short editors that otherwise inherit a
        # wide default width under ResizeToContents. Give them compact fixed widths so they stop
        # crowding out Bins and Bin colors. Widths are sized to fit the column headers.
        for col, width in ((7, 78), (8, 78), (11, 70), (12, 70)):
            header.setSectionResizeMode(col, QHeaderView.Interactive)
            self.table.setColumnWidth(col, width)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.itemSelectionChanged.connect(self.schedule_preview_update)
        layout.addWidget(self.table)

        self.preview_title_label = QLabel("Live preview")
        self.preview_title_label.setStyleSheet("font-weight: 600;")
        layout.addWidget(self.preview_title_label)

        self.preview_figure = Figure(figsize=(8.0, 3.8), dpi=100)
        self.preview_canvas = FigureCanvas(self.preview_figure)
        self.preview_canvas.setMinimumHeight(340)
        self.preview_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.preview_canvas, stretch=1)
        self._display_export = None
        export_row = QHBoxLayout()
        self.display_image_button = QPushButton("Save this map…")
        self.display_image_button.clicked.connect(self.export_display_image)
        self.display_csv_button = QPushButton("Map CSV…")
        self.display_csv_button.clicked.connect(self.export_display_csv)
        export_row.addWidget(self.display_image_button)
        export_row.addWidget(self.display_csv_button)
        self.quick_export_status = QLabel("")
        export_row.addWidget(self.quick_export_status)
        export_row.addStretch()
        layout.addLayout(export_row)

        self.status_label = QLabel("Choose the display settings you want, then click Next.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.raw_arrays_cache = {}
        self.working_arrays_cache = {}
        self.output_arrays_cache = {}
        self._preview_suppress = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(180)
        self.preview_timer.timeout.connect(self.draw_selected_output_preview)

        set_page_layout(self, layout)

    @property
    def state(self) -> AppState:
        """Return the current project settings."""
        return self.wizard().state

    def initializePage(self):
        """Compute ranges and restore the display table on entry."""
        sb = self.state.scale_bar_settings
        self.scale_bar_enable_combo.setCurrentText("Yes" if sb.enabled else "No")
        self.scale_bar_length_edit.setText(sb.length_um)
        self.scale_bar_color_combo.setCurrentText(sb.color if sb.color else "white")
        self.scale_bar_position_combo.setCurrentText(sb.position if sb.position else "lower right")
        self.update_scale_bar_controls()

        try:
            self.refresh_preview_caches()
            self.populate_table()
            if self.table.rowCount() > 0:
                self.table.selectRow(0)
            self.draw_selected_output_preview()
            self.status_label.setText("Data min/max were calculated successfully.")
        except Exception as e:
            QMessageBox.warning(
                self,
                "Could not calculate data min/max",
                f"The app could not read one of the files with the current settings.\n\n{str(e)}",
            )
            self.preview_figure.clear()
            self.preview_canvas.draw_idle()
            self.status_label.setText(
                "There was a problem reading one of the files. Please go back and check earlier steps."
            )

    def export_display_csv(self):
        """Save the current map with display metadata and masked cells."""
        self.draw_selected_output_preview()
        snapshot = self._display_export
        if snapshot is None:
            return
        array, name, settings, masks, px = snapshot
        run_quick_export(
            self,
            name,
            "csv",
            lambda path: self.wizard().engine.save_display_csv(array, name, path, masks, px),
        )

    def export_display_image(self):
        """Save the displayed map as an image."""
        self.draw_selected_output_preview()
        snapshot = self._display_export
        if snapshot is None:
            return
        array, name, settings, masks, px = snapshot
        scale = copy.deepcopy(self.current_scale_bar_preview_settings())

        def write(path):
            old = self.state.scale_bar_settings
            self.state.scale_bar_settings = scale
            try:
                self.wizard().engine.save_map_figure(
                    array,
                    name,
                    settings,
                    path,
                    dpi=self.state.figure_dpi,
                    mask_layers=masks,
                    add_scale_bar=scale.enabled and px is not None,
                    pixel_size_um=px,
                )
            finally:
                self.state.scale_bar_settings = old

        run_quick_export(self, name, "png", write)

    def get_output_names(self) -> List[str]:
        """List map and derived output names in display order."""
        return self.state.get_output_names()

    def default_colormap_for_output(self, output_name: str) -> str:
        """Suggest a colour map from the output name."""
        if "/" in output_name:
            return "plasma"
        lower = output_name.lower()
        if lower == "fe":
            return "inferno"
        if lower == "o":
            return "viridis"
        if is_grayscale_name(output_name):
            return "gray"
        return "viridis"

    def ensure_default_display_settings_exist(self):
        """Fill in missing display settings for current outputs."""
        self.state.prune_display_settings_to_current_outputs()

        for output_name in self.get_output_names():
            if output_name in self.state.display_settings:
                continue

            self.state.display_settings[output_name] = OutputDisplaySettings(
                mode="Continuous",
                colormap=self.default_colormap_for_output(output_name),
                colorbar_side="right",
                colorbar_label=default_colorbar_label(output_name),
                display_min="",
                display_max="",
            )

    def populate_table(self):
        """Fill the display table from project settings and calculated ranges."""
        self.wizard().engine.compute_output_stats()
        self.ensure_default_display_settings_exist()
        self.table.setRowCount(0)

        for output_name in self.get_output_names():
            row = self.table.rowCount()
            self.table.insertRow(row)

            settings = self.state.display_settings[output_name]
            min_val, max_val = self.state.processed_min_max_by_name.get(output_name, (None, None))

            output_item = QTableWidgetItem(output_name)
            output_item.setFlags(output_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, output_item)

            mode_combo = QComboBox()
            mode_combo.addItems(["Continuous", "Manual bins"])
            mode_combo.setCurrentText(settings.mode)
            mode_combo.currentTextChanged.connect(lambda _text, r=row: self.on_mode_changed(r))
            mode_combo.currentTextChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 1, mode_combo)

            cmap_combo = QComboBox()
            cmap_combo.addItems(
                [
                    "viridis",
                    "inferno",
                    "plasma",
                    "magma",
                    "cividis",
                    "gray",
                    "hot",
                    "jet",
                    "green",
                    "red",
                    "blue",
                    "yellow",
                    "orange",
                    "purple",
                    "cyan",
                    "brown",
                ]
            )
            cmap_combo.setCurrentText(settings.colormap)
            cmap_combo.currentTextChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 2, cmap_combo)

            side_combo = QComboBox()
            side_combo.addItems(["right", "left"])
            side_combo.setCurrentText(settings.colorbar_side)
            side_combo.currentTextChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 3, side_combo)

            colorbar_label_edit = QLineEdit(settings.colorbar_label)
            colorbar_label_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 4, colorbar_label_edit)

            min_item = QTableWidgetItem("" if min_val is None else format_table_number_4dp(min_val))
            min_item.setFlags(min_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 5, min_item)

            max_item = QTableWidgetItem("" if max_val is None else format_table_number_4dp(max_val))
            max_item.setFlags(max_item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 6, max_item)

            display_min_edit = QLineEdit(settings.display_min)
            display_min_edit.setPlaceholderText("(auto)")
            display_min_edit.setToolTip(
                "Display minimum. Leave blank to use the data minimum (Data min). At most 4 decimals."
            )
            display_min_edit.setValidator(
                QRegularExpressionValidator(
                    QRegularExpression(r"^-?\d*(\.\d{0,4})?$"), display_min_edit
                )
            )
            display_min_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 7, display_min_edit)

            display_max_edit = QLineEdit(settings.display_max)
            display_max_edit.setPlaceholderText("(auto)")
            display_max_edit.setToolTip(
                "Display maximum. Leave blank to use the data maximum (Data max). At most 4 decimals."
            )
            display_max_edit.setValidator(
                QRegularExpressionValidator(
                    QRegularExpression(r"^-?\d*(\.\d{0,4})?$"), display_max_edit
                )
            )
            display_max_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 8, display_max_edit)

            bins_edit = QLineEdit(settings.bins)
            bins_edit.setPlaceholderText("Example: 0, 0.5, 1, 1.5, 2")
            bins_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 9, bins_edit)

            bin_colors_edit = QLineEdit(settings.bin_colors)
            bin_colors_edit.setPlaceholderText("Example: blue, green, yellow, red or #FF0000")
            bin_colors_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 10, bin_colors_edit)

            number_size_edit = QLineEdit(normalize_label_font_size(settings.tick_label_size))
            number_size_edit.setValidator(
                QIntValidator(LABEL_FONT_SIZE_MIN, LABEL_FONT_SIZE_MAX, number_size_edit)
            )
            number_size_edit.setToolTip(
                f"Font size of the colorbar numbers for this output. Whole number from {LABEL_FONT_SIZE_MIN} to {LABEL_FONT_SIZE_MAX}."
            )
            number_size_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 11, number_size_edit)

            text_size_edit = QLineEdit(normalize_label_font_size(settings.text_label_size))
            text_size_edit.setValidator(
                QIntValidator(LABEL_FONT_SIZE_MIN, LABEL_FONT_SIZE_MAX, text_size_edit)
            )
            text_size_edit.setToolTip(
                f"Font size of the colorbar text label for this output. Whole number from {LABEL_FONT_SIZE_MIN} to {LABEL_FONT_SIZE_MAX}."
            )
            text_size_edit.textChanged.connect(self.schedule_preview_update)
            self.table.setCellWidget(row, 12, text_size_edit)

            self.on_mode_changed(row)

        self.group_format_button.setEnabled(self.table.rowCount() > 1)

    def on_mode_changed(self, row):
        """Switch between continuous colours and manual bins."""
        mode_combo = self.table.cellWidget(row, 1)
        cmap_combo = self.table.cellWidget(row, 2)
        bins_edit = self.table.cellWidget(row, 9)
        bin_colors_edit = self.table.cellWidget(row, 10)

        if mode_combo.currentText() == "Manual bins":
            bins_edit.setEnabled(True)
            bin_colors_edit.setEnabled(True)
            cmap_combo.setEnabled(False)
        else:
            bins_edit.setEnabled(False)
            bin_colors_edit.setEnabled(False)
            cmap_combo.setEnabled(True)

    def refresh_preview_caches(self):
        """Rebuild the arrays used for map previews."""
        self.raw_arrays_cache = self.wizard().engine.load_raw_arrays()
        self.working_arrays_cache = self.wizard().engine.apply_processing_rules(
            self.raw_arrays_cache
        )
        self.output_arrays_cache = self.wizard().engine.build_output_arrays(
            self.raw_arrays_cache,
            self.working_arrays_cache,
        )

    def schedule_preview_update(self, *_args):
        """Queue a redraw after the current edit."""
        if self._preview_suppress:
            return
        self.preview_timer.start()

    def current_preview_row(self) -> int:
        """Identify the table row used for the preview."""
        row = self.table.currentRow()
        if row < 0 and self.table.rowCount() > 0:
            row = 0
        return row

    def build_display_settings_from_row(self, row: int) -> Optional[OutputDisplaySettings]:
        """Read the display fields for one output."""
        if row < 0 or row >= self.table.rowCount():
            return None
        output_name = self.table.item(row, 0).text().strip()
        return OutputDisplaySettings(
            mode=self.table.cellWidget(row, 1).currentText().strip(),
            colormap=self.table.cellWidget(row, 2).currentText().strip(),
            colorbar_side=self.table.cellWidget(row, 3).currentText().strip(),
            colorbar_label=self.table.cellWidget(row, 4).text().strip()
            or default_colorbar_label(output_name),
            display_min=self.table.cellWidget(row, 7).text().strip(),
            display_max=self.table.cellWidget(row, 8).text().strip(),
            bins=self.table.cellWidget(row, 9).text().strip(),
            bin_colors=self.table.cellWidget(row, 10).text().strip(),
            tick_label_size=normalize_label_font_size(self.table.cellWidget(row, 11).text()),
            text_label_size=normalize_label_font_size(self.table.cellWidget(row, 12).text()),
        )

    def current_scale_bar_preview_settings(self) -> ScaleBarSettings:
        """Collect the current scale bar options for the preview."""
        return ScaleBarSettings(
            enabled=(self.scale_bar_enable_combo.currentText() == "Yes"),
            length_um=self.scale_bar_length_edit.text().strip(),
            color=self.scale_bar_color_combo.currentText().strip(),
            position=self.scale_bar_position_combo.currentText().strip(),
        )

    def draw_selected_output_preview(self):
        """Draw the selected map and its overlays."""
        self._display_export = None
        self.display_csv_button.setEnabled(False)
        self.display_image_button.setEnabled(False)
        self.preview_figure.clear()
        ax = self.preview_figure.add_subplot(111)
        row = self.current_preview_row()
        if row < 0:
            ax.text(0.5, 0.5, "No output selected", ha="center", va="center")
            ax.set_axis_off()
            self.preview_title_label.setText("Live preview")
            self.preview_canvas.draw_idle()
            return

        output_name = self.table.item(row, 0).text().strip()
        self.preview_title_label.setText(f"Live preview: {output_name}")

        if output_name not in self.output_arrays_cache:
            try:
                self.refresh_preview_caches()
            except Exception as e:
                ax.text(
                    0.5, 0.5, f"Preview unavailable:\n{str(e)}", ha="center", va="center", wrap=True
                )
                ax.set_axis_off()
                self.preview_canvas.draw_idle()
                return

        if output_name not in self.output_arrays_cache:
            available = (
                ", ".join(self.output_arrays_cache.keys()) if self.output_arrays_cache else "none"
            )
            ax.text(
                0.5,
                0.5,
                f"Preview unavailable for '{output_name}'.\nAvailable outputs: {available}",
                ha="center",
                va="center",
                wrap=True,
            )
            ax.set_axis_off()
            self.preview_canvas.draw_idle()
            return

        settings = self.build_display_settings_from_row(row)
        array = self.output_arrays_cache[output_name]
        mask_layers = self.wizard().engine.build_grayscale_mask_layers(
            self.raw_arrays_cache, output_name=output_name
        )

        pixel_size_um = None
        try:
            pixel_size_um = self.wizard().engine.get_pixel_size_um_for_output(output_name)
        except Exception:
            pixel_size_um = None

        old_scale_settings = self.state.scale_bar_settings
        self.state.scale_bar_settings = self.current_scale_bar_preview_settings()
        try:
            self.wizard().engine.plot_output_map_axis(
                ax,
                array,
                output_name,
                settings,
                mask_layers=mask_layers,
                line_coords=None,
                show_colorbar=True,
                add_scale_bar=self.state.scale_bar_settings.enabled and (pixel_size_um is not None),
                pixel_size_um=pixel_size_um,
            )
            self._display_export = (
                array,
                output_name,
                copy.deepcopy(settings),
                mask_layers,
                pixel_size_um,
            )
            self.display_csv_button.setEnabled(True)
            self.display_image_button.setEnabled(True)
        except Exception as e:
            self.preview_figure.clear()
            ax = self.preview_figure.add_subplot(111)
            ax.text(
                0.5, 0.5, f"Preview unavailable:\n{str(e)}", ha="center", va="center", wrap=True
            )
            ax.set_axis_off()
        finally:
            self.state.scale_bar_settings = old_scale_settings

        self.preview_figure.tight_layout()
        self.preview_canvas.draw_idle()

    def update_scale_bar_controls(self):
        """Enable the scale controls according to the current choice."""
        enabled = self.scale_bar_enable_combo.currentText() == "Yes"
        for widget in [
            self.scale_bar_length_edit,
            self.scale_bar_color_combo,
            self.scale_bar_position_combo,
        ]:
            widget.setEnabled(enabled)
        self.schedule_preview_update()

    def validate_number_or_blank(self, value_text: str, field_name: str, output_name: str) -> bool:
        """Accept a blank numerical field or check the entered value."""
        if value_text.strip() == "":
            return True
        try:
            parse_float_user_text(value_text, field_name)
        except ValueError:
            QMessageBox.warning(
                self,
                "Invalid number",
                f"{field_name} for '{output_name}' must be a number or left blank.",
            )
            return False
        return True

    def validate_bins(self, bins_text: str, output_name: str) -> bool:
        """Check the manual boundaries for one output."""
        if bins_text.strip() == "":
            QMessageBox.warning(
                self,
                "Missing bins",
                f"Please enter manual bins for '{output_name}', or change its mode.",
            )
            return False

        parts = split_numeric_list_text(bins_text)
        if len(parts) < 2:
            QMessageBox.warning(
                self,
                "Not enough bins",
                f"Manual bins for '{output_name}' must contain at least two numbers.",
            )
            return False

        try:
            values = parse_bins_text(bins_text)
        except ValueError:
            QMessageBox.warning(
                self,
                "Invalid bins",
                f"All manual bin boundaries for '{output_name}' must be numbers separated by commas.",
            )
            return False

        for i in range(len(values) - 1):
            if values[i] >= values[i + 1]:
                QMessageBox.warning(
                    self,
                    "Invalid bins order",
                    f"Manual bin boundaries for '{output_name}' must increase from left to right.",
                )
                return False

        return True

    def validate_bin_colors(self, bin_colors_text: str, bins_text: str, output_name: str) -> bool:
        """Check the list of colours against the manual intervals."""
        if bin_colors_text.strip() == "":
            QMessageBox.warning(
                self,
                "Missing bin colors",
                f"Please enter manual bin colors for '{output_name}', or change its mode.",
            )
            return False

        colors = [c.strip() for c in bin_colors_text.split(",") if c.strip()]
        bins = parse_bins_text(bins_text)
        expected_color_count = len(bins) - 1

        if len(colors) != expected_color_count:
            QMessageBox.warning(
                self,
                "Wrong number of bin colors",
                f"For '{output_name}', you entered {len(colors)} colors but need {expected_color_count} colors.\n\n"
                f"If your boundaries are {bins_text}, then the bins are made between each neighboring pair.\n"
                f"So {len(bins)} boundary numbers need exactly {expected_color_count} colors.",
            )
            return False

        for color in colors:
            if not is_color_like(color):
                QMessageBox.warning(
                    self,
                    "Invalid color",
                    f"'{color}' is not a valid color for '{output_name}'.\n\n"
                    f"Use names like blue, green, yellow, red, orange, purple, black, white, gray,\n"
                    f"or use hex codes like #FF0000.",
                )
                return False

        return True

    def validatePage(self):
        """Check the display and scale fields before continuing."""
        output_names = self.get_output_names()
        if output_names and self.table.rowCount() == 0:
            QMessageBox.warning(
                self,
                "Display settings unavailable",
                "The display table is empty because the current files or processing settings could not be read.",
            )
            return False

        result: dict[str, OutputDisplaySettings] = {}

        for row in range(self.table.rowCount()):
            output_name = self.table.item(row, 0).text()

            mode = self.table.cellWidget(row, 1).currentText().strip()
            cmap = self.table.cellWidget(row, 2).currentText().strip()
            colorbar_side = self.table.cellWidget(row, 3).currentText().strip()
            colorbar_label = self.table.cellWidget(row, 4).text().strip()
            display_min_text = self.table.cellWidget(row, 7).text().strip()
            display_max_text = self.table.cellWidget(row, 8).text().strip()
            bins_text = self.table.cellWidget(row, 9).text().strip()
            bin_colors_text = self.table.cellWidget(row, 10).text().strip()
            number_size_text = normalize_label_font_size(self.table.cellWidget(row, 11).text())
            text_size_text = normalize_label_font_size(self.table.cellWidget(row, 12).text())

            if not self.validate_number_or_blank(display_min_text, "Display minimum", output_name):
                return False
            if not self.validate_number_or_blank(display_max_text, "Display maximum", output_name):
                return False

            if (
                display_min_text
                and display_max_text
                and parse_float_user_text(display_min_text, "Display minimum")
                >= parse_float_user_text(display_max_text, "Display maximum")
            ):
                QMessageBox.warning(
                    self,
                    "Invalid range",
                    f"For '{output_name}', display minimum must be smaller than display maximum.",
                )
                return False

            if mode == "Manual bins":
                if not self.validate_bins(bins_text, output_name):
                    return False
                if not self.validate_bin_colors(bin_colors_text, bins_text, output_name):
                    return False

            result[output_name] = OutputDisplaySettings(
                mode=mode,
                colormap=cmap,
                colorbar_side=colorbar_side,
                colorbar_label=colorbar_label or default_colorbar_label(output_name),
                display_min=display_min_text,
                display_max=display_max_text,
                bins=bins_text,
                bin_colors=bin_colors_text,
                tick_label_size=number_size_text,
                text_label_size=text_size_text,
            )

        scale_enabled = self.scale_bar_enable_combo.currentText() == "Yes"
        scale_bar_length_text = self.scale_bar_length_edit.text().strip()
        if scale_enabled:
            manual_scale_length_value = None
            if scale_bar_length_text != "":
                try:
                    manual_scale_length_value = parse_float_user_text(
                        scale_bar_length_text, "Scale-bar length (µm)"
                    )
                    if manual_scale_length_value <= 0:
                        raise ValueError
                    scale_bar_length_text = format_detected_float(manual_scale_length_value)
                except ValueError:
                    QMessageBox.warning(
                        self,
                        "Invalid scale-bar length",
                        "Scale-bar length (µm) must be a number greater than zero, or left blank for automatic length.",
                    )
                    return False

            missing_or_invalid = []
            for output_name in output_names:
                try:
                    pixel_size_value = self.wizard().engine.get_pixel_size_um_for_output(
                        output_name
                    )
                except ValueError as e:
                    QMessageBox.warning(self, "Invalid scale-bar pixel size", str(e))
                    return False
                if pixel_size_value is None:
                    missing_or_invalid.append(output_name)
                    continue

                if manual_scale_length_value is not None:
                    shape = None
                    if output_name in self.state.processed_min_max_by_name:
                        try:
                            # Use loaded arrays only when needed for manual scale-bar validation.
                            raw_arrays = self.wizard().engine.load_raw_arrays()
                            working_arrays = self.wizard().engine.apply_processing_rules(raw_arrays)
                            output_arrays = self.wizard().engine.build_output_arrays(
                                raw_arrays, working_arrays
                            )
                            if output_name in output_arrays:
                                shape = output_arrays[output_name].shape
                        except Exception:
                            shape = None
                    if shape is not None:
                        rows, cols = shape
                        length_px = manual_scale_length_value / pixel_size_value
                        if length_px < 10:
                            QMessageBox.warning(
                                self,
                                "Scale bar too small",
                                f"The manual scale bar for '{output_name}' would be only {length_px:.1f} pixels long. "
                                "Choose a longer value, or leave the length blank so Elementti chooses an automatic clean value.",
                            )
                            return False
                        if length_px > cols * 0.50:
                            QMessageBox.warning(
                                self,
                                "Scale bar too large",
                                f"The manual scale bar for '{output_name}' would be {length_px:.1f} pixels long, "
                                f"which is more than half of the image width ({cols} pixels). Choose a shorter value, "
                                "or leave the length blank so Elementti chooses an automatic clean value.",
                            )
                            return False

            if missing_or_invalid:
                QMessageBox.warning(
                    self,
                    "Missing pixel size",
                    "Scale-bar export is enabled, but these selected outputs do not have usable pixel-size information:\n\n"
                    + "\n".join(f"- {name}" for name in missing_or_invalid)
                    + "\n\nPlease go back to Step 4 and enter Pixel size (µm/pixel), or choose No for scale-bar export.",
                )
                return False

        self.state.display_settings = result
        self.state.scale_bar_settings = ScaleBarSettings(
            enabled=scale_enabled,
            length_um=scale_bar_length_text,
            color=self.scale_bar_color_combo.currentText().strip(),
            position=self.scale_bar_position_combo.currentText().strip(),
        )
        return True
