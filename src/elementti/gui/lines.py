"""Select a transect and preview and export its profiles."""

import copy
import csv
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.colors import is_color_like
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)

from elementti.figures import align_map_chart
from elementti.gui.exports import run_quick_export
from elementti.gui.help import how_button, show_help
from elementti.gui.steps import PageIds, step_title
from elementti.gui.widgets import set_page_layout
from elementti.numbers import TICK_LABEL_SIZE_OPTIONS, parse_float_user_text, parse_tick_label_size
from elementti.plotting import DEFAULT_FONT_NAME
from elementti.reports.csv import area_csv_cell
from elementti.settings import (
    DEFAULT_LINE_PROFILE_COLORS,
    AppState,
    LineProfileCurveSettings,
    OutputDisplaySettings,
    default_colorbar_label,
    is_grayscale_name,
    normalize_line_profile_legend_position,
)


class LineProfileIntroPage(QWizardPage):
    """Ask whether to include a line profile."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(7, "Line profile"))
        self.setSubTitle("Choose whether to create an optional line-profile figure.")

        layout = QVBoxLayout()
        layout.setContentsMargins(32, 28, 32, 28)
        layout.setSpacing(12)

        card = QFrame()
        card.setObjectName("optionalDecisionCard")
        card.setMinimumWidth(760)
        card.setMaximumWidth(1100)
        card.setMinimumHeight(220)
        card.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
        card.setStyleSheet(
            "QFrame#optionalDecisionCard { background: white; border: 1px solid #d6d6d6; border-radius: 8px; }"
        )
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(22, 18, 22, 18)
        card_layout.setSpacing(14)

        title_label = QLabel("Optional line profile / transect")
        title_label.setStyleSheet("font-weight: 700; font-size: 15px;")
        card_layout.addWidget(title_label)

        summary_label = QLabel(
            "Choose Yes if you want to draw a line across one map or reference image and generate a two-panel figure: "
            "the left panel shows the selected map with the transect line, and the right panel shows the selected elemental or ratio values along that line. "
            "Choose No if you only want the normal exported maps, ratios, custom formulas, CSV files, and methods summary."
        )
        summary_label.setWordWrap(True)
        summary_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        card_layout.addWidget(summary_label)

        choice_row = QHBoxLayout()
        choice_row.setSpacing(10)
        choice_row.addWidget(QLabel("Create line profile / transect:"))
        self.enable_combo = QComboBox()
        self.enable_combo.addItems(["No", "Yes"])
        self.enable_combo.setMinimumWidth(110)
        choice_row.addWidget(self.enable_combo)
        choice_row.addStretch()
        card_layout.addLayout(choice_row)

        layout.addWidget(card, 0, Qt.AlignTop)
        layout.addStretch()

        set_page_layout(self, layout, scrollable=False)

    @property
    def state(self) -> AppState:
        """Return the current project settings."""
        return self.wizard().state

    def initializePage(self):
        """Restore the line profile choice."""
        self.enable_combo.setCurrentText(
            "Yes" if self.state.line_profile_settings.enabled else "No"
        )

    def validatePage(self):
        """Record whether a line profile is requested."""
        self.state.line_profile_settings.enabled = self.enable_combo.currentText() == "Yes"
        return True

    def nextId(self):
        """Continue to the line editor or the next optional analysis."""
        if self.enable_combo.currentText() == "Yes":
            return PageIds.PAGE_LINE_PROFILE
        return PageIds.PAGE_AREA_ANALYSIS_INTRO


class LineProfilePage(QWizardPage):
    """Edit the sample line, curve choices and distance axis."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(7, "Line-profile settings"))
        self.setSubTitle("Draw a line and preview the combined two-panel figure.")

        self.raw_arrays_cache: Dict[str, np.ndarray] = {}
        self.output_arrays_cache: Dict[str, np.ndarray] = {}
        self.preview_point: Optional[Tuple[float, float]] = None
        self._updating_controls = False
        self._last_profile_data = None

        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Compact top controls. Detailed instructions are moved into help popups so the page
        # remains usable on laptop screens.
        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        self.enable_combo = QComboBox()
        self.enable_combo.addItems(["No", "Yes"])
        self.enable_combo.currentTextChanged.connect(self.on_controls_changed)
        self.enable_combo.setVisible(False)

        top_row.addWidget(QLabel("Background:"))
        self.base_output_combo = QComboBox()
        self.base_output_combo.currentTextChanged.connect(self.on_base_output_changed)
        top_row.addWidget(self.base_output_combo, stretch=1)

        self.clear_line_button = QPushButton("Clear / redraw line")
        self.clear_line_button.clicked.connect(self.clear_line)
        top_row.addWidget(self.clear_line_button)

        top_row.addWidget(how_button(self, "line_profile"))
        top_row.addWidget(
            self.make_help_button(
                "Line profile help",
                "Use this optional page to extract a line profile, also called a transect, from one or more selected maps, ratio maps, or custom formula maps. A line profile shows how selected values change along a line drawn across the map.\n\n"
                "Choose the background output shown on the left. The background is used to help you position the line; the curves plotted on the right are selected separately in the Profiles tab.\n\n"
                "To draw the line, click once on the map to set the start point. Move the mouse to preview the line position, then click a second time to set the end point. The profile plot updates immediately after the second click. Click 'Clear / redraw line' if you want to choose a different transect.\n\n"
                "In the Profiles tab, select which outputs should be plotted, choose the curve colors, set line widths, and choose whether the plot should show raw values, normalized 0-1 values, or values normalized by maximum. Colors can be normal color names such as blue, orange, green, red, black, or hex codes such as #FF0000. Normalization affects only the plotted line-profile display; the exported CSV still stores the extracted numerical values.\n\n"
                "The line coordinates are shown in editable boxes under the preview. You can draw the line with the mouse, or type/change the start and end x-y coordinates manually. Coordinates are entered in pixels, but the profile x-axis automatically uses nm, µm, or mm when a pixel size is available. The exported CSV keeps both pixel distance and the plotted physical distance.\n\n"
                "In the Style tab, edit the optional left image title/x-label/guide-bar label and the line-profile title/labels. Leave the x-label blank for automatic physical-distance labeling. Optional left and right y-axis ranges let you zoom into a chosen value interval. When single-element curves and ratio-like curves are selected together, Elementti plots single-element values on the left y-axis and ratios on the right y-axis. If only ratios are selected, they are plotted on the left y-axis.\n\n"
                "By default, the legend is placed inside the plot with a small amount of reserved space so that it is less likely to cover the curves. In the Style tab, you can move the legend outside to the right as a vertical legend when many curves make the plot crowded.",
            )
        )
        layout.addLayout(top_row)

        # Combined preview area. The live view matches the exported two-panel figure:
        # left = map with the selected transect, right = line-profile plot.
        self.combined_figure = Figure(figsize=(8.4, 3.4), dpi=100)
        self.combined_canvas = FigureCanvas(self.combined_figure)
        self.combined_canvas.setMinimumSize(480, 270)
        self.combined_canvas.setMaximumHeight(340)
        self.combined_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.map_ax = self.combined_figure.add_subplot(121)
        self.profile_ax = self.combined_figure.add_subplot(122)

        self.combined_canvas.mpl_connect("button_press_event", self.on_map_click)
        self.combined_canvas.mpl_connect("motion_notify_event", self.on_map_motion)
        layout.addWidget(self.combined_canvas, alignment=Qt.AlignCenter)
        export_row = QHBoxLayout()
        self.profile_map_button = QPushButton("Save map…")
        self.profile_map_button.clicked.connect(self.export_profile_map)
        self.line_csv_button = QPushButton("Line coordinates CSV…")
        self.line_csv_button.clicked.connect(self.export_line_coordinates)
        self.profile_image_button = QPushButton("Save chart…")
        self.profile_image_button.clicked.connect(self.export_profile_image)
        self.profile_csv_button = QPushButton("Profile CSV…")
        self.profile_csv_button.clicked.connect(self.export_profile_csv)
        export_row.addWidget(self.profile_map_button)
        export_row.addWidget(self.line_csv_button)
        export_row.addStretch(3)
        export_row.addWidget(self.profile_image_button)
        export_row.addWidget(self.profile_csv_button)
        export_row.addStretch(1)
        layout.addLayout(export_row)

        coord_row = QHBoxLayout()
        coord_row.setSpacing(6)
        coord_row.addWidget(QLabel("Line coordinates (pixels):"))

        self.start_x_edit = QLineEdit()
        self.start_x_edit.setPlaceholderText("start x")
        self.start_x_edit.setMaximumWidth(80)
        self.start_x_edit.textChanged.connect(self.on_coordinate_text_changed)
        coord_row.addWidget(QLabel("Start x"))
        coord_row.addWidget(self.start_x_edit)

        self.start_y_edit = QLineEdit()
        self.start_y_edit.setPlaceholderText("start y")
        self.start_y_edit.setMaximumWidth(80)
        self.start_y_edit.textChanged.connect(self.on_coordinate_text_changed)
        coord_row.addWidget(QLabel("Start y"))
        coord_row.addWidget(self.start_y_edit)

        self.end_x_edit = QLineEdit()
        self.end_x_edit.setPlaceholderText("end x")
        self.end_x_edit.setMaximumWidth(80)
        self.end_x_edit.textChanged.connect(self.on_coordinate_text_changed)
        coord_row.addWidget(QLabel("End x"))
        coord_row.addWidget(self.end_x_edit)

        self.end_y_edit = QLineEdit()
        self.end_y_edit.setPlaceholderText("end y")
        self.end_y_edit.setMaximumWidth(80)
        self.end_y_edit.textChanged.connect(self.on_coordinate_text_changed)
        coord_row.addWidget(QLabel("End y"))
        coord_row.addWidget(self.end_y_edit)
        coord_row.addStretch()
        layout.addLayout(coord_row)

        # Compact tabbed controls. This prevents the page from becoming too tall on laptops.
        self.tabs = QTabWidget()

        profiles_tab = QWidget()
        profiles_layout = QVBoxLayout(profiles_tab)
        profiles_layout.setContentsMargins(6, 6, 6, 6)
        profiles_layout.setSpacing(5)

        profile_controls_row = QHBoxLayout()
        profile_controls_row.addWidget(QLabel("Normalization:"))
        self.normalize_combo = QComboBox()
        self.normalize_combo.addItems(["Raw values", "Normalize 0-1", "Normalize by maximum"])
        self.normalize_combo.currentTextChanged.connect(self.on_controls_changed)
        profile_controls_row.addWidget(self.normalize_combo)
        profile_controls_row.addStretch()
        profiles_layout.addLayout(profile_controls_row)

        self.curve_table = QTableWidget(0, 4)
        self.curve_table.setHorizontalHeaderLabels(["Output", "Plot", "Line color", "Line width"])
        self.curve_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.curve_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.curve_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.curve_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.curve_table.verticalHeader().setVisible(False)
        self.curve_table.setAlternatingRowColors(True)
        self.curve_table.setMinimumHeight(130)
        self.curve_table.itemChanged.connect(self.on_curve_table_changed)
        profiles_layout.addWidget(self.curve_table)
        self.tabs.addTab(profiles_tab, "Profiles")

        style_tab = QWidget()
        style_layout = QVBoxLayout(style_tab)
        style_layout.setContentsMargins(6, 6, 6, 6)
        style_layout.setSpacing(5)

        image_section_label = QLabel("Left image panel")
        image_section_label.setStyleSheet("font-weight: 600;")
        style_layout.addWidget(image_section_label)

        image_title_row = QHBoxLayout()
        image_title_row.addWidget(QLabel("Title:"))
        self.image_title_edit = QLineEdit()
        self.image_title_edit.setPlaceholderText("Optional image-panel title")
        self.image_title_edit.textChanged.connect(self.on_controls_changed)
        image_title_row.addWidget(self.image_title_edit, stretch=1)
        style_layout.addLayout(image_title_row)

        image_axis_row = QHBoxLayout()
        image_axis_row.addWidget(QLabel("X label:"))
        self.image_x_label_edit = QLineEdit()
        self.image_x_label_edit.setPlaceholderText("Optional")
        self.image_x_label_edit.textChanged.connect(self.on_controls_changed)
        image_axis_row.addWidget(self.image_x_label_edit, stretch=1)
        image_axis_row.addWidget(QLabel("Guide-bar label:"))
        self.image_y_label_edit = QLineEdit()
        self.image_y_label_edit.setPlaceholderText("Optional; replaces guide-bar label")
        self.image_y_label_edit.textChanged.connect(self.on_controls_changed)
        image_axis_row.addWidget(self.image_y_label_edit, stretch=1)
        style_layout.addLayout(image_axis_row)

        profile_section_label = QLabel("Right line-profile panel")
        profile_section_label.setStyleSheet("font-weight: 600;")
        style_layout.addWidget(profile_section_label)

        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("Title:"))
        self.title_edit = QLineEdit()
        self.title_edit.textChanged.connect(self.on_controls_changed)
        title_row.addWidget(self.title_edit, stretch=1)
        style_layout.addLayout(title_row)

        axis_row = QHBoxLayout()
        axis_row.addWidget(QLabel("X label:"))
        self.x_label_edit = QLineEdit()
        self.x_label_edit.setToolTip(
            "Distance label under the line-profile plot. It starts filled with the automatic "
            "distance label as normal text; edit it freely, or clear it to show no x-axis label."
        )
        self.x_label_edit.textEdited.connect(self.on_x_label_edited)
        axis_row.addWidget(self.x_label_edit, stretch=1)
        axis_row.addWidget(QLabel("Left Y label:"))
        self.y_label_edit = QLineEdit()
        self.y_label_edit.textChanged.connect(self.on_controls_changed)
        axis_row.addWidget(self.y_label_edit, stretch=1)
        style_layout.addLayout(axis_row)

        y_range_row = QHBoxLayout()
        y_range_row.addWidget(QLabel("Left Y range:"))
        self.y_min_edit = QLineEdit()
        self.y_min_edit.setPlaceholderText("auto min")
        self.y_min_edit.setMaximumWidth(80)
        self.y_min_edit.textChanged.connect(self.on_controls_changed)
        y_range_row.addWidget(self.y_min_edit)
        self.y_max_edit = QLineEdit()
        self.y_max_edit.setPlaceholderText("auto max")
        self.y_max_edit.setMaximumWidth(80)
        self.y_max_edit.textChanged.connect(self.on_controls_changed)
        y_range_row.addWidget(self.y_max_edit)
        y_range_row.addSpacing(12)
        y_range_row.addWidget(QLabel("Right Y range:"))
        self.right_y_min_edit = QLineEdit()
        self.right_y_min_edit.setPlaceholderText("auto min")
        self.right_y_min_edit.setMaximumWidth(80)
        self.right_y_min_edit.textChanged.connect(self.on_controls_changed)
        y_range_row.addWidget(self.right_y_min_edit)
        self.right_y_max_edit = QLineEdit()
        self.right_y_max_edit.setPlaceholderText("auto max")
        self.right_y_max_edit.setMaximumWidth(80)
        self.right_y_max_edit.textChanged.connect(self.on_controls_changed)
        y_range_row.addWidget(self.right_y_max_edit)
        y_range_row.addStretch()
        style_layout.addLayout(y_range_row)

        legend_row = QHBoxLayout()
        legend_row.addWidget(QLabel("Legend:"))
        self.legend_position_combo = QComboBox()
        self.legend_position_combo.addItems(["Inside plot", "Outside right"])
        self.legend_position_combo.setToolTip(
            "Move the line-profile legend outside the plot when many curves make the figure crowded."
        )
        self.legend_position_combo.currentTextChanged.connect(self.on_controls_changed)
        legend_row.addWidget(self.legend_position_combo)
        legend_row.addSpacing(12)
        legend_row.addWidget(QLabel("Number size:"))
        self.tick_size_combo = QComboBox()
        self.tick_size_combo.addItems(TICK_LABEL_SIZE_OPTIONS)
        self.tick_size_combo.setToolTip(
            "Font size of the line-profile axis numbers. 'Default' keeps the normal size."
        )
        self.tick_size_combo.currentTextChanged.connect(self.on_controls_changed)
        legend_row.addWidget(self.tick_size_combo)
        legend_row.addSpacing(12)
        legend_row.addWidget(QLabel("Text size:"))
        self.text_size_combo = QComboBox()
        self.text_size_combo.addItems(TICK_LABEL_SIZE_OPTIONS)
        self.text_size_combo.setToolTip(
            "Font size of the line-profile text labels (axis labels, title, legend, and map-panel labels). 'Default' keeps the normal size."
        )
        self.text_size_combo.currentTextChanged.connect(self.on_controls_changed)
        legend_row.addWidget(self.text_size_combo)
        legend_row.addStretch()
        style_layout.addLayout(legend_row)

        style_layout.addStretch()
        self.tabs.addTab(style_tab, "Style")

        layout.addWidget(self.tabs)

        self.status_label = QLabel(
            "Choose a background image, click two points or type coordinates, and adjust the plot settings."
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)

    def export_profile_csv(self):
        """Save the current sampled line data."""
        if self._last_profile_data is None:
            return
        snapshot = copy.deepcopy(self._last_profile_data)
        run_quick_export(
            self,
            "line_profile",
            "csv",
            lambda path: self.wizard().engine.save_line_profile_csv(snapshot, path),
        )

    def export_profile_image(self):
        """Save the profile chart as an image."""
        if self._last_profile_data is None:
            return
        snapshot = copy.deepcopy(self._last_profile_data)
        run_quick_export(
            self,
            "line_profile",
            "png",
            lambda path: self.wizard().engine.save_line_profile_figure(
                snapshot, path, dpi=self.state.figure_dpi
            ),
        )

    def export_line_coordinates(self):
        """Write the current endpoints to a file."""
        if self._last_profile_data is None:
            return
        snapshot = copy.deepcopy(self._last_profile_data)

        def write(path):
            with open(path, "w", newline="", encoding="utf-8-sig") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "background",
                        "start_x_pixels",
                        "start_y_pixels",
                        "end_x_pixels",
                        "end_y_pixels",
                        "pixel_size_um",
                    ]
                )
                writer.writerow(
                    [
                        area_csv_cell(snapshot["base_output_name"]),
                        snapshot["start_x"],
                        snapshot["start_y"],
                        snapshot["end_x"],
                        snapshot["end_y"],
                        snapshot["pixel_size_um_per_pixel"],
                    ]
                )

        run_quick_export(self, "line_coordinates", "csv", write)

    def export_profile_map(self):
        """Save the map showing the selected line."""
        if self._last_profile_data is None:
            return
        data = copy.deepcopy(self._last_profile_data)
        name = data["base_output_name"]
        array = self.output_arrays_cache[name]
        settings = self.get_display_settings_for_base(name)
        masks = self.wizard().engine.build_grayscale_mask_layers(
            self.raw_arrays_cache, output_name=name
        )
        coords = (data["start_x"], data["start_y"], data["end_x"], data["end_y"])

        def write(path):
            fig, ax = plt.subplots(figsize=(7, 5.5))
            try:
                self.wizard().engine.plot_output_map_axis(
                    ax,
                    array,
                    name,
                    settings,
                    mask_layers=masks,
                    line_coords=coords,
                    pixel_size_um=data["pixel_size_um_per_pixel"],
                    show_line_length_label=True,
                )
                fig.tight_layout()
                fig.savefig(path, bbox_inches="tight", dpi=self.state.figure_dpi)
            finally:
                plt.close(fig)

        run_quick_export(self, name + "_line", "png", write)

    def make_help_button(self, title: str, text: str) -> QPushButton:
        """Create a help button for the line controls."""
        button = QPushButton("Read instructions")
        button.setFixedWidth(130)
        button.setToolTip(title)
        button.clicked.connect(
            lambda _checked=False, t=title, m=text: show_help(self, t, "## This page\n" + m)
        )
        return button

    @property
    def state(self) -> AppState:
        """Return the shared project settings."""
        return self.wizard().state

    def initializePage(self):
        """Load arrays and restore the line controls."""
        self.state.prune_line_profile_settings_to_current_outputs()
        self.populate_controls()

        try:
            self.load_data_cache()
            self.status_label.setText(
                "Choose a background image, click two points on the map or type coordinates, and adjust the plot settings."
            )
        except Exception as e:
            self.raw_arrays_cache = {}
            self.output_arrays_cache = {}
            QMessageBox.warning(
                self,
                "Could not prepare line-profile preview",
                f"The app could not prepare the line-profile preview.\n\n{str(e)}",
            )
            self.status_label.setText(
                "Line-profile preview is unavailable. Please go back and check earlier settings."
            )

        self.update_enabled_state()
        self.redraw_all()

    def get_base_output_names(self) -> List[str]:
        """List the outputs available as line backgrounds."""
        names = []
        for name in self.state.get_ordered_names():
            if name not in names:
                names.append(name)
        for name in self.state.get_output_names():
            if name not in names:
                names.append(name)
        return names

    def populate_controls(self):
        """Fill the line controls and curve table from the project."""
        self._updating_controls = True
        output_names = self.state.get_output_names()
        base_output_names = self.get_base_output_names()
        lp = self.state.line_profile_settings

        if lp.base_output_name not in base_output_names:
            lp.base_output_name = base_output_names[0] if base_output_names else ""
            lp.start_x = None
            lp.start_y = None
            lp.end_x = None
            lp.end_y = None

        if not lp.selected_output_names:
            lp.selected_output_names = list(output_names)

        lp.enabled = True
        self.enable_combo.setCurrentText("Yes")

        self.base_output_combo.clear()
        self.base_output_combo.addItems(base_output_names)
        if lp.base_output_name:
            self.base_output_combo.setCurrentText(lp.base_output_name)

        self.normalize_combo.setCurrentText(
            lp.normalize_mode if lp.normalize_mode else "Raw values"
        )
        self.image_title_edit.setText(lp.image_title or "")
        self.image_x_label_edit.setText(lp.image_x_label or "")
        self.image_y_label_edit.setText(lp.image_y_label or "")
        self.title_edit.setText(lp.title or "")
        if lp.x_label_is_custom:
            self.x_label_edit.setText(lp.x_label)
        else:
            self.x_label_edit.setText(self.compute_default_distance_label())
        self.y_label_edit.setText(lp.y_label or "Value")
        self.y_min_edit.setText(lp.y_min or "")
        self.y_max_edit.setText(lp.y_max or "")
        self.right_y_min_edit.setText(lp.right_y_min or "")
        self.right_y_max_edit.setText(lp.right_y_max or "")
        self.legend_position_combo.setCurrentText(
            normalize_line_profile_legend_position(lp.legend_position)
        )
        current_tick_size = (
            lp.tick_label_size if lp.tick_label_size in TICK_LABEL_SIZE_OPTIONS else "Default"
        )
        self.tick_size_combo.setCurrentText(current_tick_size)
        current_text_size = (
            lp.text_label_size if lp.text_label_size in TICK_LABEL_SIZE_OPTIONS else "Default"
        )
        self.text_size_combo.setCurrentText(current_text_size)

        self.curve_table.blockSignals(True)
        self.curve_table.setRowCount(0)
        for idx, output_name in enumerate(output_names):
            row = self.curve_table.rowCount()
            self.curve_table.insertRow(row)

            output_item = QTableWidgetItem(output_name)
            output_item.setFlags(output_item.flags() & ~Qt.ItemIsEditable)
            self.curve_table.setItem(row, 0, output_item)

            plot_item = QTableWidgetItem("")
            plot_item.setFlags(plot_item.flags() | Qt.ItemIsUserCheckable)
            plot_item.setCheckState(
                Qt.Checked if output_name in lp.selected_output_names else Qt.Unchecked
            )
            self.curve_table.setItem(row, 1, plot_item)

            curve_settings = lp.curve_settings.get(output_name)
            default_color = DEFAULT_LINE_PROFILE_COLORS[idx % len(DEFAULT_LINE_PROFILE_COLORS)]
            color_item = QTableWidgetItem(
                curve_settings.color if curve_settings and curve_settings.color else default_color
            )
            self.curve_table.setItem(row, 2, color_item)

            width_item = QTableWidgetItem(
                curve_settings.line_width if curve_settings and curve_settings.line_width else "2.0"
            )
            self.curve_table.setItem(row, 3, width_item)
        self.curve_table.blockSignals(False)

        self._updating_controls = False
        self.sync_controls_to_state()
        self.update_coordinate_fields_from_state()

    @staticmethod
    def format_coordinate_value(value: Optional[float]) -> str:
        """Format an endpoint value for its text field."""
        if value is None:
            return ""
        return f"{float(value):.6g}"

    def update_coordinate_fields_from_state(self):
        """Show the stored endpoints in the four coordinate fields."""
        lp = self.state.line_profile_settings
        self._updating_controls = True
        self.start_x_edit.setText(self.format_coordinate_value(lp.start_x))
        self.start_y_edit.setText(self.format_coordinate_value(lp.start_y))
        self.end_x_edit.setText(self.format_coordinate_value(lp.end_x))
        self.end_y_edit.setText(self.format_coordinate_value(lp.end_y))
        self._updating_controls = False

    def parse_optional_coordinate(self, text: str, field_name: str) -> Optional[float]:
        """Parse a coordinate or leave an empty field unset."""
        value_text = text.strip()
        if value_text == "":
            return None
        return parse_float_user_text(value_text, field_name)

    def on_coordinate_text_changed(self, *_args):
        """Apply valid coordinate edits and flag unreadable input."""
        if self._updating_controls:
            return
        if self.enable_combo.currentText() != "Yes":
            return

        try:
            sx = self.parse_optional_coordinate(self.start_x_edit.text(), "Start x")
            sy = self.parse_optional_coordinate(self.start_y_edit.text(), "Start y")
            ex = self.parse_optional_coordinate(self.end_x_edit.text(), "End x")
            ey = self.parse_optional_coordinate(self.end_y_edit.text(), "End y")
        except ValueError:
            self.status_label.setText(
                "Coordinate boxes contain an invalid number. Use values like 10, 10.5, or 10,5."
            )
            return

        lp = self.state.line_profile_settings
        if sx is not None and sy is not None:
            lp.start_x, lp.start_y = self.clamp_point_to_base_array(sx, sy)
        else:
            lp.start_x = None
            lp.start_y = None
            lp.end_x = None
            lp.end_y = None
            self.preview_point = None
            self.redraw_all()
            return

        if ex is not None and ey is not None:
            lp.end_x, lp.end_y = self.clamp_point_to_base_array(ex, ey)
            self.preview_point = None
            self.status_label.setText(
                f"Line selected: start=({lp.start_x:.1f}, {lp.start_y:.1f}), "
                f"end=({lp.end_x:.1f}, {lp.end_y:.1f})."
            )
        else:
            lp.end_x = None
            lp.end_y = None
            self.preview_point = None
            self.status_label.setText(
                "Start point entered. Enter an end point or click the map to finish the line."
            )

        self.redraw_all()

    def load_data_cache(self):
        """Load the arrays used to draw and sample the line."""
        self.raw_arrays_cache = self.wizard().engine.load_raw_arrays()
        working_arrays = self.wizard().engine.apply_processing_rules(self.raw_arrays_cache)
        self.output_arrays_cache = {
            name: np.array(arr, copy=True) for name, arr in working_arrays.items()
        }
        self.output_arrays_cache.update(
            self.wizard().engine.build_output_arrays(
                self.raw_arrays_cache,
                working_arrays,
            )
        )

    def get_curve_table_settings(self) -> Tuple[List[str], Dict[str, LineProfileCurveSettings]]:
        """Read the selected curves and their line styles."""
        selected = []
        curve_settings: Dict[str, LineProfileCurveSettings] = {}

        for row in range(self.curve_table.rowCount()):
            output_item = self.curve_table.item(row, 0)
            plot_item = self.curve_table.item(row, 1)
            color_item = self.curve_table.item(row, 2)
            width_item = self.curve_table.item(row, 3)

            if output_item is None:
                continue

            output_name = output_item.text().strip()
            enabled = plot_item is not None and plot_item.checkState() == Qt.Checked
            if enabled:
                selected.append(output_name)

            curve_settings[output_name] = LineProfileCurveSettings(
                enabled=enabled,
                color=color_item.text().strip() if color_item else "",
                line_width=width_item.text().strip() if width_item else "2.0",
            )

        return selected, curve_settings

    def sync_controls_to_state(self):
        """Save the profile controls to the shared settings."""
        if self._updating_controls:
            return

        lp = self.state.line_profile_settings
        lp.enabled = self.enable_combo.currentText() == "Yes"
        lp.base_output_name = self.base_output_combo.currentText().strip()
        lp.normalize_mode = self.normalize_combo.currentText().strip() or "Raw values"
        lp.image_title = self.image_title_edit.text().strip()
        lp.image_x_label = self.image_x_label_edit.text().strip()
        lp.image_y_label = self.image_y_label_edit.text().strip()
        lp.title = self.title_edit.text().strip()
        if lp.x_label_is_custom:
            # Stored exactly as typed; an empty value means no x-axis label.
            lp.x_label = self.x_label_edit.text().strip()
        # When not custom, lp.x_label stays empty and the automatic distance label is used.
        lp.y_label = self.y_label_edit.text().strip() or "Value"
        lp.y_min = self.y_min_edit.text().strip()
        lp.y_max = self.y_max_edit.text().strip()
        lp.right_y_min = self.right_y_min_edit.text().strip()
        lp.right_y_max = self.right_y_max_edit.text().strip()
        lp.legend_position = normalize_line_profile_legend_position(
            self.legend_position_combo.currentText()
        )
        lp.tick_label_size = self.tick_size_combo.currentText().strip() or "Default"
        lp.text_label_size = self.text_size_combo.currentText().strip() or "Default"

        selected, curve_settings = self.get_curve_table_settings()
        lp.selected_output_names = selected
        lp.curve_settings = curve_settings

    def update_enabled_state(self):
        """Enable controls that apply to the current line."""
        enabled = self.enable_combo.currentText() == "Yes"
        widgets = [
            self.base_output_combo,
            self.normalize_combo,
            self.image_title_edit,
            self.image_x_label_edit,
            self.image_y_label_edit,
            self.title_edit,
            self.x_label_edit,
            self.y_label_edit,
            self.y_min_edit,
            self.y_max_edit,
            self.right_y_min_edit,
            self.right_y_max_edit,
            self.legend_position_combo,
            self.tick_size_combo,
            self.text_size_combo,
            self.combined_canvas,
            self.clear_line_button,
            self.curve_table,
            self.start_x_edit,
            self.start_y_edit,
            self.end_x_edit,
            self.end_y_edit,
        ]
        for widget in widgets:
            widget.setEnabled(enabled)

    def on_controls_changed(self, *_args):
        """Refresh line settings and the preview after an edit."""
        if self._updating_controls:
            return
        self.sync_controls_to_state()
        self.update_enabled_state()
        self.redraw_all()

    def compute_default_distance_label(self) -> str:
        """Best-effort automatic x-axis label for the line profile.

        This mirrors the label the engine assigns for the current base output
        and drawn line, so the editable field can be pre-filled with the real
        default as normal (black) text instead of a grey placeholder. It relies
        only on the saved processing settings and the stored line coordinates,
        so it is safe to call before the output arrays cache has been loaded.
        """
        lp = self.state.line_profile_settings
        base_name = lp.base_output_name
        pixel_size_um = None
        if base_name:
            try:
                pixel_size_um = self.wizard().engine.get_pixel_size_um_for_output(base_name)
            except Exception:
                pixel_size_um = None

        if pixel_size_um is None or pixel_size_um <= 0:
            return "Distance along line (pixels)"

        if (
            lp.start_x is not None
            and lp.start_y is not None
            and lp.end_x is not None
            and lp.end_y is not None
        ):
            length_px = float(
                np.hypot(float(lp.end_x) - float(lp.start_x), float(lp.end_y) - float(lp.start_y))
            )
            try:
                _, _, label, _ = self.wizard().engine.choose_line_profile_distance_axis(
                    np.array([0.0, length_px]), pixel_size_um
                )
                return label
            except Exception:
                return "Distance along line (µm)"

        return "Distance along line (µm)"

    def on_x_label_edited(self, _text):
        """Mark the x-axis label as user-controlled once the field is edited.

        textEdited (not textChanged) fires only on genuine typing or clearing by
        the user, so programmatic updates to the field never flip this flag. Once
        custom, the typed text is used exactly, and an empty field means no
        x-axis label is drawn at all.
        """
        if self._updating_controls:
            return
        lp = self.state.line_profile_settings
        lp.x_label_is_custom = True
        lp.x_label = self.x_label_edit.text().strip()
        self.redraw_all()

    def _refresh_default_x_label_display(self):
        """Update the automatic distance label without marking it as a user edit."""
        lp = self.state.line_profile_settings
        if lp.x_label_is_custom:
            return
        self._updating_controls = True
        self.x_label_edit.setText(self.compute_default_distance_label())
        self._updating_controls = False

    def on_base_output_changed(self, *_args):
        """Update the preview for a different background."""
        if self._updating_controls:
            return
        lp = self.state.line_profile_settings
        old_base = lp.base_output_name
        self.sync_controls_to_state()
        if old_base != lp.base_output_name:
            lp.start_x = None
            lp.start_y = None
            lp.end_x = None
            lp.end_y = None
            self.preview_point = None
            self.update_coordinate_fields_from_state()
        self.redraw_all()

    def on_curve_table_changed(self, _item):
        """Reflect curve edits in the chart."""
        if self._updating_controls:
            return
        self.sync_controls_to_state()
        self.redraw_all()

    def clear_line(self):
        """Clear the line endpoints."""
        lp = self.state.line_profile_settings
        lp.start_x = None
        lp.start_y = None
        lp.end_x = None
        lp.end_y = None
        self.preview_point = None
        self.update_coordinate_fields_from_state()
        self.status_label.setText(
            "Line cleared. Click the start point, then the end point, or type coordinates manually."
        )
        self.redraw_all()

    def clamp_point_to_base_array(self, x: float, y: float) -> Tuple[float, float]:
        """Keep an endpoint within the current map."""
        base_name = self.base_output_combo.currentText().strip()
        if base_name not in self.output_arrays_cache:
            return x, y
        rows, cols = self.output_arrays_cache[base_name].shape
        return (
            float(np.clip(x, 0, cols - 1)),
            float(np.clip(y, 0, rows - 1)),
        )

    def on_map_click(self, event):
        """Choose a line endpoint from a map click."""
        if self.enable_combo.currentText() != "Yes":
            return
        if event.inaxes != self.map_ax or event.xdata is None or event.ydata is None:
            return

        x, y = self.clamp_point_to_base_array(event.xdata, event.ydata)
        lp = self.state.line_profile_settings

        if (
            lp.start_x is None
            or lp.start_y is None
            or (lp.end_x is not None and lp.end_y is not None)
        ):
            lp.start_x = x
            lp.start_y = y
            lp.end_x = None
            lp.end_y = None
            self.preview_point = None
            self.status_label.setText(
                "Start point selected. Move the mouse if you want a preview, then click the end point."
            )
        else:
            lp.end_x = x
            lp.end_y = y
            self.preview_point = None
            self.status_label.setText(
                f"Line selected: start=({lp.start_x:.1f}, {lp.start_y:.1f}), "
                f"end=({lp.end_x:.1f}, {lp.end_y:.1f})."
            )

        self.update_coordinate_fields_from_state()
        self.redraw_all()

    def on_map_motion(self, event):
        """Preview the other endpoint as the pointer moves."""
        lp = self.state.line_profile_settings
        if self.enable_combo.currentText() != "Yes":
            return
        if lp.start_x is None or lp.start_y is None or lp.end_x is not None or lp.end_y is not None:
            return
        if event.inaxes != self.map_ax or event.xdata is None or event.ydata is None:
            return

        self.preview_point = self.clamp_point_to_base_array(event.xdata, event.ydata)
        self.redraw_all()

    def get_display_settings_for_base(self, base_name: str) -> OutputDisplaySettings:
        """Find display settings for the background map."""
        return self.state.display_settings.get(
            base_name,
            OutputDisplaySettings(
                mode="Continuous",
                colormap="gray" if is_grayscale_name(base_name) else "viridis",
                colorbar_label=default_colorbar_label(base_name),
            ),
        )

    def current_line_coords(self) -> Optional[Tuple[float, float, float, float]]:
        """Collect the current endpoint coordinates."""
        lp = self.state.line_profile_settings
        if lp.start_x is None or lp.start_y is None:
            return None
        if lp.end_x is not None and lp.end_y is not None:
            return (lp.start_x, lp.start_y, lp.end_x, lp.end_y)
        if self.preview_point is not None:
            return (lp.start_x, lp.start_y, self.preview_point[0], self.preview_point[1])
        return None

    def draw_combined_preview(self):
        """Draw the background, marked line and sampled curves."""
        self._last_profile_data = None
        for button in (
            self.profile_map_button,
            self.line_csv_button,
            self.profile_image_button,
            self.profile_csv_button,
        ):
            button.setEnabled(False)
        self.combined_figure.clear()

        if self.enable_combo.currentText() != "Yes":
            self.map_ax = None
            self.profile_ax = None
            self.combined_canvas.draw_idle()
            return

        self.sync_controls_to_state()
        self._refresh_default_x_label_display()
        lp = self.state.line_profile_settings
        legend_outside = (
            normalize_line_profile_legend_position(lp.legend_position) == "Outside right"
        )

        # Keep the live preview close to the exported two-panel layout. The main
        # map and profile axes use the same requested panel size; colorbar and
        # labels live outside the main image panel. If the legend is outside,
        # leave a little more room on the right side of the live canvas.
        panel_y = 0.18
        panel_h = 0.66
        panel_w = 0.29 if legend_outside else 0.32
        map_x = 0.15
        profile_x = 0.52 if legend_outside else 0.55
        self.map_ax = self.combined_figure.add_axes([map_x, panel_y, panel_w, panel_h])
        self.profile_ax = self.combined_figure.add_axes([profile_x, panel_y, panel_w, panel_h])
        cax = self.combined_figure.add_axes([map_x - 0.022, panel_y, 0.012, panel_h])

        base_name = self.base_output_combo.currentText().strip()

        if base_name == "" or base_name not in self.output_arrays_cache:
            self.map_ax.text(0.5, 0.5, "No output available", ha="center", va="center")
            self.map_ax.set_axis_off()
            self.profile_ax.set_axis_off()
            self.combined_canvas.draw_idle()
            return

        arr = self.output_arrays_cache[base_name]
        display_settings = self.get_display_settings_for_base(base_name)
        mask_layers = self.wizard().engine.build_grayscale_mask_layers(
            self.raw_arrays_cache, output_name=base_name
        )
        pixel_size_um = None
        try:
            pixel_size_um = self.wizard().engine.get_pixel_size_um_for_output(base_name)
        except Exception:
            pixel_size_um = None

        line_coords = self.current_line_coords()
        try:
            self.wizard().engine.plot_output_map_axis(
                self.map_ax,
                arr,
                base_name,
                display_settings,
                mask_layers=mask_layers,
                line_coords=line_coords,
                show_colorbar=True,
                add_scale_bar=False,
                pixel_size_um=pixel_size_um,
                colorbar_axis=cax,
                colorbar_side_override="left",
                colorbar_label_override=lp.image_y_label.strip() or None,
                show_line_length_label=True,
            )
        except Exception as e:
            self.map_ax.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
            self.map_ax.set_axis_off()

        if self.map_ax is not None and self.map_ax.has_data():
            if lp.image_title.strip():
                self.map_ax.set_title(lp.image_title.strip(), fontname=DEFAULT_FONT_NAME)
            if lp.image_x_label.strip():
                self.map_ax.set_xlabel(lp.image_x_label.strip(), fontname=DEFAULT_FONT_NAME)
            lp_text_size = parse_tick_label_size(lp.text_label_size)
            if lp_text_size is not None:
                self.map_ax.title.set_fontsize(lp_text_size)
                self.map_ax.xaxis.label.set_fontsize(lp_text_size)
                cax.yaxis.label.set_fontsize(lp_text_size)

        # If only the start point is known, show it even though there is no full line yet.
        if lp.start_x is not None and lp.start_y is not None and line_coords is None:
            self.map_ax.plot(
                lp.start_x, lp.start_y, marker="o", color="white", markeredgecolor="black"
            )

        if not lp.selected_output_names:
            self.profile_ax.text(
                0.5, 0.5, "Select at least one output to plot", ha="center", va="center"
            )
            self.profile_ax.set_axis_off()
        elif lp.start_x is None or lp.start_y is None or lp.end_x is None or lp.end_y is None:
            self.profile_ax.text(0.5, 0.5, "Click two points on the map", ha="center", va="center")
            self.profile_ax.set_axis_off()
        else:
            try:
                profile_data = self.wizard().engine.extract_line_profile_data(
                    self.output_arrays_cache,
                    lp.base_output_name,
                    lp.selected_output_names,
                    lp.start_x,
                    lp.start_y,
                    lp.end_x,
                    lp.end_y,
                    lp.normalize_mode,
                )
                self._last_profile_data = profile_data
                for button in (
                    self.profile_map_button,
                    self.line_csv_button,
                    self.profile_image_button,
                    self.profile_csv_button,
                ):
                    button.setEnabled(True)
                self.wizard().engine.plot_line_profile_axis(
                    self.profile_ax,
                    profile_data,
                    title_override=lp.title.strip(),
                )
            except Exception as e:
                self.profile_ax.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
                self.profile_ax.set_axis_off()

        try:
            align_map_chart(self.combined_figure, self.map_ax, self.profile_ax, cax)
        except Exception:
            pass

        self.combined_canvas.draw_idle()

    def redraw_all(self):
        """Refresh both panels of the profile preview."""
        self.draw_combined_preview()

    def validate_y_axis_limits(self) -> bool:
        """Check the minimum and maximum on one vertical axis."""
        for axis_label, min_text, max_text in [
            ("Left y-axis", self.y_min_edit.text().strip(), self.y_max_edit.text().strip()),
            (
                "Right y-axis",
                self.right_y_min_edit.text().strip(),
                self.right_y_max_edit.text().strip(),
            ),
        ]:
            min_value = None
            max_value = None
            if min_text:
                try:
                    min_value = parse_float_user_text(min_text, f"{axis_label} minimum")
                except ValueError as exc:
                    QMessageBox.warning(self, "Invalid y-axis limit", str(exc))
                    return False
            if max_text:
                try:
                    max_value = parse_float_user_text(max_text, f"{axis_label} maximum")
                except ValueError as exc:
                    QMessageBox.warning(self, "Invalid y-axis limit", str(exc))
                    return False
            if min_value is not None and max_value is not None and min_value >= max_value:
                QMessageBox.warning(
                    self,
                    "Invalid y-axis limit",
                    f"{axis_label} minimum must be smaller than {axis_label} maximum.",
                )
                return False
        return True

    def validate_curve_settings(self) -> bool:
        """Check the selected curve settings before sampling."""
        for row in range(self.curve_table.rowCount()):
            output_item = self.curve_table.item(row, 0)
            color_item = self.curve_table.item(row, 2)
            width_item = self.curve_table.item(row, 3)
            output_name = output_item.text() if output_item else f"row {row + 1}"

            color = color_item.text().strip() if color_item else ""
            if color and not is_color_like(color):
                QMessageBox.warning(
                    self,
                    "Invalid line color",
                    f"'{color}' is not a valid line color for '{output_name}'.\n\n"
                    "Use names like red, blue, orange, green, black, or hex codes like #FF0000.",
                )
                return False

            width_text = width_item.text().strip() if width_item else ""
            if width_text:
                try:
                    width = parse_float_user_text(width_text, "Line width")
                    if width <= 0:
                        raise ValueError
                except ValueError:
                    QMessageBox.warning(
                        self,
                        "Invalid line width",
                        f"Line width for '{output_name}' must be a number greater than 0.",
                    )
                    return False
        return True

    def validatePage(self):
        """Check the current map and profile before continuing."""
        self.sync_controls_to_state()
        lp = self.state.line_profile_settings

        if not lp.enabled:
            return True

        if not self.output_arrays_cache:
            try:
                self.load_data_cache()
            except Exception as e:
                QMessageBox.warning(
                    self,
                    "Line-profile data unavailable",
                    f"The app could not prepare the line-profile data.\n\n{str(e)}",
                )
                return False

        if not lp.base_output_name:
            QMessageBox.warning(
                self,
                "Missing background output",
                "Please choose a background output for the line profile.",
            )
            return False

        if not lp.selected_output_names:
            QMessageBox.warning(
                self,
                "No profile curves",
                "Please select at least one output to plot in the line profile.",
            )
            return False

        if lp.start_x is None or lp.start_y is None or lp.end_x is None or lp.end_y is None:
            QMessageBox.warning(
                self,
                "No complete line",
                "Please click two points on the map, or choose 'No' for line profile.",
            )
            return False

        if not self.validate_curve_settings():
            return False

        if not self.validate_y_axis_limits():
            return False

        try:
            self.wizard().engine.extract_line_profile_data(
                self.output_arrays_cache,
                lp.base_output_name,
                lp.selected_output_names,
                lp.start_x,
                lp.start_y,
                lp.end_x,
                lp.end_y,
                lp.normalize_mode,
            )
        except Exception as e:
            QMessageBox.warning(self, "Invalid line profile", str(e))
            return False

        return True
