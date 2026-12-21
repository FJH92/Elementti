"""Set up the region editor and connect its controls to the analysis settings."""

from typing import List, Optional, Tuple

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
    QWizardPage,
)

from elementti.geometry import ensure_unique_region_colors
from elementti.gui.area_exports import AreaExports
from elementti.gui.detail import DetailView
from elementti.gui.drawing import RegionDrawing
from elementti.gui.help import how_button, show_help
from elementti.gui.navigation import MapNavigation
from elementti.gui.results import AreaResults
from elementti.gui.steps import PageIds, step_title
from elementti.gui.widgets import InteractionToolbar, set_page_layout
from elementti.numbers import TICK_LABEL_SIZE_OPTIONS
from elementti.settings import (
    AREA_ERROR_BAR_OPTIONS,
    AREA_SHAPES,
    AppState,
    is_grayscale_name,
    normalize_line_profile_legend_position,
)
from elementti.sources import source_type_for_display


class AreaAnalysisIntroPage(QWizardPage):
    """Ask whether to include a regional comparison."""

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(8, "Area analysis"))
        self.setSubTitle("Choose whether to compare the composition of regions drawn on a map.")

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

        title_label = QLabel("Optional area analysis / region composition")
        title_label.setStyleSheet("font-weight: 700; font-size: 15px;")
        card_layout.addWidget(title_label)

        summary_label = QLabel(
            "Choose Yes if you want to draw one or more regions on a map or reference image (rectangle, square, ellipse, "
            "polygon or freehand) and get the mean value of the selected maps, ratios and formulas inside each region, "
            "for example the steel, the corrosion product layer and the deposit. Elementti saves a table of the region "
            "values and a two-panel figure: the map with the regions on the left, and a chart comparing the regions on the right. "
            "Choose No if you do not need region values."
        )
        summary_label.setWordWrap(True)
        summary_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        card_layout.addWidget(summary_label)

        choice_row = QHBoxLayout()
        choice_row.setSpacing(10)
        choice_row.addWidget(QLabel("Create area analysis:"))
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
        """Return the shared settings for this wizard."""
        return self.wizard().state

    def initializePage(self):
        """Restore the area analysis choice on entry."""
        self.enable_combo.setCurrentText(
            "Yes" if self.state.area_analysis_settings.enabled else "No"
        )

    def validatePage(self):
        """Record whether area analysis is enabled."""
        self.state.area_analysis_settings.enabled = self.enable_combo.currentText() == "Yes"
        return True

    def nextId(self):
        """Choose the analysis page or continue to generation."""
        if self.enable_combo.currentText() == "Yes":
            return PageIds.PAGE_AREA_ANALYSIS
        return PageIds.PAGE_GENERATE


class AreaAnalysisPage(
    QWizardPage,
    MapNavigation,
    AreaExports,
    DetailView,
    RegionDrawing,
    AreaResults,
):
    """Manage the background, outlines and settings used to compare regions."""

    COL_NAME, COL_SHAPE, COL_COLOR, COL_PIXELS, COL_AREA, COL_POINTS = range(6)

    CLOSE_DISTANCE_PX = 9.0  # a click this near the first corner closes a polygon (screen pixels)

    CLICK_DISTANCE_PX = 4.0  # a press and release this near each other is a click, not a drag

    def __init__(self):
        super().__init__()
        self.setTitle(step_title(8, "Area-analysis settings"))
        self.setSubTitle("Draw regions on the map and compare their mean values.")

        self.raw_arrays_cache: dict[str, np.ndarray] = {}
        self.output_arrays_cache: dict[str, np.ndarray] = {}
        self._updating_controls = False
        self._drawing: Optional[dict] = None
        self._preview_artists: List[object] = []
        self._last_result: Optional[dict] = None
        self._result_message = ""
        self._undo_history = []
        self._edit_drag = None
        self._map_view = None
        self._has_area_view = False
        self._view_key = None
        self._grid_message = ""
        self._common_preference = True
        self._interaction_ax = None
        self._detail_drag = None
        self._detail_result = None
        self._detail_window_artists = []
        self._detail_limits_guard = False
        self._mode_switching = False
        self._hover_region_id = None
        self._hover_artists = []
        self.detail_map_ax = None
        self.detail_chart_ax = None

        layout = QVBoxLayout()
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        top_row.addWidget(QLabel("Background:"))
        self.base_output_combo = QComboBox()
        self.base_output_combo.currentTextChanged.connect(self.on_base_output_changed)
        top_row.addWidget(self.base_output_combo, stretch=1)

        self.draw_button = QPushButton("Draw")
        self.draw_button.setCheckable(True)
        self.draw_button.setChecked(True)
        self.draw_button.setToolTip(
            "Return to drawing the selected shape. Turns off Zoom, Pan, Edit regions and detail-box placement."
        )
        self.draw_button.clicked.connect(self.activate_drawing)
        top_row.addWidget(self.draw_button)
        self.shape_combo = QComboBox()
        self.shape_combo.addItems(AREA_SHAPES)
        self.shape_combo.setCurrentText("Freehand")
        self.shape_combo.setToolTip(
            "Rectangle, Square, Ellipse, Circle: drag on the map, or click two opposite corners.\n"
            "Polygon: click every corner; double-click, right-click or click the first corner to close it.\n"
            "Freehand: hold the mouse button and draw around the region."
        )
        self.shape_combo.currentTextChanged.connect(self.on_shape_changed)
        top_row.addWidget(self.shape_combo)

        self.finish_button = QPushButton("Close polygon")
        self.finish_button.setToolTip(
            "Close the polygon that is being drawn (it needs at least three corners)"
        )
        self.finish_button.clicked.connect(self.finish_polygon)
        top_row.addWidget(self.finish_button)

        self.cancel_button = QPushButton("Cancel shape")
        self.cancel_button.setToolTip("Throw away the shape that is being drawn")
        self.cancel_button.clicked.connect(self.cancel_drawing)
        top_row.addWidget(self.cancel_button)

        top_row.addWidget(how_button(self, "area_analysis"))
        top_row.addWidget(
            self.make_help_button(
                "Area analysis help",
                "Use this optional page to get the mean value of one or more maps, ratio maps or formula maps inside regions that you draw, "
                "and to compare the regions with each other, for example the steel, the corrosion product layer and the deposit.\n\n"
                "Choose the background shown on the left. It only helps you to place the regions; the outputs that are analysed are chosen in the Outputs tab. "
                "A greyscale image is often the easiest background for finding the layers.\n\n"
                "Click Draw to activate drawing, then choose a shape and draw it on the map. The blue mode label shows whether dragging draws, edits, pans or zooms.  Rectangle, Square, Ellipse and Circle: press the mouse button on one corner, drag to the opposite corner and release; "
                "or click one corner, move the mouse and click the opposite corner. Polygon: click every corner in turn; double-click, right-click, click the first corner again, "
                "or use 'Close polygon' to finish. Freehand: hold the mouse button and draw around the region; the outline is closed when you release the button. "
                "'Cancel shape' throws away a shape that is not finished. You can draw as many regions as you need, and mix the shapes.\n\n"
                "Every finished region appears in the Regions tab. Click a row to highlight the region on the map. Double-click the name to give it a meaningful name such as Steel or Deposit; "
                "the color and the outline points can be edited in the same way. Outline points are in pixels, written as 'x y; x y': two opposite corners for a rectangle, square or ellipse, "
                "and every corner for a polygon. Enable Edit regions to move an outline or drag its white handles. Undo restores the last region change. The mouse wheel zooms; the toolbar pans and zooms.\n\n"
                "In the Outputs tab, choose which outputs are analysed. 'Leave out masked pixels' leaves out the pixels hidden by greyscale masking in step 5 (pores, resin, background), "
                "so they do not pull the mean. 'Normalise the means of the element maps to 100' rescales the means of the selected element maps so that they add up to 100, "
                "which reports relative proportions of the selected quantified elements. It does not recover missing elements or their original atomic/weight percentages.\n\n"
                "The Results tab shows the mean ± standard deviation of every output in every region, and 'Copy results' copies the table so that it can be pasted into a spreadsheet. "
                "Hold the mouse over a cell to see the number of pixels, the median, the minimum and the maximum.\n\n"
                "In the Style tab, edit titles, axis labels, error bars, the legend and region labels. Units are shown once on each axis when they are shared.\n\n"
                "Enable Detail view to keep the overview above an enlarged map and its own chart. Set / move detail box lets you draw, move or resize the dashed overview box. "
                "The wheel on either map adjusts the detail while it is open. Reset detail restores the full field; Close detail hides the lower view. "
                "Draw or edit regions in either map; all coordinates refer to the original image. Visible regions includes intersecting regions with their complete statistics. "
                "Use the Detail checkboxes in Regions for an explicit selection. Analyse this zoom area creates a new named region. Zooming alone never changes region compositions. "
                "The lower map and chart have their own image and CSV exports. Save Excel report, below each comparison chart, "
                "creates a workbook with Region comparison, Detailed statistics and Analysis settings. The Figures sheet embeds the corresponding annotated map and comparison chart. The detail workbook contains "
                "only the regions in the detail chart, with complete-region statistics. Excel reports are snapshots of the selected analysis.",
            )
        )
        layout.addLayout(top_row)

        # The live view shows what the exported two-panel figure holds: left = map with the regions,
        # right = chart of the region values. Here the map is the larger panel, to draw on it.
        self.combined_figure = Figure(figsize=(8.4, 3.8), dpi=100)
        self.combined_canvas = FigureCanvas(self.combined_figure)
        self.combined_canvas.setMinimumSize(480, 230)
        self.combined_canvas.setMaximumHeight(330)
        self.combined_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.combined_canvas.setCursor(Qt.CrossCursor)
        self.map_ax = self.combined_figure.add_subplot(121)
        self.chart_ax = self.combined_figure.add_subplot(122)
        self.combined_canvas.mpl_connect("button_press_event", self.on_mouse_press)
        self.combined_canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.combined_canvas.mpl_connect("button_release_event", self.on_mouse_release)
        self.combined_canvas.mpl_connect("scroll_event", self.on_area_scroll)
        self.combined_canvas.mpl_connect("resize_event", self.on_area_resize)
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.timeout.connect(self.resize_area_preview)
        tool_row = QHBoxLayout()
        self.navigation = InteractionToolbar(self.combined_canvas, self)
        self.navigation.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Preferred)
        tool_row.addWidget(self.navigation)
        self.edit_checkbox = QCheckBox("Edit regions")
        self.edit_checkbox.setToolTip(
            "Move or reshape existing regions. Click Draw when you want to add another region."
        )
        self.edit_checkbox.toggled.connect(self.on_edit_toggled)
        tool_row.addWidget(self.edit_checkbox)
        self.undo_button = QPushButton("Undo")
        self.undo_button.setEnabled(False)
        self.undo_button.clicked.connect(self.undo_area_edit)
        tool_row.addWidget(self.undo_button)
        fit_button = QPushButton("Fit map")
        fit_button.clicked.connect(self.fit_area_view)
        tool_row.addWidget(fit_button)
        self.grid_button = QPushButton("Use current grid")
        self.grid_button.setToolTip(
            "Explicitly assign the existing outline coordinates to this grid after reviewing their positions. Undo restores the previous assignment."
        )
        self.grid_button.clicked.connect(self.adopt_area_grid)
        tool_row.addWidget(self.grid_button)
        tool_row.addStretch()
        layout.addLayout(tool_row)
        self.mode_label = QLabel("Mode: Draw Freehand — overview.")
        self.mode_label.setObjectName("interactionMode")
        self.mode_label.setWordWrap(True)
        self.mode_label.setToolTip(
            "Shows what dragging on the map will do. Click Draw to return from Zoom or Pan."
        )
        layout.addWidget(self.mode_label)
        layout.addWidget(self.combined_canvas, stretch=1)
        export_row = QHBoxLayout()
        self.map_image_button = QPushButton("Save map…")
        self.map_image_button.clicked.connect(self.export_area_map_image)
        self.map_csv_button = QPushButton("Regions CSV…")
        self.map_csv_button.clicked.connect(self.export_area_regions_csv)
        export_row.addWidget(self.map_image_button)
        export_row.addWidget(self.map_csv_button)
        export_row.addStretch(3)
        self.chart_image_button = QPushButton("Save chart…")
        self.chart_image_button.clicked.connect(self.export_area_chart_image)
        self.chart_csv_button = QPushButton("Chart CSV…")
        self.chart_csv_button.clicked.connect(self.export_area_chart_csv)
        export_row.addWidget(self.chart_image_button)
        export_row.addWidget(self.chart_csv_button)
        self.chart_excel_button = QPushButton("Save Excel report…")
        self.chart_excel_button.setToolTip(
            "Save the displayed comparison, detailed statistics and analysis settings in one Excel workbook."
        )
        self.chart_excel_button.clicked.connect(self.export_area_chart_excel)
        export_row.addWidget(self.chart_excel_button)
        choose_elements = QPushButton("Elements…")
        choose_elements.clicked.connect(self.choose_chart_elements)
        export_row.addWidget(choose_elements)
        export_row.addStretch(1)
        layout.addLayout(export_row)

        # Linked overview/detail view, with separate data/image export controls.
        detail_controls = QHBoxLayout()
        self.detail_view_checkbox = QCheckBox("Detail view")
        self.detail_view_checkbox.toggled.connect(self.on_detail_toggled)
        detail_controls.addWidget(self.detail_view_checkbox)
        self.detail_box_button = QPushButton("Set / move detail box")
        self.detail_box_button.setCheckable(True)
        self.detail_box_button.setToolTip(
            "Drag on the overview to position the enlarged view. Click Draw to draw regions again."
        )
        self.detail_box_button.toggled.connect(self.on_detail_box_mode)
        detail_controls.addWidget(self.detail_box_button)
        self.detail_reset_button = QPushButton("Reset detail")
        self.detail_reset_button.clicked.connect(self.reset_detail_view)
        detail_controls.addWidget(self.detail_reset_button)
        self.detail_close_button = QPushButton("Close detail")
        self.detail_close_button.clicked.connect(
            lambda: self.detail_view_checkbox.setChecked(False)
        )
        detail_controls.addWidget(self.detail_close_button)
        detail_controls.addStretch()
        layout.addLayout(detail_controls)
        self.detail_panel = QWidget()
        detail_layout = QVBoxLayout(self.detail_panel)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.setSpacing(5)
        detail_options = QHBoxLayout()
        detail_options.addWidget(QLabel("Detail chart:"))
        self.detail_region_combo = QComboBox()
        self.detail_region_combo.addItems(["Visible regions", "Checked regions"])
        self.detail_region_combo.currentTextChanged.connect(self.on_detail_region_mode)
        detail_options.addWidget(self.detail_region_combo)
        self.detail_analyse_button = QPushButton("Analyse this zoom area")
        self.detail_analyse_button.clicked.connect(self.analyse_detail_area)
        detail_options.addWidget(self.detail_analyse_button)
        detail_options.addStretch()
        detail_layout.addLayout(detail_options)
        self.detail_figure = Figure(figsize=(8.4, 3.3), dpi=100)
        self.detail_canvas = FigureCanvas(self.detail_figure)
        self.detail_canvas.setMinimumSize(480, 270)
        self.detail_canvas.setMaximumHeight(360)
        self.detail_canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.detail_navigation = InteractionToolbar(self.detail_canvas, self)
        self.navigation.modeChanged.connect(
            lambda: self.on_area_navigation_changed(self.navigation)
        )
        self.detail_navigation.modeChanged.connect(
            lambda: self.on_area_navigation_changed(self.detail_navigation)
        )
        self.combined_canvas.mpl_connect("figure_leave_event", self.clear_region_hover)
        self.detail_canvas.mpl_connect("figure_leave_event", self.clear_region_hover)
        detail_layout.addWidget(self.detail_navigation)
        detail_layout.addWidget(self.detail_canvas)
        self.detail_canvas.mpl_connect("button_press_event", self.on_mouse_press)
        self.detail_canvas.mpl_connect("motion_notify_event", self.on_mouse_move)
        self.detail_canvas.mpl_connect("button_release_event", self.on_mouse_release)
        self.detail_canvas.mpl_connect("button_release_event", self.on_detail_navigation_release)
        self.detail_canvas.mpl_connect("scroll_event", self.on_area_scroll)
        self._detail_timer = QTimer(self)
        self._detail_timer.setSingleShot(True)
        self._detail_timer.timeout.connect(self.draw_detail_panel)
        self._detail_nav_timer = QTimer(self)
        self._detail_nav_timer.setSingleShot(True)
        self._detail_nav_timer.timeout.connect(self.sync_detail_navigation)
        exports = QHBoxLayout()
        self.detail_map_image_button = QPushButton("Save detail map…")
        self.detail_map_image_button.clicked.connect(self.export_detail_map_image)
        self.detail_regions_csv_button = QPushButton("Detail regions CSV…")
        self.detail_regions_csv_button.clicked.connect(self.export_detail_regions_csv)
        exports.addWidget(self.detail_map_image_button)
        exports.addWidget(self.detail_regions_csv_button)
        exports.addStretch(3)
        self.detail_chart_image_button = QPushButton("Save detail chart…")
        self.detail_chart_image_button.clicked.connect(self.export_detail_chart_image)
        self.detail_csv_button = QPushButton("Detail chart CSV…")
        self.detail_csv_button.clicked.connect(self.export_detail_chart_csv)
        exports.addWidget(self.detail_chart_image_button)
        exports.addWidget(self.detail_csv_button)
        self.detail_excel_button = QPushButton("Save detail Excel report…")
        self.detail_excel_button.setToolTip(
            "Export only the regions and outputs in this detail chart, retaining complete-region statistics."
        )
        self.detail_excel_button.clicked.connect(self.export_detail_chart_excel)
        exports.addWidget(self.detail_excel_button)
        exports.addStretch(1)
        detail_layout.addLayout(exports)
        self.detail_status = QLabel(
            "Whole-region values. Zooming changes the view, not composition."
        )
        self.detail_status.setWordWrap(True)
        detail_layout.addWidget(self.detail_status)
        self.detail_panel.hide()
        layout.addWidget(self.detail_panel)

        self.tabs = QTabWidget()

        # --- Regions tab ---
        regions_tab = QWidget()
        regions_layout = QVBoxLayout(regions_tab)
        regions_layout.setContentsMargins(6, 6, 6, 6)
        regions_layout.setSpacing(5)

        region_buttons_row = QHBoxLayout()
        region_hint = QLabel(
            "Click a row to highlight a region. Double-click a name, color or outline to edit it."
        )
        region_buttons_row.addWidget(region_hint, stretch=1)
        self.delete_region_button = QPushButton("Delete selected region")
        self.delete_region_button.clicked.connect(self.delete_selected_region)
        region_buttons_row.addWidget(self.delete_region_button)
        self.clear_regions_button = QPushButton("Clear all regions")
        self.clear_regions_button.clicked.connect(self.clear_regions)
        region_buttons_row.addWidget(self.clear_regions_button)
        regions_layout.addLayout(region_buttons_row)

        self.region_table = QTableWidget(0, 7)
        self.region_table.setHorizontalHeaderLabels(
            [
                "Name",
                "Shape",
                "Outline color",
                "Pixels",
                "Area",
                "Outline points in pixels (x y; x y; ...)",
                "Detail",
            ]
        )
        header = self.region_table.horizontalHeader()
        header.setSectionResizeMode(self.COL_NAME, QHeaderView.Interactive)
        header.setSectionResizeMode(self.COL_SHAPE, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_COLOR, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_PIXELS, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_AREA, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(self.COL_POINTS, QHeaderView.Stretch)
        header.setSectionResizeMode(6, QHeaderView.ResizeToContents)
        self.region_table.setColumnWidth(self.COL_NAME, 190)
        self.region_table.verticalHeader().setVisible(False)
        self.region_table.setAlternatingRowColors(True)
        self.region_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.region_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.region_table.verticalHeader().setDefaultSectionSize(26)
        self.region_table.setMinimumHeight(130)
        self.region_table.itemChanged.connect(self.on_region_item_changed)
        self.region_table.itemSelectionChanged.connect(self.on_region_selection_changed)
        regions_layout.addWidget(self.region_table)
        self.tabs.addTab(regions_tab, "Regions")

        # --- Outputs tab ---
        outputs_tab = QWidget()
        outputs_layout = QVBoxLayout(outputs_tab)
        outputs_layout.setContentsMargins(6, 6, 6, 6)
        outputs_layout.setSpacing(5)

        options_row = QHBoxLayout()
        self.exclude_masked_checkbox = QCheckBox("Leave out masked pixels")
        self.exclude_masked_checkbox.setToolTip(
            "Pixels hidden by greyscale masking in step 5 (pores, resin, background) are not used for the region values."
        )
        self.exclude_masked_checkbox.stateChanged.connect(self.on_controls_changed)
        options_row.addWidget(self.exclude_masked_checkbox)
        options_row.addSpacing(16)
        self.normalize_checkbox = QCheckBox("Relative composition of selected elements (%)")
        self.normalize_checkbox.setToolTip(
            "The means of the selected element maps are rescaled so that they add up to 100 in every region.\n"
            "Ratios, formulas and greyscale images are not part of the sum."
        )
        self.normalize_checkbox.stateChanged.connect(self.on_controls_changed)
        options_row.addWidget(self.normalize_checkbox)
        options_row.addStretch()
        outputs_layout.addLayout(options_row)
        values_row = QHBoxLayout()
        values_row.addWidget(QLabel("Area values:"))
        self.basis_combo = QComboBox()
        self.basis_combo.addItems(["Scaled input values", "Modified values"])
        self.basis_combo.setToolTip(
            "Scaled input values are before low-value protection and conditional replacements. Ratios and formulas are recalculated using this choice."
        )
        self.basis_combo.currentTextChanged.connect(self.on_controls_changed)
        values_row.addWidget(self.basis_combo)
        self.common_checkbox = QCheckBox("Same valid pixels for all outputs")
        self.common_checkbox.setToolTip(
            "Use the intersection of finite pixels and the union of applicable masks. Always on for relative composition."
        )
        self.common_checkbox.toggled.connect(self.on_controls_changed)
        values_row.addWidget(self.common_checkbox)
        values_row.addStretch()
        outputs_layout.addLayout(values_row)

        choices = QHBoxLayout()
        choices.addWidget(QLabel("Plot elements:"))
        self.only_element_combo = QComboBox()
        self.only_element_combo.currentIndexChanged.connect(self.select_single_chart_element)
        choices.addWidget(self.only_element_combo)
        self.all_elements_button = QPushButton("All elements")
        self.all_elements_button.clicked.connect(
            lambda: self.set_chart_outputs(self.chart_element_names())
        )
        choices.addWidget(self.all_elements_button)
        self.clear_elements_button = QPushButton("Clear selection")
        self.clear_elements_button.clicked.connect(lambda: self.set_chart_outputs([]))
        choices.addWidget(self.clear_elements_button)
        choices.addStretch()
        outputs_layout.addLayout(choices)
        self.output_table = QTableWidget(0, 3)
        self.output_table.setHorizontalHeaderLabels(["Output", "Plot", "Unit"])
        self.output_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.output_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.output_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.output_table.verticalHeader().setVisible(False)
        self.output_table.setAlternatingRowColors(True)
        self.output_table.setMinimumHeight(110)
        self.output_table.itemChanged.connect(self.on_output_table_changed)
        outputs_layout.addWidget(self.output_table)
        self.tabs.addTab(outputs_tab, "Outputs")

        # --- Results tab ---
        results_tab = QWidget()
        results_layout = QVBoxLayout(results_tab)
        results_layout.setContentsMargins(6, 6, 6, 6)
        results_layout.setSpacing(5)

        results_row = QHBoxLayout()
        self.results_hint = QLabel("")
        self.results_hint.setWordWrap(True)
        results_row.addWidget(self.results_hint, stretch=1)
        self.copy_results_button = QPushButton("Copy results")
        self.copy_results_button.setToolTip("Copy the table, to paste it into a spreadsheet")
        self.copy_results_button.clicked.connect(self.copy_results)
        results_row.addWidget(self.copy_results_button)
        results_layout.addLayout(results_row)

        self.results_table = QTableWidget(0, 0)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setAlternatingRowColors(True)
        self.results_table.verticalHeader().setDefaultSectionSize(26)
        self.results_table.setMinimumHeight(130)
        results_layout.addWidget(self.results_table)
        self.tabs.addTab(results_tab, "Results")

        # --- Style tab ---
        style_tab = QWidget()
        style_layout = QVBoxLayout(style_tab)
        style_layout.setContentsMargins(6, 6, 6, 6)
        style_layout.setSpacing(5)

        title_row = QHBoxLayout()
        title_row.addWidget(QLabel("Image title:"))
        self.image_title_edit = QLineEdit()
        self.image_title_edit.setPlaceholderText("Optional title above the map")
        self.image_title_edit.textChanged.connect(self.on_controls_changed)
        title_row.addWidget(self.image_title_edit, stretch=1)
        title_row.addWidget(QLabel("Chart title:"))
        self.title_edit = QLineEdit()
        self.title_edit.setPlaceholderText("Optional title above the chart")
        self.title_edit.textChanged.connect(self.on_controls_changed)
        title_row.addWidget(self.title_edit, stretch=1)
        style_layout.addLayout(title_row)

        axis_row = QHBoxLayout()
        axis_row.addWidget(QLabel("Y label:"))
        self.y_label_edit = QLineEdit()
        self.y_label_edit.setPlaceholderText("Automatic; for example Mean (at%)")
        self.y_label_edit.textChanged.connect(self.on_controls_changed)
        axis_row.addWidget(self.y_label_edit, stretch=1)
        axis_row.addWidget(QLabel("Right Y label (ratios):"))
        self.right_y_label_edit = QLineEdit()
        self.right_y_label_edit.setPlaceholderText("Automatic")
        self.right_y_label_edit.textChanged.connect(self.on_controls_changed)
        axis_row.addWidget(self.right_y_label_edit, stretch=1)
        style_layout.addLayout(axis_row)

        chart_row = QHBoxLayout()
        chart_row.addWidget(QLabel("Error bars:"))
        self.error_bars_combo = QComboBox()
        self.error_bars_combo.addItems(AREA_ERROR_BAR_OPTIONS)
        self.error_bars_combo.setToolTip(
            "Show the standard deviation of the pixel values of each region as error bars."
        )
        self.error_bars_combo.currentTextChanged.connect(self.on_controls_changed)
        chart_row.addWidget(self.error_bars_combo)
        chart_row.addSpacing(12)
        chart_row.addWidget(QLabel("Legend:"))
        self.legend_position_combo = QComboBox()
        self.legend_position_combo.addItems(["Inside plot", "Outside right"])
        self.legend_position_combo.currentTextChanged.connect(self.on_controls_changed)
        chart_row.addWidget(self.legend_position_combo)
        chart_row.addSpacing(12)
        self.region_labels_checkbox = QCheckBox("Region names on the map")
        self.region_labels_checkbox.stateChanged.connect(self.on_controls_changed)
        chart_row.addWidget(self.region_labels_checkbox)
        chart_row.addWidget(QLabel("Fill opacity:"))
        self.fill_opacity = QSpinBox()
        self.fill_opacity.setRange(0, 60)
        self.fill_opacity.setSuffix(" %")
        self.fill_opacity.valueChanged.connect(self.on_controls_changed)
        chart_row.addWidget(self.fill_opacity)
        chart_row.addStretch()
        style_layout.addLayout(chart_row)

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel("Number size:"))
        self.tick_size_combo = QComboBox()
        self.tick_size_combo.addItems(TICK_LABEL_SIZE_OPTIONS)
        self.tick_size_combo.setToolTip(
            "Font size of the chart axis numbers. 'Default' keeps the normal size."
        )
        self.tick_size_combo.currentTextChanged.connect(self.on_controls_changed)
        size_row.addWidget(self.tick_size_combo)
        size_row.addSpacing(12)
        size_row.addWidget(QLabel("Text size:"))
        self.text_size_combo = QComboBox()
        self.text_size_combo.addItems(TICK_LABEL_SIZE_OPTIONS)
        self.text_size_combo.setToolTip(
            "Font size of the text labels (axis labels, titles, legend and region names). 'Default' keeps the normal size."
        )
        self.text_size_combo.currentTextChanged.connect(self.on_controls_changed)
        size_row.addWidget(self.text_size_combo)
        size_row.addStretch()
        style_layout.addLayout(size_row)

        style_layout.addStretch()
        self.tabs.addTab(style_tab, "Style")

        layout.addWidget(self.tabs)

        self.status_label = QLabel("Choose a shape and draw a region on the map.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        set_page_layout(self, layout)
        self.update_drawing_buttons()

    def chart_element_names(self):
        """List the elemental maps available for the chart."""
        named = self.state.get_named_files()
        return [
            n
            for n in self.state.get_ordered_names()
            if not is_grayscale_name(n)
            and source_type_for_display(self.state, named[n]).lower() != "video"
        ]

    def chart_output_names(self):
        """List available chart outputs including derived quantities."""
        return list(dict.fromkeys(self.chart_element_names() + self.state.get_output_names()))

    def set_chart_outputs(self, names):
        """Apply a selection to the area output table."""
        wanted = set(names)
        self.output_table.blockSignals(True)
        for i in range(self.output_table.rowCount()):
            self.output_table.item(i, 1).setCheckState(
                Qt.Checked if self.output_table.item(i, 0).text() in wanted else Qt.Unchecked
            )
        self.output_table.blockSignals(False)
        self.state.area_analysis_settings.plot_selection_initialized = True
        self.on_output_table_changed(None)

    def select_single_chart_element(self, index):
        """Restrict the chart to one element."""
        if self._updating_controls or index <= 0:
            return
        name = self.only_element_combo.itemData(index)
        if name:
            self.set_chart_outputs([name])
        self.only_element_combo.blockSignals(True)
        self.only_element_combo.setCurrentIndex(0)
        self.only_element_combo.blockSignals(False)

    def choose_chart_elements(self):
        """Open the chart selection controls."""
        self.tabs.setCurrentIndex(1)
        self.output_table.setFocus()

    def cancel_area_interaction(self):
        """Stop the active drawing or editing operation."""
        self._drawing = None
        self._edit_drag = None
        self.clear_preview_artists()

    def cleanupPage(self):
        """Release page interactions when navigating back."""
        self._detail_timer.stop()
        self._detail_nav_timer.stop()
        self._resize_timer.stop()
        self._detail_drag = None
        self.cancel_area_interaction()
        self.clear_region_hover()
        self.stop_area_navigation()
        super().cleanupPage()

    def make_help_button(self, title: str, text: str) -> QPushButton:
        """Create a button for guidance on a particular control."""
        button = QPushButton("Read instructions")
        button.setFixedWidth(105)
        button.setToolTip(title)
        button.clicked.connect(
            lambda _checked=False, t=title, m=text: show_help(self, t, "## This page\n" + m)
        )
        return button

    @property
    def state(self) -> AppState:
        """Return the shared analysis settings."""
        return self.wizard().state

    def initializePage(self):
        """Load the map and restore the region controls."""
        self.state.prune_area_analysis_settings_to_current_outputs()
        self._detail_drag = None
        self._interaction_ax = None
        self.detail_navigation.update()
        self.detail_box_button.blockSignals(True)
        self.detail_box_button.setChecked(False)
        self.detail_box_button.blockSignals(False)
        self._drawing = None
        self._edit_drag = None
        self._undo_history = []
        self.undo_button.setEnabled(False)
        self._map_view = None
        self._has_area_view = False
        self.populate_controls()
        self.activate_drawing()

        try:
            self.load_data_cache()
            self.fit_regions_to_background()
            self.status_label.setText(self._grid_message or self.drawing_hint())
        except Exception as e:
            self.raw_arrays_cache = {}
            self.output_arrays_cache = {}
            QMessageBox.warning(
                self,
                "Could not prepare area-analysis preview",
                f"The app could not prepare the area-analysis preview.\n\n{str(e)}",
            )
            self.status_label.setText(
                "Area-analysis preview is unavailable. Please go back and check earlier settings."
            )

        self.update_drawing_buttons()
        self.redraw_all()

    def get_base_output_names(self) -> List[str]:
        """List available background maps."""
        names = []
        for name in self.state.get_ordered_names():
            if name not in names:
                names.append(name)
        for name in self.state.get_output_names():
            if name not in names:
                names.append(name)
        return names

    def populate_controls(self):
        """Restore region controls and chart selections from the project."""
        self._updating_controls = True
        output_names = self.chart_output_names()
        base_output_names = self.get_base_output_names()
        aa = self.state.area_analysis_settings

        if aa.base_output_name not in base_output_names:
            aa.base_output_name = base_output_names[0] if base_output_names else ""
        if not aa.plot_selection_initialized:
            if not aa.selected_output_names:
                aa.selected_output_names = self.chart_element_names()
            aa.plot_selection_initialized = True
        ensure_unique_region_colors(aa.regions)
        aa.enabled = True

        self.base_output_combo.clear()
        self.base_output_combo.addItems(base_output_names)
        if aa.base_output_name:
            self.base_output_combo.setCurrentText(aa.base_output_name)

        self.exclude_masked_checkbox.setChecked(bool(aa.exclude_masked))
        self.normalize_checkbox.setChecked(bool(aa.normalize_to_100))
        self.basis_combo.setCurrentIndex(1 if aa.use_processed_values else 0)
        self.common_checkbox.setChecked(bool(aa.common_pixels))
        self.error_bars_combo.setCurrentText(
            aa.error_bars if aa.error_bars in AREA_ERROR_BAR_OPTIONS else "None"
        )
        self.region_labels_checkbox.setChecked(bool(aa.show_region_labels))
        self.image_title_edit.setText(aa.image_title or "")
        self.title_edit.setText(aa.title or "")
        self.y_label_edit.setText(aa.y_label or "")
        self.right_y_label_edit.setText(aa.right_y_label or "")
        self.legend_position_combo.setCurrentText(
            normalize_line_profile_legend_position(aa.legend_position)
        )
        self.tick_size_combo.setCurrentText(
            aa.tick_label_size if aa.tick_label_size in TICK_LABEL_SIZE_OPTIONS else "Default"
        )
        self.text_size_combo.setCurrentText(
            aa.text_label_size if aa.text_label_size in TICK_LABEL_SIZE_OPTIONS else "Default"
        )

        self.output_table.blockSignals(True)
        self.output_table.setRowCount(0)
        for output_name in output_names:
            row = self.output_table.rowCount()
            self.output_table.insertRow(row)
            output_item = QTableWidgetItem(output_name)
            output_item.setFlags(output_item.flags() & ~Qt.ItemIsEditable)
            self.output_table.setItem(row, 0, output_item)
            use_item = QTableWidgetItem("")
            use_item.setFlags((use_item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            use_item.setCheckState(
                Qt.Checked if output_name in aa.selected_output_names else Qt.Unchecked
            )
            self.output_table.setItem(row, 1, use_item)
            unit_item = QTableWidgetItem(
                self.wizard().engine.area_output_units(output_name)["unit"]
            )
            unit_item.setFlags(unit_item.flags() & ~Qt.ItemIsEditable)
            self.output_table.setItem(row, 2, unit_item)
        self.output_table.blockSignals(False)

        self.only_element_combo.clear()
        self.only_element_combo.addItem("Choose one element…", None)
        for name in self.chart_element_names():
            self.only_element_combo.addItem(name, name)
        self.fill_opacity.setValue(int(aa.region_fill_opacity))
        self.detail_view_checkbox.setChecked(bool(aa.detail_enabled))
        self.detail_region_combo.setCurrentText(aa.detail_region_mode)
        self._common_preference = bool(aa.common_pixels)
        self.common_checkbox.setChecked(bool(aa.common_pixels or aa.normalize_to_100))
        self._updating_controls = False
        self.sync_controls_to_state()

    def load_data_cache(self):
        """Prepare the input and area arrays used by the preview."""
        self.raw_arrays_cache = self.wizard().engine.load_raw_arrays()
        self.output_arrays_cache = self.wizard().engine.prepare_area_arrays(self.raw_arrays_cache)

    def base_shape(self) -> Optional[Tuple[int, int]]:
        """Return the dimensions of the current background."""
        array = self.output_arrays_cache.get(self.base_output_combo.currentText().strip())
        return None if array is None else array.shape

    def base_pixel_size_um(self) -> Optional[float]:
        """Look up the background calibration when available."""
        try:
            return self.wizard().engine.get_pixel_size_um_for_output(
                self.base_output_combo.currentText().strip()
            )
        except Exception:
            return None

    def fit_regions_to_background(self):
        """Validate saved geometry without clipping, moving or discarding any outline."""
        self._grid_message = ""
        if not self.state.area_analysis_settings.regions:
            return 0
        try:
            signature, _ = self.wizard().engine.area_grid_info(
                self.output_arrays_cache, self.raw_arrays_cache
            )
            # Upgrade legacy projects only after verifying their saved cropping/calibration.
            self.state.area_analysis_settings.grid_signature = signature
        except ValueError as exc:
            self._grid_message = str(exc)
        return 0

    def selected_output_names_from_table(self) -> List[str]:
        """Collect the checked entries in the area output table."""
        selected = []
        for row in range(self.output_table.rowCount()):
            output_item = self.output_table.item(row, 0)
            use_item = self.output_table.item(row, 1)
            if (
                output_item is not None
                and use_item is not None
                and use_item.checkState() == Qt.Checked
            ):
                selected.append(output_item.text().strip())
        return selected

    def sync_controls_to_state(self):
        """Record the displayed options in the area settings."""
        if self._updating_controls:
            return
        aa = self.state.area_analysis_settings
        aa.enabled = True
        aa.base_output_name = self.base_output_combo.currentText().strip()
        aa.exclude_masked = self.exclude_masked_checkbox.isChecked()
        aa.normalize_to_100 = self.normalize_checkbox.isChecked()
        aa.use_processed_values = self.basis_combo.currentIndex() == 1
        if aa.normalize_to_100:
            self.common_checkbox.blockSignals(True)
            self.common_checkbox.setChecked(True)
            self.common_checkbox.blockSignals(False)
        elif not self.common_checkbox.isEnabled():
            self.common_checkbox.blockSignals(True)
            self.common_checkbox.setChecked(self._common_preference)
            self.common_checkbox.blockSignals(False)
        else:
            self._common_preference = self.common_checkbox.isChecked()
        aa.common_pixels = self._common_preference
        self.common_checkbox.setEnabled(not aa.normalize_to_100)
        aa.region_fill_opacity = self.fill_opacity.value()
        aa.error_bars = self.error_bars_combo.currentText().strip() or "None"
        aa.show_region_labels = self.region_labels_checkbox.isChecked()
        aa.image_title = self.image_title_edit.text().strip()
        aa.title = self.title_edit.text().strip()
        aa.y_label = self.y_label_edit.text().strip()
        aa.right_y_label = self.right_y_label_edit.text().strip()
        aa.legend_position = normalize_line_profile_legend_position(
            self.legend_position_combo.currentText()
        )
        aa.tick_label_size = self.tick_size_combo.currentText().strip() or "Default"
        aa.text_label_size = self.text_size_combo.currentText().strip() or "Default"
        aa.selected_output_names = self.selected_output_names_from_table()

    def on_controls_changed(self, *_):
        """Update the analysis after a control changes."""
        if self._updating_controls:
            return
        self.cancel_area_interaction()
        self.sync_controls_to_state()
        self.output_arrays_cache = self.wizard().engine.prepare_area_arrays(self.raw_arrays_cache)
        self.redraw_all()

    def on_output_table_changed(self, _item):
        """Refresh the comparison after a chart selection changes."""
        if self._updating_controls:
            return
        self.redraw_all()

    def on_base_output_changed(self, *_):
        """Reconcile regions and settings with a different background."""
        if self._updating_controls:
            return
        self.sync_controls_to_state()
        self._drawing = None
        self._edit_drag = None
        self._map_view = None
        self.fit_regions_to_background()
        self.navigation.update()
        self.redraw_all()
        self.status_label.setText(
            self._grid_message
            or "Background changed. Existing regions were retained; verify their positions."
        )

    def on_shape_changed(self, *_):
        """Switch the drawing controls to the chosen shape."""
        self.activate_drawing()
