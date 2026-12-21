"""Define the project state and settings shared by all entry points."""

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from elementti.sources import source_key, source_time


def normalize_line_profile_legend_position(position: str) -> str:
    """Resolve a line legend position to a supported option."""
    value = str(position).strip().lower()
    if value in {"outside right", "right outside", "outside", "right"}:
        return "Outside right"
    return "Inside plot"


GRAYSCALE_CONDITIONS = ["below", "above", "between", "outside"]


CONDITIONAL_OPERATORS = ["above", "below", "between"]


def normalize_grayscale_condition(condition: str) -> str:
    """Convert a grayscale comparison to its stored name."""
    value = condition.strip().lower()
    if value in ("below", "<="):
        return "below"
    if value in ("above", ">="):
        return "above"
    if value == "between":
        return "between"
    if value == "outside":
        return "outside"
    return condition.strip()


def normalize_conditional_operator(operator: str) -> str:
    """Convert a replacement comparison to its stored name."""
    value = operator.strip().lower()
    if value in (">", ">=", "above"):
        return "above"
    if value in ("<", "<=", "below"):
        return "below"
    if value == "between":
        return "between"
    return operator.strip()


def is_grayscale_name(name: str) -> bool:
    """Check whether a map name suggests a grayscale input."""
    lower = name.lower()
    return any(token in lower for token in ("grey", "gray", "grayscale", "greyscale"))


def default_colorbar_label(output_name: str) -> str:
    """Choose the initial colour bar label for a named output."""
    return output_name


@dataclass
class FileReadSettings:
    """Store the one-based crop lists, multiplier and pixel calibration for an input."""

    manual_rows: str = "[1-5]"
    manual_columns: str = ""
    scale_factor: str = "0.01"
    pixel_size_um: str = ""


@dataclass
class OutputDisplaySettings:
    """Store limits, colours, bins and label sizes for one output."""

    mode: str = "Continuous"
    colormap: str = "viridis"
    colorbar_side: str = "right"
    colorbar_label: str = ""
    display_min: str = ""
    display_max: str = ""
    bins: str = ""
    bin_colors: str = ""
    # Font size (in points) for the colorbar numbers; "Default" keeps Matplotlib's size.
    tick_label_size: str = "Default"
    # Font size (in points) for the colorbar text label; "Default" keeps Matplotlib's size.
    text_label_size: str = "Default"


@dataclass
class LineProfileCurveSettings:
    """Store the visibility, colour and width of one curve."""

    enabled: bool = True
    color: str = ""
    line_width: str = "2.0"


@dataclass
class LineProfileSettings:
    """Store line endpoints, selected outputs, normalisation and chart formatting."""

    enabled: bool = False
    base_output_name: str = ""
    selected_output_names: List[str] = field(default_factory=list)
    start_x: Optional[float] = None
    start_y: Optional[float] = None
    end_x: Optional[float] = None
    end_y: Optional[float] = None
    normalize_mode: str = "Raw values"
    image_title: str = ""
    image_x_label: str = ""
    image_y_label: str = ""
    title: str = ""
    # Blank x_label means automatic: physical distance if a pixel size is available, otherwise pixels.
    # When x_label_is_custom is True, x_label is used exactly as typed, and an empty
    # x_label means the line-profile x-axis shows no label at all.
    x_label: str = ""
    x_label_is_custom: bool = False
    y_label: str = "Value"
    y_min: str = ""
    y_max: str = ""
    right_y_label: str = "Ratio value"
    right_y_min: str = ""
    right_y_max: str = ""
    legend_position: str = "Inside plot"
    # Font size (in points) for the line-profile axis numbers; "Default" keeps Matplotlib's size.
    tick_label_size: str = "Default"
    # Font size (in points) for the line-profile text labels (axis labels, title, legend, and the
    # map-panel labels); "Default" keeps Matplotlib's size.
    text_label_size: str = "Default"
    curve_settings: Dict[str, LineProfileCurveSettings] = field(default_factory=dict)


DEFAULT_LINE_PROFILE_COLORS = [
    "blue",
    "orange",
    "green",
    "red",
    "purple",
    "brown",
    "pink",
    "gray",
    "olive",
    "cyan",
]


AREA_SHAPES = ["Rectangle", "Square", "Ellipse", "Circle", "Polygon", "Freehand"]


AREA_TWO_POINT_SHAPES = ("Rectangle", "Square", "Ellipse", "Circle")


AREA_ERROR_BAR_OPTIONS = ["None", "Standard deviation"]


DEFAULT_AREA_REGION_COLORS = [
    "red",
    "dodgerblue",
    "orange",
    "magenta",
    "limegreen",
    "gold",
    "turquoise",
    "sienna",
    "blueviolet",
    "deeppink",
]


@dataclass
class AreaRegion:
    """Identify one region and store its outline in pixel coordinates."""

    name: str = ""
    shape: str = "Rectangle"
    # Outline in pixel coordinates, [[x, y], ...]. Rectangle, Square, Ellipse and Circle: two opposite
    # corners of the box around the shape. Polygon and Freehand: the corner points in the order drawn.
    points: List[List[float]] = field(default_factory=list)
    color: str = ""
    region_id: str = field(default_factory=lambda: uuid.uuid4().hex)


@dataclass
class AreaAnalysisSettings:
    """Store the grid, regions, statistical options and detail view for area analysis."""

    enabled: bool = False
    base_output_name: str = ""
    selected_output_names: List[str] = field(default_factory=list)
    regions: List[AreaRegion] = field(default_factory=list)
    # Pixels hidden by a greyscale mask (pores, resin, background) are left out of the statistics.
    exclude_masked: bool = True
    use_processed_values: bool = False
    common_pixels: bool = True
    grid_signature: dict = field(default_factory=dict)
    plot_selection_initialized: bool = False
    region_fill_opacity: int = 12
    detail_enabled: bool = False
    detail_bounds: List[float] = field(default_factory=list)
    detail_region_mode: str = "Visible regions"
    detail_region_ids: List[str] = field(default_factory=list)
    # The means of the selected element maps are rescaled so that they add up to 100.
    normalize_to_100: bool = False
    error_bars: str = "None"
    show_region_labels: bool = True
    image_title: str = ""
    title: str = ""
    # Blank labels mean automatic.
    y_label: str = ""
    right_y_label: str = ""
    legend_position: str = "Inside plot"
    tick_label_size: str = "Default"
    text_label_size: str = "Default"


@dataclass
class LowValueRule:
    """Set the lower bound for finite input values."""

    enabled: bool = False
    floor: str = ""


@dataclass
class GrayscaleMaskRule:
    """Choose a source interval, output target and overlay colour."""

    enabled: bool = True
    source_name: str = ""
    target_output_name: str = "All outputs"
    condition: str = "below"
    value_a: str = ""
    value_b: str = ""
    color: str = "white"


@dataclass
class ConditionalReplacementRule:
    """Choose a source comparison and a replacement for the target map."""

    enabled: bool = True
    condition_source_name: str = ""
    condition_operator: str = "above"
    value_a: str = ""
    value_b: str = ""
    target_name: str = ""
    replacement_value: str = ""


@dataclass
class MaskingAndNoiseSettings:
    """Group numerical rules and display masks with their independent switches."""

    enabled: bool = False
    grayscale_enabled: bool = False
    grayscale_rules: List[GrayscaleMaskRule] = field(default_factory=list)
    low_value_enabled: bool = False
    low_value_by_name: Dict[str, LowValueRule] = field(default_factory=dict)
    conditional_enabled: bool = False
    conditional_rules: List[ConditionalReplacementRule] = field(default_factory=list)


@dataclass
class ScaleBarSettings:
    """Store the physical length, position and colour of the scale bar."""

    enabled: bool = False
    length_um: str = ""
    color: str = "white"
    position: str = "lower right"


@dataclass
class FormulaOutput:
    """Pair a user-facing output name with a formula expression."""

    name: str = ""
    expression: str = ""


@dataclass
class AppState:
    """Hold the input identities, analysis settings and output choices for one run."""

    selected_file_paths: List[str] = field(default_factory=list)
    acquisition_reference_path: str = ""
    source_fingerprints: Dict[str, dict] = field(default_factory=dict)
    loaded_source_fingerprints: Dict[str, dict] = field(default_factory=dict)
    source_decisions: List[dict] = field(default_factory=list)
    source_mode: str = "new"
    source_dataset_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    renamed_names_by_path: Dict[str, str] = field(default_factory=dict)
    selected_maps: List[str] = field(default_factory=list)
    selected_ratios: List[Tuple[str, str]] = field(default_factory=list)
    selected_formulas: List[FormulaOutput] = field(default_factory=list)
    file_processing_settings: Dict[str, FileReadSettings] = field(default_factory=dict)
    processed_min_max_by_name: Dict[str, Tuple[Optional[float], Optional[float]]] = field(
        default_factory=dict
    )
    display_settings: Dict[str, OutputDisplaySettings] = field(default_factory=dict)
    line_profile_settings: LineProfileSettings = field(default_factory=LineProfileSettings)
    area_analysis_settings: AreaAnalysisSettings = field(default_factory=AreaAnalysisSettings)
    masking_and_noise_settings: MaskingAndNoiseSettings = field(
        default_factory=MaskingAndNoiseSettings
    )
    scale_bar_settings: ScaleBarSettings = field(default_factory=ScaleBarSettings)
    output_folder: str = ""
    project_name: str = ""
    save_png: bool = True
    save_csv: bool = True
    save_word: bool = True
    figure_format: str = "png"
    figure_dpi: int = 300
    sample_data_folder: str = ""
    sample_data_mode: str = ""
    sample_data_seed: Optional[int] = None

    def get_ordered_names(self) -> List[str]:
        """Return input names in file selection order."""
        return [
            self.renamed_names_by_path[path]
            for path in self.selected_file_paths
            if path in self.renamed_names_by_path
        ]

    def get_named_files(self) -> Dict[str, str]:
        """Map each assigned input name to its selected file path."""
        return {
            self.renamed_names_by_path[path]: path
            for path in self.selected_file_paths
            if path in self.renamed_names_by_path
        }

    def get_output_names(self) -> List[str]:
        """List the requested maps, ratios and formulas in output order."""
        outputs = list(self.selected_maps)
        outputs.extend(f"{num} / {den}" for num, den in self.selected_ratios)
        outputs.extend(formula.name for formula in self.selected_formulas)
        return outputs

    def reset_outputs_and_display(self) -> None:
        """Reset output selection and its dependent display settings."""
        self.selected_maps = []
        self.selected_ratios = []
        self.selected_formulas = []
        self.display_settings.clear()
        self.processed_min_max_by_name.clear()
        self.reset_line_profile_settings()
        self.reset_area_analysis_settings()

    def reset_line_profile_settings(self) -> None:
        """Restore the line profile defaults."""
        self.line_profile_settings = LineProfileSettings(
            base_output_name=self.renamed_names_by_path.get(self.acquisition_reference_path, "")
        )

    def reset_area_analysis_settings(self) -> None:
        """Restore the area analysis defaults."""
        self.area_analysis_settings = AreaAnalysisSettings(
            base_output_name=self.renamed_names_by_path.get(self.acquisition_reference_path, "")
        )

    def reset_masking_settings(self) -> None:
        """Restore the masking and numerical rule defaults."""
        self.masking_and_noise_settings = MaskingAndNoiseSettings()

    def reset_scale_bar_settings(self) -> None:
        """Restore the scale bar defaults."""
        self.scale_bar_settings = ScaleBarSettings()

    def reset_all_dependent_settings(self) -> None:
        """Clear settings that depend on the input selection."""
        active = {source_key(path) for path in self.selected_file_paths}
        previous = set(self.source_fingerprints)
        self.source_fingerprints = {
            key: value for key, value in self.source_fingerprints.items() if key in active
        }
        self.loaded_source_fingerprints = {
            key: value for key, value in self.loaded_source_fingerprints.items() if key in active
        }
        if not active or (previous and not previous.intersection(active)):
            self.source_mode = "new"
            self.source_dataset_id = uuid.uuid4().hex
            self.source_decisions = []
        elif previous and previous != active:
            self.source_decisions.append(
                dict(
                    action="input_selection_changed",
                    time_utc=source_time(),
                    reason="The selected input files changed and dependent analysis settings were reset.",
                )
            )
            if self.source_mode == "original":
                self.source_mode = "reviewed"
        self.reset_outputs_and_display()
        self.reset_masking_settings()
        self.reset_scale_bar_settings()

    def clear_display_results_only(self) -> None:
        """Discard display results while retaining the input selection."""
        self.display_settings.clear()
        self.processed_min_max_by_name.clear()

    def prune_display_settings_to_current_outputs(self) -> None:
        """Discard display settings for outputs no longer present."""
        allowed = set(self.get_output_names())
        self.display_settings = {
            name: settings for name, settings in self.display_settings.items() if name in allowed
        }
        self.processed_min_max_by_name = {
            name: minmax
            for name, minmax in self.processed_min_max_by_name.items()
            if name in allowed
        }
        self.prune_line_profile_settings_to_current_outputs()
        self.prune_area_analysis_settings_to_current_outputs()

    def prune_area_analysis_settings_to_current_outputs(self) -> None:
        """Reconcile the area selection with the remaining outputs."""
        allowed_outputs = set(self.get_output_names()) | set(self.get_ordered_names())
        allowed_base = allowed_outputs | set(self.get_ordered_names())
        aa = self.area_analysis_settings
        if aa.base_output_name not in allowed_base:
            # The regions are kept: the page checks them against the size of the new background.
            # A greyscale image is the easiest background for drawing regions, when there is one.
            candidates = self.get_ordered_names() + self.get_output_names()
            aa.base_output_name = next(
                (name for name in candidates if is_grayscale_name(name)),
                next(iter(candidates), ""),
            )
        aa.selected_output_names = [
            name for name in aa.selected_output_names if name in allowed_outputs
        ]

    def prune_line_profile_settings_to_current_outputs(self) -> None:
        """Reconcile the profile selection with the remaining outputs."""
        allowed_curves = set(self.get_output_names())
        allowed_base = allowed_curves | set(self.get_ordered_names())
        lp = self.line_profile_settings

        if lp.base_output_name not in allowed_base:
            lp.base_output_name = next(iter(allowed_base), "")
            lp.start_x = None
            lp.start_y = None
            lp.end_x = None
            lp.end_y = None

        lp.selected_output_names = [
            name for name in lp.selected_output_names if name in allowed_curves
        ]
        lp.curve_settings = {
            name: settings for name, settings in lp.curve_settings.items() if name in allowed_curves
        }
