"""Extract line samples and prepare distances and curves."""

import ast
from typing import Dict, List, Optional, Tuple

import numpy as np

from elementti.formulas import CompiledFormula
from elementti.numbers import parse_float_user_text


class LineProfiles:
    """Sample map values and construct the distance axis for a line."""

    @staticmethod
    def choose_line_profile_distance_axis(
        distance_pixels: np.ndarray, pixel_size_um: Optional[float]
    ) -> Tuple[np.ndarray, str, str, Optional[float]]:
        """Return distances for plotting and a suitable physical unit when possible."""
        pixel_distances = np.asarray(distance_pixels, dtype=float)
        if pixel_size_um is None or pixel_size_um <= 0:
            return pixel_distances, "pixels", "Distance along line (pixels)", None

        distance_um = pixel_distances * float(pixel_size_um)
        finite = distance_um[np.isfinite(distance_um)]
        total_um = float(np.max(finite)) if finite.size else 0.0

        if total_um > 0 and total_um < 1.0:
            return distance_um * 1000.0, "nm", "Distance along line (nm)", float(pixel_size_um)
        if total_um >= 1000.0:
            return distance_um / 1000.0, "mm", "Distance along line (mm)", float(pixel_size_um)
        return distance_um, "µm", "Distance along line (µm)", float(pixel_size_um)

    def formula_expression_uses_division(self, expression: str) -> bool:
        """Return True for formula maps that are ratio-like because they use division."""
        try:
            compiled = self.compile_formula(expression)
            return self.formula_tree_contains_division(compiled)
        except Exception:
            return "/" in str(expression)

    @staticmethod
    def formula_tree_contains_division(compiled: CompiledFormula) -> bool:
        """Check the expression tree for a division operation."""
        return any(
            isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
            for node in ast.walk(compiled.tree)
        )

    def is_ratio_like_output(self, output_name: str) -> bool:
        """Return True for normal ratios and formula maps that contain division."""
        ratio_names = {f"{num} / {den}" for num, den in self.state.selected_ratios}
        if output_name in ratio_names:
            return True

        for formula in self.state.selected_formulas:
            formula_name = formula.name.strip()
            if formula_name != output_name:
                continue
            try:
                compiled = self.compile_formula(formula.expression)
                return self.formula_tree_contains_division(compiled)
            except Exception:
                # If a formula somehow cannot be compiled here, keep it on the
                # value axis so the plotting code does not guess that it is a ratio.
                return False

        return False

    def classify_line_profile_outputs(
        self, selected_output_names: List[str]
    ) -> Tuple[List[str], List[str]]:
        """Split selected outputs into normal value curves and ratio-like curves."""
        value_curves = []
        ratio_curves = []
        for name in selected_output_names:
            if self.is_ratio_like_output(name):
                ratio_curves.append(name)
            else:
                value_curves.append(name)
        return value_curves, ratio_curves

    @staticmethod
    def apply_manual_y_limits(ax, min_text: str, max_text: str, axis_label: str) -> bool:
        """Apply optional manual y-axis limits. Returns True when either limit is manual."""
        min_text = str(min_text).strip()
        max_text = str(max_text).strip()
        if not min_text and not max_text:
            return False

        current_bottom, current_top = ax.get_ylim()
        bottom = (
            parse_float_user_text(min_text, f"{axis_label} minimum") if min_text else current_bottom
        )
        top = parse_float_user_text(max_text, f"{axis_label} maximum") if max_text else current_top
        if bottom >= top:
            raise ValueError(f"{axis_label} minimum must be smaller than {axis_label} maximum.")
        ax.set_ylim(bottom, top)
        return True

    @staticmethod
    def normalize_line_profile_values(values: np.ndarray, normalize_mode: str) -> np.ndarray:
        """Return a copy rescaled according to the selected profile mode."""
        mode = normalize_mode.strip().lower()
        normalized = np.array(values, dtype=float, copy=True)
        finite = normalized[np.isfinite(normalized)]

        if finite.size == 0 or mode == "raw values":
            return normalized

        if mode == "normalize 0-1":
            min_value = float(np.min(finite))
            max_value = float(np.max(finite))
            if max_value == min_value:
                normalized[np.isfinite(normalized)] = 0.0
            else:
                normalized = (normalized - min_value) / (max_value - min_value)
            return normalized

        if mode == "normalize by maximum":
            max_value = float(np.max(finite))
            if max_value != 0:
                normalized = normalized / max_value
            return normalized

        return normalized

    def extract_line_profile_data(
        self,
        output_arrays: Dict[str, np.ndarray],
        base_output_name: str,
        selected_output_names: List[str],
        start_x: float,
        start_y: float,
        end_x: float,
        end_y: float,
        normalize_mode: str = "Raw values",
    ) -> dict:
        """Sample nearest pixel centres and report distances along the unrounded line."""
        if base_output_name not in output_arrays:
            raise ValueError(f"Line-profile base output '{base_output_name}' is not available.")
        if not selected_output_names:
            raise ValueError("Please select at least one output to plot in the line profile.")

        base_array = output_arrays[base_output_name]
        rows, cols = base_array.shape

        for output_name in selected_output_names:
            if output_name not in output_arrays:
                raise ValueError(f"Line-profile output '{output_name}' is not available.")
            if output_arrays[output_name].shape != base_array.shape:
                raise ValueError(
                    f"Line-profile output '{output_name}' has shape {output_arrays[output_name].shape}, "
                    f"but the selected base output '{base_output_name}' has shape {base_array.shape}. "
                    "Line profiles require outputs with the same pixel dimensions."
                )

        dx = float(end_x) - float(start_x)
        dy = float(end_y) - float(start_y)
        line_length = float(np.hypot(dx, dy))
        if line_length <= 0:
            raise ValueError(
                "The line-profile start and end points are identical. Please draw a longer line."
            )

        n_points = max(int(np.ceil(line_length)) + 1, 2)
        xs = np.linspace(float(start_x), float(end_x), n_points)
        ys = np.linspace(float(start_y), float(end_y), n_points)

        xi = np.clip(np.rint(xs).astype(int), 0, cols - 1)
        yi = np.clip(np.rint(ys).astype(int), 0, rows - 1)
        distances = np.sqrt((xs - float(start_x)) ** 2 + (ys - float(start_y)) ** 2)

        pixel_size_um = None
        try:
            pixel_size_um = self.get_pixel_size_um_for_output(base_output_name)
        except Exception:
            # If the base output has no reliable common pixel size, keep pixel
            # distances instead of guessing a physical scale.
            pixel_size_um = None
        distance_axis, distance_axis_unit, distance_axis_label, used_pixel_size_um = (
            self.choose_line_profile_distance_axis(
                distances,
                pixel_size_um,
            )
        )

        values_by_name = {}
        raw_values_by_name = {}
        for output_name in selected_output_names:
            raw_values = output_arrays[output_name][yi, xi].astype(float)
            raw_values_by_name[output_name] = raw_values
            values_by_name[output_name] = self.normalize_line_profile_values(
                raw_values, normalize_mode
            )

        return {
            "base_output_name": base_output_name,
            "selected_output_names": list(selected_output_names),
            "start_x": float(start_x),
            "start_y": float(start_y),
            "end_x": float(end_x),
            "end_y": float(end_y),
            "distance_pixels": distances,
            "distance_axis": distance_axis,
            "distance_axis_unit": distance_axis_unit,
            "distance_axis_label": distance_axis_label,
            "pixel_size_um_per_pixel": used_pixel_size_um,
            "x_pixels": xs,
            "y_pixels": ys,
            "values_by_name": values_by_name,
            "raw_values_by_name": raw_values_by_name,
            "normalize_mode": normalize_mode,
        }
