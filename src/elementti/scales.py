"""Choose calibration and render lengths and scale bars."""

from typing import List, Optional, Tuple

import numpy as np
from matplotlib.colors import to_rgb

from elementti.calibration import parse_pixel_size_text_to_um
from elementti.numbers import parse_float_user_text
from elementti.plotting import DEFAULT_FONT_NAME


class ScaleBars:
    """Convert calibration into scale bars and line annotations."""

    @staticmethod
    def format_scale_bar_number(value: float) -> str:
        """Format the numerical part of a scale-bar label."""
        if abs(value - round(value)) < 1e-9:
            return str(int(round(value)))
        return f"{value:g}"

    @staticmethod
    def generate_nice_scale_lengths_um() -> List[float]:
        # Candidate physical lengths are intentionally restricted to clean
        # publication-style values. Lengths are stored internally in µm, but
        # labels may be shown as nm, µm, or mm.
        """List candidate scale lengths in micrometres in ascending order."""
        mantissas = [1, 2, 5, 10, 15, 20, 30, 50, 100]
        candidates = set()
        for exponent in range(-6, 10):
            factor = 10**exponent
            for mantissa in mantissas:
                candidates.add(float(mantissa * factor))
        return sorted(c for c in candidates if c > 0)

    @classmethod
    def choose_nice_scale_bar_length_um(cls, image_width_um: float, pixel_size_um: float) -> float:
        """Choose an automatic length for this image width and calibration."""
        if image_width_um <= 0 or pixel_size_um <= 0:
            return 1.0

        # Aim for a clean value close to one fifth to one fourth of the image width.
        target_um = image_width_um * 0.225
        preferred_low_um = image_width_um * 0.18
        preferred_high_um = image_width_um * 0.25
        visible_low_um = max(pixel_size_um * 10.0, image_width_um * 0.05)
        visible_high_um = image_width_um * 0.50

        if visible_low_um > visible_high_um:
            return image_width_um * 0.25

        candidates = [
            value
            for value in cls.generate_nice_scale_lengths_um()
            if visible_low_um <= value <= visible_high_um
        ]
        if not candidates:
            # Very small or unusual images: use a safe value near the target.
            return min(max(target_um, visible_low_um), visible_high_um)

        preferred = [
            value for value in candidates if preferred_low_um <= value <= preferred_high_um
        ]
        pool = preferred if preferred else candidates
        return float(min(pool, key=lambda value: abs(value - target_um)))

    @staticmethod
    def format_scale_bar_label(length_um: float) -> str:
        """Format a scale length with a physical unit."""
        if length_um < 1.0:
            length_nm = length_um * 1000.0
            return f"{ScaleBars.format_scale_bar_number(length_nm)} nm"
        if length_um >= 1000.0:
            length_mm = length_um / 1000.0
            return f"{ScaleBars.format_scale_bar_number(length_mm)} mm"
        return f"{ScaleBars.format_scale_bar_number(length_um)} µm"

    @staticmethod
    def format_line_length_number(value: float, allow_decimal: bool = False) -> str:
        """Format the numeric part of a measured line length."""
        if allow_decimal:
            rounded = round(float(value), 1)
            if abs(rounded - round(rounded)) < 1e-9:
                return str(int(round(rounded)))
            return f"{rounded:.1f}"
        return str(int(round(float(value))))

    @staticmethod
    def format_line_length_label(length_um: float) -> str:
        """Choose a physical unit and format the measured line length."""
        if length_um < 1.0:
            value_nm = max(0.1, length_um * 1000.0)
            return (
                f"{ScaleBars.format_line_length_number(value_nm, allow_decimal=value_nm < 10.0)} nm"
            )
        if length_um >= 1000.0:
            value_mm = max(0.1, length_um / 1000.0)
            return f"{ScaleBars.format_line_length_number(value_mm, allow_decimal=True)} mm"
        allow_decimal = length_um < 10.0
        return f"{ScaleBars.format_line_length_number(max(0.1, length_um), allow_decimal=allow_decimal)} µm"

    def get_pixel_size_um_for_input_name(self, input_name: str) -> Optional[float]:
        """Read an input calibration in micrometres per pixel."""
        for path, name in self.state.renamed_names_by_path.items():
            if name != input_name:
                continue
            settings = self.state.file_processing_settings.get(path)
            if not settings:
                return None
            pixel_size_text = settings.pixel_size_um.strip()
            if pixel_size_text == "":
                return None
            pixel_size_um = parse_pixel_size_text_to_um(pixel_size_text, "Pixel size")
            if pixel_size_um <= 0:
                raise ValueError(f"Pixel size for '{input_name}' must be greater than zero.")
            return pixel_size_um
        return None

    def get_pixel_size_um_for_output(self, output_name: str) -> Optional[float]:
        """Resolve the calibration for an output from the maps it uses."""
        direct_value = self.get_pixel_size_um_for_input_name(output_name)
        if direct_value is not None:
            return direct_value

        for numerator, denominator in self.state.selected_ratios:
            ratio_name = f"{numerator} / {denominator}"
            if ratio_name != output_name:
                continue

            numerator_value = self.get_pixel_size_um_for_input_name(numerator)
            denominator_value = self.get_pixel_size_um_for_input_name(denominator)
            if numerator_value is None or denominator_value is None:
                return None

            tolerance = max(abs(numerator_value), abs(denominator_value), 1.0) * 1e-6
            if abs(numerator_value - denominator_value) > tolerance:
                raise ValueError(
                    f"Scale bar cannot be assigned to ratio '{output_name}' because '{numerator}' "
                    f"and '{denominator}' have different pixel sizes "
                    f"({numerator_value:g} and {denominator_value:g} µm/pixel)."
                )
            return numerator_value

        for formula in self.state.selected_formulas:
            formula_name = formula.name.strip()
            if formula_name != output_name:
                continue

            referenced_names = self.get_formula_referenced_names(formula.expression)
            pixel_sizes = []
            missing_names = []
            for input_name in referenced_names:
                value = self.get_pixel_size_um_for_input_name(input_name)
                if value is None:
                    missing_names.append(input_name)
                else:
                    pixel_sizes.append((input_name, value))

            if missing_names:
                return None
            if not pixel_sizes:
                return None

            first_name, first_value = pixel_sizes[0]
            for other_name, other_value in pixel_sizes[1:]:
                tolerance = max(abs(first_value), abs(other_value), 1.0) * 1e-6
                if abs(first_value - other_value) > tolerance:
                    details = ", ".join(f"{name}: {value:g}" for name, value in pixel_sizes)
                    raise ValueError(
                        f"Scale bar cannot be assigned to formula '{output_name}' because referenced input maps "
                        f"have different pixel sizes (µm/pixel): {details}."
                    )
            return first_value

        return None

    def get_scale_bar_draw_info(
        self, array_shape: Tuple[int, int], pixel_size_um: Optional[float]
    ) -> Optional[dict]:
        """Validate the bar length and return its physical and pixel dimensions."""
        settings = self.state.scale_bar_settings
        if not settings.enabled:
            return None

        if pixel_size_um is None:
            raise ValueError(
                "Scale-bar export is enabled, but no pixel size is available for this output."
            )
        if pixel_size_um <= 0:
            raise ValueError("Pixel size (µm/pixel) must be greater than zero.")

        rows, cols = array_shape
        manual_length_text = settings.length_um.strip()
        if manual_length_text:
            length_um = parse_float_user_text(manual_length_text, "Scale-bar length (µm)")
            if length_um <= 0:
                raise ValueError("Scale-bar length (µm) must be greater than zero.")
            length_px = length_um / pixel_size_um
            if length_px < 10:
                raise ValueError(
                    "The selected scale-bar length is too small to be visible "
                    f"({length_px:.1f} pixels). Choose a longer value or leave the length blank for automatic selection."
                )
            if length_px > cols * 0.50:
                raise ValueError(
                    "The selected scale-bar length is too large for this image "
                    f"({length_px:.1f} pixels, image width {cols} pixels). Choose a shorter value or leave the length blank for automatic selection."
                )
        else:
            image_width_um = cols * pixel_size_um
            length_um = self.choose_nice_scale_bar_length_um(image_width_um, pixel_size_um)
            length_px = length_um / pixel_size_um

        return {
            "length_px": float(length_px),
            "length_um": float(length_um),
            "color": settings.color.strip() or "white",
            "position": settings.position.strip().lower() or "lower right",
        }

    def draw_scale_bar(
        self, ax, array_shape: Tuple[int, int], pixel_size_um: Optional[float]
    ) -> None:
        """Draw the configured bar and label in the selected corner."""
        info = self.get_scale_bar_draw_info(array_shape, pixel_size_um)
        if info is None:
            return

        rows, cols = array_shape
        length_px = info["length_px"]
        color = info["color"]
        position = info["position"]
        label = self.format_scale_bar_label(info["length_um"])

        margin_x = max(cols * 0.05, 8.0)
        margin_y = max(rows * 0.06, 8.0)
        label_offset = max(rows * 0.045, 6.0)
        line_width = max(2.5, min(rows, cols) * 0.012)

        upper = position.startswith("upper")
        right = position.endswith("right")

        if right:
            x_end = cols - margin_x
            x_start = x_end - length_px
        else:
            x_start = margin_x
            x_end = x_start + length_px
        y = margin_y if upper else rows - margin_y

        ax.plot([x_start, x_end], [y, y], color=color, linewidth=line_width, solid_capstyle="butt")
        text_y = y + label_offset if upper else y - label_offset
        va = "top" if upper else "bottom"

        try:
            r, g, b = to_rgb(color)
            brightness = 0.2126 * r + 0.7152 * g + 0.0722 * b
        except Exception:
            brightness = 1.0
        box_facecolor = "black" if brightness > 0.45 else "white"
        box_alpha = 0.48

        ax.text(
            (x_start + x_end) / 2.0,
            text_y,
            label,
            color=color,
            ha="center",
            va=va,
            fontsize=10,
            fontname=DEFAULT_FONT_NAME,
            bbox=dict(facecolor=box_facecolor, alpha=box_alpha, edgecolor="none", pad=1.6),
        )

    def draw_line_length_label(
        self,
        ax,
        line_coords: Optional[Tuple[float, float, float, float]],
        pixel_size_um: Optional[float],
        array_shape: Tuple[int, int],
    ) -> None:
        """Annotate a drawn line with its length when possible."""
        if line_coords is None or pixel_size_um is None or pixel_size_um <= 0:
            return

        start_x, start_y, end_x, end_y = line_coords
        length_px = float(np.hypot(float(end_x) - float(start_x), float(end_y) - float(start_y)))
        if length_px <= 0:
            return

        label = self.format_line_length_label(length_px * pixel_size_um)
        rows, cols = array_shape
        mid_x = (float(start_x) + float(end_x)) / 2.0
        mid_y = (float(start_y) + float(end_y)) / 2.0
        offset_y = max(rows * 0.025, 5.0)
        text_y = float(np.clip(mid_y - offset_y, 0, rows - 1))

        ax.text(
            mid_x,
            text_y,
            label,
            color="white",
            ha="center",
            va="bottom",
            fontsize=9,
            fontname=DEFAULT_FONT_NAME,
            bbox=dict(facecolor="black", alpha=0.62, edgecolor="none", pad=1.5),
            zorder=30,
        )
