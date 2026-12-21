"""Parse numerical settings and format values for display."""

import re
import unicodedata
from typing import List, Optional

import numpy as np


def parse_float_user_text(value_text: str, field_name: str = "Value") -> float:
    """Parse a user-entered number from common international formats.

    Supported examples include 1.874568, 1,874568, 1,234.56,
    1.234,56, 1 234,56, 1'234.56, and full-width digit forms.
    """
    text = unicodedata.normalize("NFKC", str(value_text))
    text = text.strip()
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = re.sub(r"[\s']+", "", text)

    if text == "":
        raise ValueError(f"{field_name} is empty.")

    # Accept either comma or dot as decimal separator. If both appear, the
    # rightmost separator is interpreted as the decimal separator and the
    # other separator is treated as a thousands/grouping separator.
    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts) > 2:
            text = "".join(parts[:-1]) + "." + parts[-1]
        else:
            text = text.replace(",", ".")
    elif text.count(".") > 1:
        parts = text.split(".")
        text = "".join(parts[:-1]) + "." + parts[-1]

    try:
        return float(text)
    except ValueError:
        raise ValueError(f"{field_name} must be a valid number.")


def split_numeric_list_text(list_text: str) -> List[str]:
    """Split a list of numbers using the supported separators."""
    text = unicodedata.normalize("NFKC", str(list_text)).strip()
    if text == "":
        return []
    # Semicolon is recommended when decimal commas are used, e.g. 0,5; 1,0.
    if ";" in text:
        return [p.strip() for p in text.split(";") if p.strip()]
    return [p.strip() for p in text.split(",") if p.strip()]


def parse_bins_text(bins_text: str) -> List[float]:
    """Parse the manual colour boundaries in the supplied order."""
    parts = split_numeric_list_text(bins_text)
    return [parse_float_user_text(p, "Manual-bin boundary") for p in parts]


def parse_color_list(color_text: str) -> List[str]:
    """Split a list of colour specifications."""
    return [c.strip() for c in color_text.split(",") if c.strip()]


def format_detected_float(value: float) -> str:
    """Format a detected number for an editable field."""
    return f"{float(value):.9g}"


def format_plot_number(value: float) -> str:
    """Format axis/colorbar numbers compactly while preserving meaningful precision."""
    value = float(value)
    if not np.isfinite(value):
        return str(value)
    if abs(value - round(value)) < 1e-10:
        return str(int(round(value)))
    return f"{value:.6g}"


TICK_LABEL_SIZE_OPTIONS = [
    "Default",
    "6",
    "7",
    "8",
    "9",
    "10",
    "11",
    "12",
    "14",
    "16",
    "18",
    "20",
]


def parse_tick_label_size(value_text: str) -> Optional[float]:
    """Return a positive font size in points, or None when the default size should be used."""
    text = str(value_text).strip()
    if text == "" or text.lower() == "default":
        return None
    try:
        size = float(text)
    except ValueError:
        return None
    if size > 0:
        return size
    return None


DEFAULT_LABEL_FONT_SIZE = 10


LABEL_FONT_SIZE_MIN = 8


LABEL_FONT_SIZE_MAX = 20


def normalize_label_font_size(value_text, default: int = DEFAULT_LABEL_FONT_SIZE) -> str:
    """Return a whole-number font size (as text) clamped to the allowed range.

    Anything that cannot be read as a number (including the legacy "Default") falls back to the
    default size, so older saved settings keep working.
    """
    try:
        size = int(round(float(str(value_text).strip())))
    except (TypeError, ValueError):
        return str(default)
    size = max(LABEL_FONT_SIZE_MIN, min(LABEL_FONT_SIZE_MAX, size))
    return str(size)


def format_table_number_4dp(value) -> str:
    """Format a value with at most 4 decimal places, trimming trailing zeros."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return ""
    if not np.isfinite(num):
        return ""
    text = f"{round(num, 4):.4f}".rstrip("0").rstrip(".")
    if text in ("", "-", "-0"):
        return "0"
    return text
