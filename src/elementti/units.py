"""Identify the units of the source and output maps."""

import csv
import io
import re
import unicodedata

import numpy as np

from elementti.numbers import parse_float_user_text


def header_data_type(raw: bytes) -> str:
    """Return the first type declaration within the first twenty CSV records."""
    text = raw.replace(b"\xa0", b" ").decode("utf-8-sig", errors="ignore")
    for index, row in enumerate(csv.reader(io.StringIO(text))):
        if index >= 20:
            break
        if len(row) > 1 and row[0].strip().lower() == "data type":
            return row[1].strip()
    return ""


def area_data_type(file_path: str) -> str:
    """Read the declared units from the header, never from a filename."""
    try:
        with open(file_path, "rb") as f:
            header = f.read(65536)
        return header_data_type(header)
    except (OSError, csv.Error):
        pass
    return ""


def area_unit_info(data_type: str, scale_factor: str) -> dict:
    """Interpret the declared quantity and flag a scale factor inconsistent with its units."""
    text = unicodedata.normalize("NFKC", data_type).upper().replace(" ", "").replace("×", "X")
    match = re.fullmatch(
        r"(AT%|ATOMIC%|ATOMICPCT|WT%|WEIGHT%|WEIGHTPCT)(?:X(\d+(?:\.\d+)?))?", text
    )
    expected, warning = None, ""
    if match:
        divisor = float(match.group(2) or "1")
        if divisor <= 0:
            return dict(
                unit="scaled values",
                data_type=data_type,
                scale_factor=scale_factor,
                expected_scale_factor=None,
                warning="Invalid percentage multiplier in the header.",
            )
        expected = 1.0 / divisor
        unit = "at.%" if match.group(1).startswith("AT") else "wt.%"
        if not np.isclose(
            parse_float_user_text(scale_factor, "Scale factor"), expected, rtol=1e-9, atol=0
        ):
            unit, warning = (
                "scaled values",
                f"Declared {data_type} needs scale factor {expected:g}.",
            )
    elif text == "VIDEO":
        unit = "greyscale"
    elif "COUNT" in text:
        unit = (
            "counts"
            if np.isclose(parse_float_user_text(scale_factor, "Scale factor"), 1)
            else "scaled counts"
        )
    else:
        unit = "scaled values"
    return dict(
        unit=unit,
        data_type=data_type or "Not declared",
        scale_factor=scale_factor,
        expected_scale_factor=expected,
        warning=warning,
    )
