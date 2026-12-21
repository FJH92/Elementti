"""Interpret pixel size metadata and convert distances to micrometres."""

import re
import unicodedata

from elementti.numbers import format_detected_float, parse_float_user_text

PIXEL_SIZE_NUMBER_PATTERN = r"(?P<value>[+-]?(?:\d+(?:[ \t.,'’]\d+)*|[.,]\d+)(?:[eE][+-]?\d+)?)"


PIXEL_SIZE_UNIT_PATTERN = (
    r"(?<![A-Za-zµμ])(?P<unit>"
    r"nanometers?|nanometres?|nm|"
    r"micrometers?|micrometres?|microns?|µm|μm|um|"
    r"millimeters?|millimetres?|mm|"
    r"centimeters?|centimetres?|cm|"
    r"meters?|metres?|m"
    r")"
    r"(?![A-Za-zµμ])"
)


PIXEL_SIZE_KEYWORD_PATTERN = (
    r"(?:pixel\s*(?:size|width|height|spacing|resolution)|"
    r"pix(?:el)?\s*size|step\s*size|calibration|resolution)"
)


def normalize_pixel_size_unit(unit_text: str) -> str:
    """Convert a pixel unit spelling to a common representation."""
    unit = unicodedata.normalize("NFKC", str(unit_text)).strip().lower().replace("μ", "µ")
    unit = unit.rstrip(".:")

    if unit in ("nm", "nanometer", "nanometers", "nanometre", "nanometres"):
        return "nm"
    if unit in (
        "µm",
        "um",
        "micrometer",
        "micrometers",
        "micrometre",
        "micrometres",
        "micron",
        "microns",
    ):
        return "µm"
    if unit in ("mm", "millimeter", "millimeters", "millimetre", "millimetres"):
        return "mm"
    if unit in ("cm", "centimeter", "centimeters", "centimetre", "centimetres"):
        return "cm"
    if unit in ("m", "meter", "meters", "metre", "metres"):
        return "m"

    raise ValueError(f"Unsupported pixel-size unit '{unit_text}'.")


def pixel_size_unit_factor_to_um(unit_text: str) -> float:
    """Return the multiplier that converts this unit to micrometres."""
    unit = normalize_pixel_size_unit(unit_text)
    factors = {
        "nm": 0.001,
        "µm": 1.0,
        "mm": 1000.0,
        "cm": 10000.0,
        "m": 1000000.0,
    }
    return factors[unit]


def _plain_pixel_size(text: str, field_name: str) -> float | None:
    """Return a bare numerical value or let the caller parse a unit-bearing entry."""
    try:
        return parse_float_user_text(text, field_name)
    except ValueError:
        return None


def parse_pixel_size_text_to_um(value_text: str, field_name: str = "Pixel size") -> float:
    """Parse a pixel size and return micrometres per pixel.

    Plain numbers are interpreted as µm/pixel for backward compatibility.
    Unit-aware entries such as 1874 nm/pixel, 1.874 µm, 0.001874 mm/px,
    or 1.874 um per pixel are converted to µm/pixel.
    """
    text = unicodedata.normalize("NFKC", str(value_text)).replace("μ", "µ").strip()
    if text == "":
        raise ValueError(f"{field_name} is empty.")

    plain = _plain_pixel_size(text, field_name)
    if plain is not None:
        return plain

    unit_after_value = re.search(
        PIXEL_SIZE_NUMBER_PATTERN
        + r"\s*"
        + PIXEL_SIZE_UNIT_PATTERN
        + r"(?:\s*(?:/|per)\s*(?:pixel|px))?",
        text,
        re.I,
    )
    if unit_after_value:
        value = parse_float_user_text(unit_after_value.group("value"), field_name)
        return value * pixel_size_unit_factor_to_um(unit_after_value.group("unit"))

    unit_before_value = re.search(
        PIXEL_SIZE_UNIT_PATTERN
        + r"\s*(?:/\s*(?:pixel|px))?[^\n\r0-9+-]{0,40}"
        + PIXEL_SIZE_NUMBER_PATTERN,
        text,
        re.I,
    )
    if unit_before_value:
        value = parse_float_user_text(unit_before_value.group("value"), field_name)
        return value * pixel_size_unit_factor_to_um(unit_before_value.group("unit"))

    raise ValueError(
        f"{field_name} must be a positive number, optionally followed by nm, µm/um, mm, cm, or m."
    )


def detect_pixel_size_um_from_file(file_path: str) -> str:
    """Try to detect and convert pixel size from CSV metadata/header text.

    The returned value is always formatted as µm/pixel. Recognized metadata may
    use nm, µm/um, mm, cm, or m. Pure numeric map data without metadata will
    return an empty string.
    """
    try:
        with open(file_path, "rb") as f:
            raw = f.read(65536)
    except Exception:
        return ""

    text = raw.replace(b"\xa0", b" ").decode("utf-8", errors="ignore")
    text = unicodedata.normalize("NFKC", text).replace("μ", "µ")

    number = PIXEL_SIZE_NUMBER_PATTERN
    unit = PIXEL_SIZE_UNIT_PATTERN
    keyword = PIXEL_SIZE_KEYWORD_PATTERN

    patterns = [
        # Common form: Pixel Size 1874.568 nm/pixel
        re.compile(
            keyword
            + r"[^\n\r0-9+-]{0,120}"
            + number
            + r"\s*"
            + unit
            + r"(?:\s*(?:/|per)\s*(?:pixel|px))?",
            re.I,
        ),
        # Common form without a keyword but with explicit per-pixel unit.
        re.compile(number + r"\s*" + unit + r"\s*(?:/|per)\s*(?:pixel|px)", re.I),
        # Some exports write the unit before the value, e.g. Pixel size [nm] 1874.568.
        re.compile(keyword + r"[^\n\r]{0,80}?" + unit + r"[^\n\r0-9+-]{0,80}" + number, re.I),
        # Value and unit before the keyword, e.g. 1874.568 nm pixel size.
        re.compile(number + r"\s*" + unit + r"[^\n\r]{0,80}" + keyword, re.I),
    ]

    for pattern in patterns:
        match = pattern.search(text)
        if not match:
            continue
        try:
            value = parse_float_user_text(match.group("value"), "Detected pixel size")
            value_um = value * pixel_size_unit_factor_to_um(match.group("unit"))
        except ValueError:
            continue
        if value_um > 0:
            return format_detected_float(value_um)

    # Backward-compatible fallback: if metadata clearly says pixel size but does
    # not state a unit, assume the value is already in µm/pixel. Users still see
    # and can edit the value on the preprocessing page before export.
    legacy_pattern = re.compile(keyword + r"[^\n\r0-9+-]{0,120}" + number, re.I)
    match = legacy_pattern.search(text)
    if match:
        try:
            value = parse_float_user_text(match.group("value"), "Detected pixel size")
        except ValueError:
            value = 0.0
        if value > 0:
            return format_detected_float(value)

    return ""
