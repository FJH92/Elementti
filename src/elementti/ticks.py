"""Format tick labels and mark clipping at display limits."""

from typing import List, Optional, Tuple

import numpy as np

from elementti.numbers import format_plot_number


def format_colorbar_tick_value(value: float) -> str:
    """Format a numerical colour bar tick."""
    return f"{float(value):.9g}"


def floats_close(a: float, b: float) -> bool:
    """Check whether two tick positions are close enough to merge."""
    scale = max(abs(float(a)), abs(float(b)), 1.0)
    return abs(float(a) - float(b)) <= scale * 1e-9


def dedupe_sorted_floats(values: List[float]) -> List[float]:
    """Remove adjacent near-duplicates from an ordered list of tick positions."""
    clean = sorted(float(v) for v in values if np.isfinite(v))
    result: List[float] = []
    for value in clean:
        if not result or not floats_close(value, result[-1]):
            result.append(value)
    return result


def set_colorbar_ticks_with_clipping_labels(
    cbar,
    vmin: float,
    vmax: float,
    actual_min: float,
    actual_max: float,
    force_min_tick: bool = False,
    force_max_tick: bool = False,
) -> None:
    """Show endpoint ticks and mark clipped continuous colorbar values with ≤ / ≥."""
    if not all(np.isfinite(v) for v in [vmin, vmax, actual_min, actual_max]):
        return
    if vmin >= vmax:
        return

    current_ticks = [float(tick) for tick in cbar.get_ticks() if np.isfinite(tick)]
    ticks = [tick for tick in current_ticks if vmin <= tick <= vmax]

    clips_low = actual_min < vmin and not floats_close(actual_min, vmin)
    clips_high = actual_max > vmax and not floats_close(actual_max, vmax)

    if force_min_tick or clips_low:
        ticks.append(vmin)
    if force_max_tick or clips_high:
        ticks.append(vmax)

    ticks = dedupe_sorted_floats(ticks)
    if not ticks:
        ticks = [vmin, vmax]

    cbar.set_ticks(ticks)
    labels = []
    for tick in ticks:
        label = format_colorbar_tick_value(tick)
        if floats_close(tick, vmin) and clips_low:
            label = "≤" + label
        if floats_close(tick, vmax) and clips_high:
            label = "≥" + label
        labels.append(label)
    cbar.ax.set_yticklabels(labels)


def set_manual_bin_colorbar_ticks_with_clipping_labels(
    cbar,
    boundaries: List[float],
    actual_min: float,
    actual_max: float,
) -> None:
    """Mark clipped manual-bin colorbar boundary labels with ≤ / ≥."""
    if len(boundaries) < 2:
        return
    finite_boundaries = [float(value) for value in boundaries if np.isfinite(value)]
    if len(finite_boundaries) < 2:
        return

    low = finite_boundaries[0]
    high = finite_boundaries[-1]
    clips_low = actual_min < low and not floats_close(actual_min, low)
    clips_high = actual_max > high and not floats_close(actual_max, high)

    cbar.set_ticks(finite_boundaries)
    labels = []
    for idx, value in enumerate(finite_boundaries):
        label = format_colorbar_tick_value(value)
        if idx == 0 and clips_low:
            label = "≤" + label
        if idx == len(finite_boundaries) - 1 and clips_high:
            label = "≥" + label
        labels.append(label)
    cbar.ax.set_yticklabels(labels)


def decimal_places_for_tick_spacing(spacing: float, max_decimals: int = 6) -> int:
    """Return a sensible decimal count that matches nearby automatic ticks."""
    try:
        spacing = abs(float(spacing))
    except Exception:
        return 3
    if not np.isfinite(spacing) or spacing <= 0:
        return 3
    for decimals in range(max_decimals + 1):
        rounded = round(spacing, decimals)
        if abs(rounded - spacing) <= max(abs(spacing), 1.0) * 1e-8:
            return decimals
    return max_decimals


def format_endpoint_number_like_ticks(value: float, typical_spacing: float, endpoint: str) -> str:
    """Round automatic colorbar endpoints outward so labels match nearby ticks.

    For example, if the automatic ticks are spaced by 0.2 and the processed
    maximum is 1.78378, the displayed endpoint label becomes 1.8 instead of
    1.78378. Manual user-entered endpoints are kept exact elsewhere.
    """
    value = float(value)
    if not np.isfinite(value):
        return format_plot_number(value)

    decimals = decimal_places_for_tick_spacing(typical_spacing)
    factor = 10.0**decimals
    tolerance = max(abs(value), 1.0) * 1e-10

    if endpoint == "upper":
        rounded = np.ceil((value - tolerance) * factor) / factor
    elif endpoint == "lower":
        rounded = np.floor((value + tolerance) * factor) / factor
    else:
        rounded = round(value, decimals)

    if factor > 0 and abs(rounded) < 0.5 / factor:
        rounded = 0.0
    return format_plot_number(rounded)


def build_endpoint_aware_tick_labels(
    current_ticks: List[float],
    lower_value: float,
    upper_value: float,
    include_lower: bool = True,
    include_upper: bool = True,
    lower_label: Optional[str] = None,
    upper_label: Optional[str] = None,
    round_lower_to_tick_spacing: bool = False,
    round_upper_to_tick_spacing: bool = False,
) -> Tuple[List[float], List[str]]:
    """Add endpoint ticks, but remove automatic ticks that are visually too close."""
    try:
        lower_value = float(lower_value)
        upper_value = float(upper_value)
    except Exception:
        return [], []

    if not np.isfinite(lower_value) or not np.isfinite(upper_value) or lower_value >= upper_value:
        return [], []

    span = upper_value - lower_value
    tolerance = max(abs(span), 1.0) * 1e-9

    in_range_ticks = [
        float(tick)
        for tick in current_ticks
        if np.isfinite(tick) and lower_value <= float(tick) <= upper_value
    ]
    automatic_ticks = dedupe_sorted_floats(in_range_ticks)

    tick_pool = list(automatic_ticks)
    if include_lower:
        tick_pool.append(lower_value)
    if include_upper:
        tick_pool.append(upper_value)
    tick_pool = dedupe_sorted_floats(tick_pool)

    automatic_diffs = [
        automatic_ticks[i + 1] - automatic_ticks[i]
        for i in range(len(automatic_ticks) - 1)
        if automatic_ticks[i + 1] - automatic_ticks[i] > tolerance
    ]
    if automatic_diffs:
        typical_spacing = float(np.median(automatic_diffs))
    else:
        typical_spacing = span / max(4.0, float(max(len(tick_pool) - 1, 1)))

    # A little over one third of a normal tick step removes redundant labels
    # near a non-round endpoint, e.g. it keeps ≥3.1 and drops the nearby 3.
    endpoint_clearance = max(typical_spacing * 0.36, span * 0.012, tolerance * 10.0)

    cleaned_ticks: List[float] = []
    for tick in tick_pool:
        is_lower_endpoint = include_lower and abs(tick - lower_value) <= tolerance
        is_upper_endpoint = include_upper and abs(tick - upper_value) <= tolerance
        if not is_lower_endpoint and not is_upper_endpoint:
            if include_lower and tick - lower_value < endpoint_clearance:
                continue
            if include_upper and upper_value - tick < endpoint_clearance:
                continue
        cleaned_ticks.append(tick)

    if include_lower and not any(abs(tick - lower_value) <= tolerance for tick in cleaned_ticks):
        cleaned_ticks.append(lower_value)
    if include_upper and not any(abs(tick - upper_value) <= tolerance for tick in cleaned_ticks):
        cleaned_ticks.append(upper_value)
    cleaned_ticks = dedupe_sorted_floats(cleaned_ticks)

    labels: List[str] = []
    for tick in cleaned_ticks:
        if include_lower and abs(tick - lower_value) <= tolerance:
            if lower_label is not None:
                labels.append(lower_label)
            elif round_lower_to_tick_spacing:
                labels.append(
                    format_endpoint_number_like_ticks(lower_value, typical_spacing, "lower")
                )
            else:
                labels.append(format_plot_number(lower_value))
        elif include_upper and abs(tick - upper_value) <= tolerance:
            if upper_label is not None:
                labels.append(upper_label)
            elif round_upper_to_tick_spacing:
                labels.append(
                    format_endpoint_number_like_ticks(upper_value, typical_spacing, "upper")
                )
            else:
                labels.append(format_plot_number(upper_value))
        else:
            labels.append(format_plot_number(tick))

    return cleaned_ticks, labels


def set_colorbar_clipping_endpoint_labels(
    cbar,
    lower_value: float,
    upper_value: float,
    show_lower_as_clipped: bool = False,
    show_upper_as_clipped: bool = False,
    round_unclipped_lower: bool = False,
    round_unclipped_upper: bool = False,
) -> None:
    """Ensure colorbar end ticks are present without clutter near the endpoints."""
    lower_label = f"≤{format_plot_number(lower_value)}" if show_lower_as_clipped else None
    upper_label = f"≥{format_plot_number(upper_value)}" if show_upper_as_clipped else None

    try:
        current_ticks = list(cbar.get_ticks())
    except Exception:
        current_ticks = []

    ticks, labels = build_endpoint_aware_tick_labels(
        current_ticks,
        lower_value,
        upper_value,
        include_lower=True,
        include_upper=True,
        lower_label=lower_label,
        upper_label=upper_label,
        round_lower_to_tick_spacing=round_unclipped_lower and not show_lower_as_clipped,
        round_upper_to_tick_spacing=round_unclipped_upper and not show_upper_as_clipped,
    )
    if not ticks:
        return

    try:
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(labels)
        cbar.ax.tick_params(axis="y", pad=2)
    except Exception:
        pass


def set_y_axis_endpoint_labels_for_manual_limits(ax, min_text: str, max_text: str) -> None:
    """Show manual y-axis endpoints and mark clipped curves with ≤ / ≥."""
    include_lower = str(min_text).strip() != ""
    include_upper = str(max_text).strip() != ""
    if not include_lower and not include_upper:
        return

    lower_value, upper_value = ax.get_ylim()
    if lower_value >= upper_value:
        lower_value, upper_value = upper_value, lower_value

    finite_values = []
    for line in ax.lines:
        try:
            values = np.asarray(line.get_ydata(), dtype=float)
        except Exception:
            continue
        finite = values[np.isfinite(values)]
        if finite.size:
            finite_values.append(finite)

    if finite_values:
        all_values = np.concatenate(finite_values)
        actual_min = float(np.min(all_values))
        actual_max = float(np.max(all_values))
    else:
        actual_min = lower_value
        actual_max = upper_value

    lower_clipped = actual_min < lower_value and not floats_close(actual_min, lower_value)
    upper_clipped = actual_max > upper_value and not floats_close(actual_max, upper_value)
    lower_label = (
        f"≤{format_plot_number(lower_value)}" if lower_clipped else format_plot_number(lower_value)
    )
    upper_label = (
        f"≥{format_plot_number(upper_value)}" if upper_clipped else format_plot_number(upper_value)
    )

    ticks, labels = build_endpoint_aware_tick_labels(
        list(ax.get_yticks()),
        lower_value,
        upper_value,
        include_lower=include_lower,
        include_upper=include_upper,
        lower_label=lower_label,
        upper_label=upper_label,
    )
    if not ticks:
        return

    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", pad=2)
