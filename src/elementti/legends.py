"""Fit chart legends to the available space."""

from typing import List, Optional

import numpy as np


def _visible_entries(handles, labels):
    return [
        (handle, label)
        for handle, label in zip(handles, labels)
        if label and not str(label).startswith("_")
    ]


def apply_inside_top_legend_with_headroom(
    ax,
    max_columns: int = 4,
    legend_handles: Optional[List[object]] = None,
    legend_labels: Optional[List[str]] = None,
    place_legend: bool = True,
    extra_axes: Optional[List[object]] = None,
    skip_headroom_axes: Optional[List[object]] = None,
) -> None:
    """Place a compact inside legend and reserve visual headroom above line-profile data.

    For dual-y-axis line profiles, pass the secondary axis in extra_axes. The
    legend combines curves from all axes, while headroom is applied separately
    to each axis unless it has manual y-limits.
    """
    axes = [ax] + [axis for axis in (extra_axes or []) if axis is not None]

    if legend_handles is None or legend_labels is None:
        handles = []
        labels = []
        for axis in axes:
            axis_handles, axis_labels = axis.get_legend_handles_labels()
            handles.extend(axis_handles)
            labels.extend(axis_labels)
    else:
        handles, labels = list(legend_handles), list(legend_labels)

    clean_pairs = _visible_entries(handles, labels)

    n_legend_items = len(clean_pairs)
    ncol = max(1, min(n_legend_items if n_legend_items else 1, max_columns))
    legend_rows = int(np.ceil(n_legend_items / ncol)) if n_legend_items else 1
    skip_ids = {id(axis) for axis in (skip_headroom_axes or []) if axis is not None}

    def apply_headroom(target_ax) -> None:
        if id(target_ax) in skip_ids:
            return

        finite_values = []
        for line in target_ax.lines:
            try:
                y_values = np.asarray(line.get_ydata(), dtype=float)
            except Exception:
                continue
            finite = y_values[np.isfinite(y_values)]
            if finite.size:
                finite_values.append(finite)

        if not finite_values:
            return

        all_values = np.concatenate(finite_values)
        data_min = float(np.min(all_values))
        data_max = float(np.max(all_values))
        old_bottom, _old_top = target_ax.get_ylim()
        data_span = data_max - data_min
        if not np.isfinite(data_span) or data_span <= 0:
            data_span = max(abs(data_max), 1.0)

        # Use only enough extra headroom to fit the legend inside the axes.
        # Tick labels are not removed above the data maximum; this keeps the
        # full visible y-axis scale readable.
        headroom_fraction = min(0.20, 0.105 + 0.045 * max(0, legend_rows - 1))
        headroom = max(data_span * headroom_fraction, abs(data_max) * 0.012, 1e-9)
        new_top = data_max + headroom

        new_bottom = (
            old_bottom
            if np.isfinite(old_bottom) and old_bottom < new_top
            else data_min - 0.05 * data_span
        )
        target_ax.set_ylim(new_bottom, new_top)

    for axis in axes:
        apply_headroom(axis)

    if not place_legend or not clean_pairs:
        return

    _inside_legend(ax, clean_pairs, ncol)


def _inside_legend(ax, clean_pairs, ncol):
    handles, labels = zip(*clean_pairs)
    legend = ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.015, 0.985),
        ncol=ncol,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="none",
        borderaxespad=0.0,
        fontsize="small",
        handlelength=1.6,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    _style_legend(legend)


def _style_legend(legend):
    try:
        legend._legend_box.align = "left"
    except Exception:
        pass
    try:
        legend.set_zorder(10000)
    except Exception:
        pass


def add_inside_top_legend_only(ax, handles, labels, max_columns: int = 4) -> None:
    """Place the visible legend entries inside the upper edge of the chart."""
    clean_pairs = _visible_entries(handles, labels)
    if clean_pairs:
        _inside_legend(ax, clean_pairs, max(1, min(len(clean_pairs), max_columns)))
        pass


def fit_area_chart_legend(ax) -> None:
    """Place the legend of an area-analysis chart inside the plot, above the bars.

    The legend is measured as it will be drawn: it gets fewer columns when it is wider than the plot,
    and the y-axis gets just enough headroom for the bars to stay below it. Call it again after the
    size of the axes has changed.
    """
    info = getattr(ax, "_elementti_area_legend", None)
    if not info:
        return
    legend_axis = info["legend_axis"]
    handles, labels = info["handles"], info["labels"]
    try:
        renderer = ax.figure.canvas.get_renderer()
        axes_box = ax.get_window_extent(renderer)
    except Exception:
        renderer, axes_box = None, None

    old_legend = legend_axis.get_legend()
    if old_legend is not None:
        old_legend.remove()

    if info.get("outside"):
        right_axis = info.get("right_axis")
        anchor_x = 1.03
        if right_axis is not None:
            anchor_x = 1.22
            try:  # just beyond the numbers and the label of the right y-axis
                axis_box = right_axis.yaxis.get_tightbbox(renderer)
                anchor_x = max(1.03, (axis_box.x1 - axes_box.x0) / axes_box.width + 0.04)
            except Exception:
                pass
        legend = legend_axis.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(anchor_x, 1.0),
            ncol=1,
            frameon=True,
            framealpha=0.92,
            facecolor="white",
            edgecolor="none",
            borderaxespad=0.0,
            fontsize=info.get("fontsize", "small"),
            handlelength=1.4,
            handletextpad=0.5,
            labelspacing=0.45,
        )
        try:
            legend._legend_box.align = "left"
            legend.set_zorder(10000)
        except Exception:
            pass
        return

    legend, legend_box = None, None
    for columns in range(max(1, min(len(handles), 3)), 0, -1):
        legend = legend_axis.legend(
            handles,
            labels,
            loc="upper center",
            ncol=columns,
            frameon=True,
            framealpha=0.92,
            facecolor="white",
            edgecolor="none",
            fontsize=info.get("fontsize", "small"),
            handlelength=1.4,
            handletextpad=0.5,
            columnspacing=1.0,
            borderaxespad=0.3,
        )
        if renderer is None:
            break
        try:
            legend_box = legend.get_window_extent(renderer)
        except Exception:
            legend_box = None
            break
        if columns == 1 or legend_box.width <= 0.96 * axes_box.width:
            break
        legend.remove()
    try:
        legend.set_zorder(10000)
    except Exception:
        pass

    if legend_box is not None and axes_box is not None and axes_box.height > 0:
        legend_fraction = min(0.62, legend_box.height / axes_box.height + 0.06)
    else:
        rows = int(np.ceil(len(handles) / max(1, min(len(handles), 3))))
        legend_fraction = min(0.62, 0.10 + 0.10 * rows)
    for axis_obj, bottom, top in info["value_ranges"]:
        span = top - bottom
        if span <= 0:
            continue
        axis_obj.set_ylim(
            bottom - (0.06 * span if bottom < 0 else 0.0), bottom + span / (1.0 - legend_fraction)
        )


def add_outside_right_legend(ax, handles, labels, right_axis_present: bool = False) -> None:
    """Place the visible entries to the right of the chart."""
    clean_pairs = _visible_entries(handles, labels)
    if not clean_pairs:
        return

    handles, labels = zip(*clean_pairs)
    # A right y-axis needs extra room for its tick labels and axis title.
    anchor_x = 1.22 if right_axis_present else 1.03
    legend = ax.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(anchor_x, 1.0),
        ncol=1,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="none",
        borderaxespad=0.0,
        fontsize="small",
        handlelength=1.8,
        handletextpad=0.5,
        labelspacing=0.45,
    )
    _style_legend(legend)
