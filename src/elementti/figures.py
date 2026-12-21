"""Render maps, profiles and region comparisons."""

from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import BoundaryNorm, ListedColormap, is_color_like, to_rgba
from mpl_toolkits.axes_grid1 import make_axes_locatable

from elementti.colours import get_continuous_colormap
from elementti.geometry import area_region_is_complete, area_region_outline
from elementti.legends import (
    add_outside_right_legend,
    apply_inside_top_legend_with_headroom,
    fit_area_chart_legend,
)
from elementti.numbers import (
    parse_bins_text,
    parse_color_list,
    parse_float_user_text,
    parse_tick_label_size,
)
from elementti.plotting import DEFAULT_FONT_NAME
from elementti.settings import (
    AreaRegion,
    LineProfileCurveSettings,
    OutputDisplaySettings,
    default_colorbar_label,
    is_grayscale_name,
    normalize_line_profile_legend_position,
)
from elementti.ticks import (
    set_colorbar_clipping_endpoint_labels,
    set_y_axis_endpoint_labels_for_manual_limits,
)


def _right_axis(axis, enabled):
    """Keep the secondary axis available when a combined panel is resized."""
    right = axis.twinx() if enabled else None
    if enabled:
        try:
            right.patch.set_visible(False)
        except Exception:
            pass
    try:
        axis._elementti_right_axis = right
    except Exception:
        pass
    return right


def align_map_chart(figure, map_axis, chart_axis, colour_bar, *, keep_chart_width=False):
    """Match the chart to the map after Matplotlib has applied its aspect ratio."""
    figure.canvas.draw()
    map_box = map_axis.get_position()
    chart_box = chart_axis.get_position()
    colour_bar.set_position([map_box.x0 - 0.022, map_box.y0, 0.012, map_box.height])
    # The interactive area preview retains its own width.
    width = chart_box.width if keep_chart_width else map_box.width
    position = [chart_box.x0, map_box.y0, width, map_box.height]
    chart_axis.set_position(position)
    right = getattr(chart_axis, "_elementti_right_axis", None)
    if right is not None:
        right.set_position(position)


class Figures:
    """Draw and save map, line and area figures."""

    def plot_line_profile_axis(
        self, ax, profile_data: dict, title_override: Optional[str] = None
    ) -> None:
        """Plot sampled curves and separate ratio curves when a second axis is needed."""
        settings = self.state.line_profile_settings
        selected_output_names = profile_data["selected_output_names"]
        distances = np.asarray(
            profile_data.get("distance_axis", profile_data["distance_pixels"]), dtype=float
        )
        values_by_name = profile_data["values_by_name"]
        normalize_mode = profile_data.get("normalize_mode", "Raw values")
        raw_mode = normalize_mode.strip().lower() == "raw values"

        value_names, ratio_names = self.classify_line_profile_outputs(selected_output_names)
        use_right_axis = bool(value_names) and bool(ratio_names)

        left_names, right_names = (
            (value_names, ratio_names) if use_right_axis else (list(selected_output_names), [])
        )
        right_ax = _right_axis(ax, use_right_axis)

        all_handles = []
        all_labels = []

        def plot_curve(target_ax, output_name: str):
            curve_settings = settings.curve_settings.get(output_name, LineProfileCurveSettings())
            color = curve_settings.color.strip()
            line_width_text = curve_settings.line_width.strip()

            try:
                line_width = (
                    parse_float_user_text(line_width_text, "Line width") if line_width_text else 2.0
                )
            except ValueError:
                line_width = 2.0

            plot_kwargs = {"linewidth": line_width, "label": output_name}
            if color and is_color_like(color):
                plot_kwargs["color"] = color

            (line,) = target_ax.plot(distances, values_by_name[output_name], **plot_kwargs)
            all_handles.append(line)
            all_labels.append(output_name)

        for output_name in left_names:
            plot_curve(ax, output_name)
        if right_ax is not None:
            for output_name in right_names:
                plot_curve(right_ax, output_name)

        if settings.x_label_is_custom:
            # The label is used exactly as typed. An empty value means the
            # line-profile x-axis intentionally shows no label at all.
            x_label = settings.x_label
        else:
            x_label = profile_data.get("distance_axis_label", "Distance along line (pixels)")
        ax.set_xlabel(x_label, fontname=DEFAULT_FONT_NAME)

        custom_left_y_label = settings.y_label.strip()
        left_contains_only_ratio_like = (
            bool(ratio_names) and not value_names and set(left_names) == set(ratio_names)
        )
        if custom_left_y_label and custom_left_y_label != "Value":
            left_y_label = custom_left_y_label
        elif not raw_mode:
            if normalize_mode.strip().lower() == "normalize 0-1":
                left_y_label = "Normalized value (0-1)"
            elif normalize_mode.strip().lower() == "normalize by maximum":
                left_y_label = "Value / maximum"
            else:
                left_y_label = "Value"
        elif left_contains_only_ratio_like:
            left_y_label = settings.right_y_label.strip() or "Ratio value"
        else:
            left_y_label = "Value"
        ax.set_ylabel(left_y_label, fontname=DEFAULT_FONT_NAME)

        if right_ax is not None:
            custom_right_y_label = settings.right_y_label.strip()
            if custom_right_y_label and custom_right_y_label != "Ratio value":
                right_y_label = custom_right_y_label
            elif not raw_mode:
                if normalize_mode.strip().lower() == "normalize 0-1":
                    right_y_label = "Normalized ratio (0-1)"
                elif normalize_mode.strip().lower() == "normalize by maximum":
                    right_y_label = "Ratio / maximum"
                else:
                    right_y_label = "Ratio value"
            else:
                right_y_label = "Ratio value"
            right_ax.set_ylabel(right_y_label, fontname=DEFAULT_FONT_NAME)

        plot_title = title_override if title_override is not None else settings.title.strip()
        if plot_title:
            ax.set_title(plot_title, fontname=DEFAULT_FONT_NAME)

        legend_position = normalize_line_profile_legend_position(settings.legend_position)
        legend_axis = right_ax if right_ax is not None else ax
        if legend_position == "Outside right":
            add_outside_right_legend(
                legend_axis,
                all_handles,
                all_labels,
                right_axis_present=right_ax is not None,
            )
        else:
            # Reserve legend headroom on all relevant y-axes, but attach the
            # combined legend to the topmost axis. For dual-y-axis plots this
            # keeps right-axis curves from being drawn over the legend.
            apply_inside_top_legend_with_headroom(
                legend_axis,
                legend_handles=all_handles,
                legend_labels=all_labels,
                place_legend=True,
                extra_axes=[ax] if right_ax is not None else None,
            )

        if left_contains_only_ratio_like:
            self.apply_manual_y_limits(
                ax, settings.right_y_min, settings.right_y_max, "Ratio y-axis"
            )
            set_y_axis_endpoint_labels_for_manual_limits(
                ax, settings.right_y_min, settings.right_y_max
            )
        else:
            self.apply_manual_y_limits(ax, settings.y_min, settings.y_max, "Left y-axis")
            set_y_axis_endpoint_labels_for_manual_limits(ax, settings.y_min, settings.y_max)
        if right_ax is not None:
            self.apply_manual_y_limits(
                right_ax, settings.right_y_min, settings.right_y_max, "Right y-axis"
            )
            set_y_axis_endpoint_labels_for_manual_limits(
                right_ax, settings.right_y_min, settings.right_y_max
            )

        ax.grid(True, alpha=0.25)
        if right_ax is not None:
            right_ax.grid(False)

        tick_size = parse_tick_label_size(settings.tick_label_size)
        if tick_size is not None:
            for axis_obj in [ax, right_ax]:
                if axis_obj is None:
                    continue
                axis_obj.tick_params(axis="both", labelsize=tick_size)
                for tick_label in list(axis_obj.get_xticklabels()) + list(
                    axis_obj.get_yticklabels()
                ):
                    tick_label.set_fontsize(tick_size)

        text_size = parse_tick_label_size(settings.text_label_size)
        if text_size is not None:
            for axis_obj in [ax, right_ax]:
                if axis_obj is None:
                    continue
                axis_obj.xaxis.label.set_fontsize(text_size)
                axis_obj.yaxis.label.set_fontsize(text_size)
                axis_obj.title.set_fontsize(text_size)
                legend = axis_obj.get_legend()
                if legend is not None:
                    for legend_text in legend.get_texts():
                        legend_text.set_fontsize(text_size)

    def plot_output_map_axis(
        self,
        ax,
        array: np.ndarray,
        output_name: str,
        settings: OutputDisplaySettings,
        mask_layers: Optional[List[Tuple[np.ndarray, str]]] = None,
        line_coords: Optional[Tuple[float, float, float, float]] = None,
        show_colorbar: bool = True,
        add_scale_bar: bool = False,
        pixel_size_um: Optional[float] = None,
        colorbar_axis=None,
        colorbar_side_override: Optional[str] = None,
        colorbar_label_override: Optional[str] = None,
        show_line_length_label: bool = False,
    ) -> None:
        """Render the map, display limits and requested overlays on the supplied axes."""
        combined_mask = None

        if mask_layers:
            for idx, (rule_mask, _rule_color) in enumerate(mask_layers, start=1):
                if rule_mask.shape != array.shape:
                    raise ValueError(
                        f"Grayscale mask layer {idx} has shape {rule_mask.shape}, "
                        f"but output '{output_name}' has shape {array.shape}."
                    )
                if combined_mask is None:
                    combined_mask = np.array(rule_mask, copy=True)
                else:
                    combined_mask |= rule_mask

        finite = self.get_visible_finite_values(array, mask=combined_mask)
        if finite.size == 0:
            raise ValueError(f"No visible finite values found for '{output_name}'.")

        actual_min = float(np.min(finite))
        actual_max = float(np.max(finite))
        manual_display_min = settings.display_min.strip() != ""
        manual_display_max = settings.display_max.strip() != ""
        vmin = (
            parse_float_user_text(settings.display_min, "Display minimum")
            if manual_display_min
            else actual_min
        )
        vmax = (
            parse_float_user_text(settings.display_max, "Display maximum")
            if manual_display_max
            else actual_max
        )

        cbar = None
        if settings.mode == "Continuous":
            cmap = get_continuous_colormap(settings.colormap)
            if combined_mask is not None:
                plot_array = np.ma.array(array, mask=combined_mask)
                try:
                    cmap = cmap.copy()
                except Exception:
                    pass
                cmap.set_bad((0, 0, 0, 0))
            else:
                plot_array = array

            im = ax.imshow(plot_array, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            if show_colorbar:
                side_text = colorbar_side_override or settings.colorbar_side
                side = "left" if str(side_text).strip().lower() == "left" else "right"
                if colorbar_axis is not None:
                    cax = colorbar_axis
                else:
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes(side, size="4%", pad=0.05)
                cbar = ax.figure.colorbar(im, cax=cax)
                set_colorbar_clipping_endpoint_labels(
                    cbar,
                    vmin,
                    vmax,
                    show_lower_as_clipped=actual_min < vmin,
                    show_upper_as_clipped=actual_max > vmax,
                    round_unclipped_lower=not manual_display_min,
                    round_unclipped_upper=not manual_display_max,
                )

        elif settings.mode == "Manual bins":
            boundaries = parse_bins_text(settings.bins)
            colors = parse_color_list(settings.bin_colors)

            custom_cmap = ListedColormap(colors)
            if combined_mask is not None:
                plot_array = np.ma.array(array, mask=combined_mask)
                try:
                    custom_cmap = custom_cmap.copy()
                except Exception:
                    pass
                custom_cmap.set_bad((0, 0, 0, 0))
            else:
                plot_array = array

            norm = BoundaryNorm(boundaries, custom_cmap.N, clip=True)
            im = ax.imshow(plot_array, cmap=custom_cmap, norm=norm, interpolation="nearest")
            if show_colorbar:
                side_text = colorbar_side_override or settings.colorbar_side
                side = "left" if str(side_text).strip().lower() == "left" else "right"
                if colorbar_axis is not None:
                    cax = colorbar_axis
                else:
                    divider = make_axes_locatable(ax)
                    cax = divider.append_axes(side, size="4%", pad=0.05)
                cbar = ax.figure.colorbar(im, cax=cax)
                cbar.set_ticks(boundaries)
                if boundaries:
                    set_colorbar_clipping_endpoint_labels(
                        cbar,
                        boundaries[0],
                        boundaries[-1],
                        show_lower_as_clipped=actual_min < boundaries[0],
                        show_upper_as_clipped=actual_max > boundaries[-1],
                    )

        else:
            raise ValueError(f"Unknown mode '{settings.mode}' for '{output_name}'.")

        for rule_mask, rule_color in mask_layers or []:
            overlay = np.zeros(rule_mask.shape + (4,), dtype=float)
            overlay[rule_mask] = to_rgba(rule_color)
            ax.imshow(overlay, interpolation="nearest")

        if line_coords is not None:
            start_x, start_y, end_x, end_y = line_coords
            line_length = float(
                np.hypot(float(end_x) - float(start_x), float(end_y) - float(start_y))
            )
            if line_length > 0:
                ax.annotate(
                    "",
                    xy=(end_x, end_y),
                    xytext=(start_x, start_y),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color="red",
                        linewidth=2.0,
                        mutation_scale=16,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=5,
                )
            ax.scatter([start_x], [start_y], color="red", s=24, zorder=6)
            if show_line_length_label:
                self.draw_line_length_label(ax, line_coords, pixel_size_um, array.shape)

        if add_scale_bar:
            self.draw_scale_bar(ax, array.shape, pixel_size_um)

        if cbar is not None:
            guide_label = (
                (colorbar_label_override or "").strip()
                or settings.colorbar_label.strip()
                or output_name
            )
            cbar.set_label(guide_label, fontname=DEFAULT_FONT_NAME)
            text_size = parse_tick_label_size(settings.text_label_size)
            if text_size is not None:
                cbar.ax.yaxis.label.set_fontsize(text_size)
            tick_size = parse_tick_label_size(settings.tick_label_size)
            for tick in cbar.ax.get_yticklabels():
                tick.set_fontname(DEFAULT_FONT_NAME)
                if tick_size is not None:
                    tick.set_fontsize(tick_size)
            if tick_size is not None:
                cbar.ax.tick_params(axis="y", labelsize=tick_size)
            side_text = colorbar_side_override or settings.colorbar_side
            if str(side_text).strip().lower() == "left":
                cbar.ax.yaxis.set_label_position("left")
                cbar.ax.yaxis.tick_left()

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect("equal")

    def save_line_profile_figure(self, profile_data: dict, save_path: str, dpi: int = 300) -> None:
        """Save the line chart without its background map."""
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=dpi)
        self.plot_line_profile_axis(ax, profile_data)
        if (
            normalize_line_profile_legend_position(self.state.line_profile_settings.legend_position)
            == "Outside right"
        ):
            fig.subplots_adjust(right=0.72)
        else:
            fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)

    def save_line_profile_combined_figure(
        self,
        profile_data: dict,
        output_arrays: Dict[str, np.ndarray],
        raw_arrays: Dict[str, np.ndarray],
        save_path: str,
        dpi: int = 300,
        add_scale_bar: bool = False,
        pixel_size_um: Optional[float] = None,
    ) -> None:
        """Save the marked background map and line chart as one figure."""
        base_output_name = profile_data["base_output_name"]
        if base_output_name not in output_arrays:
            raise ValueError(
                f"Base output '{base_output_name}' is not available for combined line-profile export."
            )
        array = output_arrays[base_output_name]
        display_settings = self.state.display_settings.get(
            base_output_name,
            OutputDisplaySettings(
                mode="Continuous",
                colormap="gray" if is_grayscale_name(base_output_name) else "viridis",
                colorbar_label=default_colorbar_label(base_output_name),
            ),
        )
        mask_layers = self.build_grayscale_mask_layers(raw_arrays, output_name=base_output_name)
        line_coords = (
            profile_data["start_x"],
            profile_data["start_y"],
            profile_data["end_x"],
            profile_data["end_y"],
        )

        fig = plt.figure(figsize=(11, 4.8), dpi=dpi)

        # Keep the map panel and line-profile panel the same physical size.
        # Colorbar/labels live outside the map panel and therefore do not count
        # toward the main panel width/height when the figure is used side by side.
        panel_y = 0.16
        panel_h = 0.68
        panel_w = 0.32
        map_x = 0.12
        profile_x = 0.53
        ax_map = fig.add_axes([map_x, panel_y, panel_w, panel_h])
        ax_profile = fig.add_axes([profile_x, panel_y, panel_w, panel_h])
        cax = fig.add_axes([map_x - 0.026, panel_y, 0.014, panel_h])

        self.plot_output_map_axis(
            ax_map,
            array,
            base_output_name,
            display_settings,
            mask_layers=mask_layers,
            line_coords=line_coords,
            show_colorbar=True,
            add_scale_bar=add_scale_bar,
            pixel_size_um=pixel_size_um,
            colorbar_axis=cax,
            colorbar_side_override="left",
            colorbar_label_override=self.state.line_profile_settings.image_y_label.strip() or None,
            show_line_length_label=True,
        )
        lp_settings = self.state.line_profile_settings
        if lp_settings.image_title.strip():
            ax_map.set_title(lp_settings.image_title.strip(), fontname=DEFAULT_FONT_NAME)
        if lp_settings.image_x_label.strip():
            ax_map.set_xlabel(lp_settings.image_x_label.strip(), fontname=DEFAULT_FONT_NAME)
        lp_text_size = parse_tick_label_size(lp_settings.text_label_size)
        if lp_text_size is not None:
            ax_map.title.set_fontsize(lp_text_size)
            ax_map.xaxis.label.set_fontsize(lp_text_size)
            cax.yaxis.label.set_fontsize(lp_text_size)

        self.plot_line_profile_axis(
            ax_profile,
            profile_data,
            title_override=self.state.line_profile_settings.title.strip(),
        )

        try:
            align_map_chart(fig, ax_map, ax_profile, cax)
        except Exception:
            pass

        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)

    def save_area_map_figure(self, output_arrays, raw_arrays, path, view=None, dpi=300):
        """Save a map with area outlines at the chosen view bounds."""
        fig, ax = plt.subplots(figsize=(7, 5.5))
        try:
            bounds = None if view is None else [*sorted(view[0]), *sorted(view[1])]
            self.plot_area_analysis_map_axis(
                ax, None, output_arrays, raw_arrays, view_bounds=bounds
            )
            if view is not None:
                ax.set_xlim(view[0])
                ax.set_ylim(view[1])
            fig.tight_layout()
            fig.savefig(path, bbox_inches="tight", dpi=dpi)
        finally:
            plt.close(fig)

    def save_detail_map_figure(self, output_arrays, raw_arrays, path, dpi=300):
        """Save the enlarged map within the detail bounds."""
        bounds = self.bounded_map_view(
            self.state.area_analysis_settings.detail_bounds,
            output_arrays[self.state.area_analysis_settings.base_output_name].shape,
        )
        self.save_area_map_figure(
            output_arrays,
            raw_arrays,
            path,
            view=((bounds[0], bounds[1]), (bounds[3], bounds[2])),
            dpi=dpi,
        )

    def draw_area_regions(
        self,
        ax,
        regions: List[AreaRegion],
        array_shape: Tuple[int, int],
        selected_index: Optional[int] = None,
        show_labels: bool = True,
        label_size: Optional[float] = None,
    ) -> None:
        """Draw the outline (and the name) of every region on a map."""
        rows, cols = array_shape
        x_limits, y_limits = ax.get_xlim(), ax.get_ylim()
        for index, region in enumerate(regions):
            outline = area_region_outline(region)
            if len(outline) < 2:
                continue
            vx0, vx1 = sorted(x_limits)
            vy0, vy1 = sorted(y_limits)
            if (
                outline[:, 0].max() < vx0
                or outline[:, 0].min() > vx1
                or outline[:, 1].max() < vy0
                or outline[:, 1].min() > vy1
            ):
                continue
            color = self.resolve_area_region_color(region, index)
            opacity = (
                max(0, min(60, int(self.state.area_analysis_settings.region_fill_opacity))) / 100
            )
            if opacity:
                ax.fill(
                    outline[:, 0],
                    outline[:, 1],
                    facecolor=color,
                    edgecolor="none",
                    alpha=opacity,
                    zorder=19,
                )
            line_width = 2.8 if index == selected_index else 1.8
            ax.plot(
                outline[:, 0],
                outline[:, 1],
                color=color,
                linewidth=line_width,
                solid_joinstyle="round",
                zorder=20,
                scalex=False,
                scaley=False,
                path_effects=[
                    patheffects.withStroke(linewidth=line_width + 1.6, foreground="black")
                ],
            )
            name = region.name.strip()
            if not show_labels or not name:
                continue
            x_low, x_high = float(np.min(outline[:, 0])), float(np.max(outline[:, 0]))
            y_top = float(np.min(outline[:, 1]))
            gap = max(rows * 0.012, 1.5)
            if y_top - gap > rows * 0.07:
                text_y, vertical = y_top - gap, "bottom"
            else:
                text_y, vertical = y_top + gap, "top"
            centre = (x_low + x_high) / 2.0
            if centre < cols * 0.15:
                text_x, horizontal = max(x_low, 0.0), "left"
            elif centre > cols * 0.85:
                text_x, horizontal = min(x_high, cols - 1.0), "right"
            else:
                text_x, horizontal = centre, "center"
            text_x = float(np.clip(text_x, vx0 + 0.03 * (vx1 - vx0), vx1 - 0.03 * (vx1 - vx0)))
            text_y = float(np.clip(text_y, vy0 + 0.03 * (vy1 - vy0), vy1 - 0.03 * (vy1 - vy0)))
            if text_y <= vy0 + 0.04 * (vy1 - vy0):
                vertical = "top"
            ax.text(
                text_x,
                text_y,
                name,
                color="white",
                ha=horizontal,
                va=vertical,
                fontsize=label_size if label_size is not None else 9,
                fontname=DEFAULT_FONT_NAME,
                bbox=dict(facecolor="black", alpha=0.62, edgecolor=color, linewidth=1.0, pad=1.5),
                zorder=30,
                clip_on=True,
            )
        ax.set_xlim(x_limits)
        ax.set_ylim(y_limits)

    def plot_area_analysis_map_axis(
        self,
        ax,
        colorbar_axis,
        output_arrays: Dict[str, np.ndarray],
        raw_arrays: Dict[str, np.ndarray],
        selected_index: Optional[int] = None,
        add_scale_bar: bool = False,
        pixel_size_um: Optional[float] = None,
        view_bounds=None,
    ) -> None:
        """The background map with the outlines of the regions (left panel of the area-analysis figure)."""
        aa = self.state.area_analysis_settings
        base_name = aa.base_output_name
        if base_name not in output_arrays:
            raise ValueError(f"Area-analysis background '{base_name}' is not available.")
        array = output_arrays[base_name]
        self.plot_output_map_axis(
            ax,
            array,
            base_name,
            self.get_base_display_settings(base_name),
            mask_layers=self.build_grayscale_mask_layers(raw_arrays, output_name=base_name),
            line_coords=None,
            show_colorbar=True,
            add_scale_bar=add_scale_bar,
            pixel_size_um=pixel_size_um,
            colorbar_axis=colorbar_axis,
            colorbar_side_override="left",
        )
        if view_bounds is not None:
            ax.set_xlim(view_bounds[:2])
            ax.set_ylim(view_bounds[3], view_bounds[2])
        text_size = parse_tick_label_size(aa.text_label_size)
        self.draw_area_regions(
            ax,
            [region for region in aa.regions if area_region_is_complete(region)],
            array.shape,
            selected_index=selected_index,
            show_labels=aa.show_region_labels,
            label_size=text_size,
        )
        if aa.image_title.strip():
            ax.set_title(aa.image_title.strip(), fontname=DEFAULT_FONT_NAME)
        if text_size is not None:
            ax.title.set_fontsize(text_size)
            if colorbar_axis is not None:
                colorbar_axis.yaxis.label.set_fontsize(text_size)

    def plot_area_analysis_axis(
        self, ax, result: dict, title_override: Optional[str] = None
    ) -> None:
        """Grouped bars: one group for every output, one bar for every region."""
        aa = self.state.area_analysis_settings
        names = list(result["selected_output_names"])
        regions = result["regions"]

        value_names, ratio_names = self.classify_line_profile_outputs(names)
        use_right_axis = bool(value_names) and bool(ratio_names)
        left_names, right_names = (
            (value_names, ratio_names) if use_right_axis else (list(names), [])
        )
        right_ax = _right_axis(ax, use_right_axis)

        ordered_names = left_names + right_names
        position = {name: float(index) for index, name in enumerate(ordered_names)}
        region_count = max(len(regions), 1)
        bar_step = 0.8 / region_count
        show_error_bars = aa.error_bars.strip().lower() == "standard deviation"

        handles, labels = [], []
        top_by_axis = {id(ax): 0.0}
        bottom_by_axis = {id(ax): 0.0}
        if right_ax is not None:
            top_by_axis[id(right_ax)] = 0.0
            bottom_by_axis[id(right_ax)] = 0.0

        for region_index, region in enumerate(regions):
            offset = (region_index - (region_count - 1) / 2.0) * bar_step
            handle = None
            for target_ax, group in ((ax, left_names), (right_ax, right_names)):
                if target_ax is None or not group:
                    continue
                heights, errors = [], []
                for name in group:
                    entry = region["stats"][name]
                    value = entry.get("value")
                    spread = entry.get("value_sd")
                    heights.append(np.nan if value is None else float(value))
                    errors.append(0.0 if (value is None or spread is None) else float(spread))
                bars = target_ax.bar(
                    [position[name] + offset for name in group],
                    heights,
                    width=bar_step * 0.92,
                    color=region["color"],
                    edgecolor="black",
                    linewidth=0.6,
                    yerr=errors if show_error_bars else None,
                    capsize=2 if show_error_bars else 0,
                    error_kw=dict(elinewidth=0.8, ecolor="black"),
                    zorder=3,
                )
                if handle is None:
                    handle = bars
                for height, error in zip(heights, errors):
                    if not np.isfinite(height):
                        continue
                    reach = error if show_error_bars else 0.0
                    top_by_axis[id(target_ax)] = max(top_by_axis[id(target_ax)], height + reach)
                    bottom_by_axis[id(target_ax)] = min(
                        bottom_by_axis[id(target_ax)], height - reach
                    )
            if handle is not None:
                handles.append(handle)
                labels.append(region["name"])

        ax.set_xticks([position[name] for name in ordered_names])
        crowded = len(ordered_names) > 6 or sum(len(name) for name in ordered_names) > 36
        ax.set_xlim(-0.6, max(len(ordered_names), 1) - 0.4)
        if use_right_axis:
            ax.axvline(len(left_names) - 0.5, color="0.5", linestyle="--", linewidth=0.8, zorder=1)

        normalized_names = set(result.get("normalization_names") or [])

        def display_unit(name):
            return "%" if name in normalized_names else result["units"][name]["unit"]

        def automatic_label(group):
            units = {display_unit(n) for n in group}
            if len(units) > 1:
                return "Mean (units below)"
            unit = next(iter(units), "value")
            if unit == "%":
                return "Relative composition of selected elements (%)"
            if unit == "ratio":
                return "Ratio"
            return "Mean (" + unit + ")"

        ax.set_ylabel(aa.y_label.strip() or automatic_label(left_names), fontname=DEFAULT_FONT_NAME)
        if right_ax is not None:
            right_ax.set_ylabel(
                aa.right_y_label.strip() or automatic_label(right_names), fontname=DEFAULT_FONT_NAME
            )
        mixed_left = len({display_unit(n) for n in left_names}) > 1
        mixed_right = len({display_unit(n) for n in right_names}) > 1
        labels_for_ticks = [
            f"{n}\n({display_unit(n)})" if (mixed_left if n in left_names else mixed_right) else n
            for n in ordered_names
        ]
        ax.set_xticklabels(
            labels_for_ticks,
            rotation=30 if crowded else 0,
            ha="right" if crowded else "center",
            fontname=DEFAULT_FONT_NAME,
        )

        plot_title = title_override if title_override is not None else aa.title.strip()
        if plot_title:
            ax.set_title(plot_title, fontname=DEFAULT_FONT_NAME)

        legend_outside = (
            normalize_line_profile_legend_position(aa.legend_position) == "Outside right"
        )
        value_ranges = []
        for axis_obj in (ax, right_ax):
            if axis_obj is None:
                continue
            top = top_by_axis[id(axis_obj)]
            bottom = bottom_by_axis[id(axis_obj)]
            if top <= 0 and bottom >= 0:
                top = 1.0
            value_ranges.append((axis_obj, bottom, top))
            span = top - bottom
            axis_obj.set_ylim(bottom - (0.06 * span if bottom < 0 else 0.0), bottom + span * 1.06)

        if not handles:
            ax.text(
                0.5,
                0.5,
                "No values in the regions",
                ha="center",
                va="center",
                transform=ax.transAxes,
            )

        ax.axhline(0.0, color="black", linewidth=0.8, zorder=2)
        ax.grid(True, axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        if right_ax is not None:
            right_ax.grid(False)

        tick_size = parse_tick_label_size(aa.tick_label_size)
        if tick_size is not None:
            for axis_obj in (ax, right_ax):
                if axis_obj is None:
                    continue
                axis_obj.tick_params(axis="both", labelsize=tick_size)
                for tick_label in list(axis_obj.get_xticklabels()) + list(
                    axis_obj.get_yticklabels()
                ):
                    tick_label.set_fontsize(tick_size)

        text_size = parse_tick_label_size(aa.text_label_size)
        if text_size is not None:
            for axis_obj in (ax, right_ax):
                if axis_obj is None:
                    continue
                axis_obj.xaxis.label.set_fontsize(text_size)
                axis_obj.yaxis.label.set_fontsize(text_size)
                axis_obj.title.set_fontsize(text_size)

        if handles:
            # Inside: above the bars, with just enough headroom. Outside: to the right of the plot,
            # clear of the right y-axis. fit_area_chart_legend measures the chart as it is drawn.
            ax._elementti_area_legend = {
                "legend_axis": right_ax if right_ax is not None else ax,
                "right_axis": right_ax,
                "outside": legend_outside,
                "handles": handles,
                "labels": labels,
                "value_ranges": value_ranges,
                "fontsize": text_size if text_size is not None else "small",
            }
            fit_area_chart_legend(ax)

    def save_area_analysis_figure(self, result: dict, save_path: str, dpi: int = 300) -> None:
        """Save the regional comparison chart."""
        fig, ax = plt.subplots(figsize=(7, 4.5), dpi=dpi)
        self.plot_area_analysis_axis(ax, result)
        if (
            normalize_line_profile_legend_position(
                self.state.area_analysis_settings.legend_position
            )
            == "Outside right"
        ):
            fig.subplots_adjust(right=0.72)
        else:
            fig.tight_layout()
        fit_area_chart_legend(ax)
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)

    def save_area_analysis_combined_figure(
        self,
        result: dict,
        output_arrays: Dict[str, np.ndarray],
        raw_arrays: Dict[str, np.ndarray],
        save_path: str,
        dpi: int = 300,
        add_scale_bar: bool = False,
        pixel_size_um: Optional[float] = None,
        view_bounds=None,
    ) -> None:
        """Two panels of the same size: the map with the regions, and the chart of the region values."""
        fig = plt.figure(figsize=(11, 4.8), dpi=dpi)
        panel_y = 0.16
        panel_h = 0.68
        panel_w = 0.32
        map_x = 0.12
        chart_x = 0.53
        ax_map = fig.add_axes([map_x, panel_y, panel_w, panel_h])
        ax_chart = fig.add_axes([chart_x, panel_y, panel_w, panel_h])
        cax = fig.add_axes([map_x - 0.026, panel_y, 0.014, panel_h])

        self.plot_area_analysis_map_axis(
            ax_map,
            cax,
            output_arrays,
            raw_arrays,
            add_scale_bar=add_scale_bar,
            pixel_size_um=pixel_size_um,
            view_bounds=view_bounds,
        )
        self.plot_area_analysis_axis(ax_chart, result)

        try:
            align_map_chart(fig, ax_map, ax_chart, cax)
            fit_area_chart_legend(ax_chart)
        except Exception:
            pass

        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)

    def save_map_figure(
        self,
        array: np.ndarray,
        output_name: str,
        settings: OutputDisplaySettings,
        save_path: str,
        dpi: int = 300,
        mask_layers: Optional[List[Tuple[np.ndarray, str]]] = None,
        add_scale_bar: bool = False,
        pixel_size_um: Optional[float] = None,
    ) -> None:
        """Write a map figure using the requested display and scale settings."""
        fig, ax = plt.subplots(figsize=(6, 6), dpi=dpi)
        self.plot_output_map_axis(
            ax,
            array,
            output_name,
            settings,
            mask_layers=mask_layers,
            line_coords=None,
            show_colorbar=True,
            add_scale_bar=add_scale_bar,
            pixel_size_um=pixel_size_um,
        )
        fig.tight_layout()
        fig.savefig(save_path, bbox_inches="tight", dpi=dpi)
        plt.close(fig)
