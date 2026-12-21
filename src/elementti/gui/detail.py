"""Manage the map viewport and the regions included in a detail view."""

import numpy as np
from matplotlib import patheffects
from PySide6.QtCore import Qt

from elementti.geometry import unique_area_region_name
from elementti.legends import fit_area_chart_legend


class DetailView:
    """Coordinate the enlarged area map, region selection and chart."""

    def map_axes_for_event(self, event):
        """Identify the map axes receiving the mouse event."""
        if event.inaxes is self.map_ax:
            return self.map_ax
        if self.state.area_analysis_settings.detail_enabled and event.inaxes is self.detail_map_ax:
            return self.detail_map_ax
        return None

    def active_map_navigation(self):
        """Determine whether a navigation tool is active on a map."""
        return (
            self.detail_navigation
            if self.detail_map_ax is not None and self._interaction_ax is self.detail_map_ax
            else self.navigation
        )

    def valid_detail_bounds(self):
        """Check that the current detail bounds describe a usable window."""
        shape = self.base_shape()
        if shape is None:
            return None
        aa = self.state.area_analysis_settings
        bounds = aa.detail_bounds
        if len(bounds) != 4:
            rows, cols = shape
            bounds = [cols * 0.25 - 0.5, cols * 0.75 - 0.5, rows * 0.25 - 0.5, rows * 0.75 - 0.5]
        aa.detail_bounds = self.wizard().engine.bounded_map_view(bounds, shape)
        return aa.detail_bounds

    def on_detail_toggled(self, checked):
        """Show or hide the enlarged view."""
        if self._updating_controls:
            return
        self.cancel_area_interaction()
        self._detail_drag = None
        self.state.area_analysis_settings.detail_enabled = bool(checked)
        if checked:
            self.valid_detail_bounds()
            self.fit_area_view()
        else:
            self.detail_box_button.setChecked(False)
            if self.detail_navigation.mode:
                self.detail_navigation.pan() if str(
                    self.detail_navigation.mode
                ) == "pan/zoom" else self.detail_navigation.zoom()
            self._detail_timer.stop()
            self._detail_nav_timer.stop()
        self.navigation.update()
        self.draw_combined_preview()
        self.status_label.setText(
            "Detail view opened below. Set or drag the overview box; draw regions in either map."
            if checked
            else "Detail view closed. Fit map restores the overview."
        )

    def on_detail_box_mode(self, checked):
        """Switch the map into detail selection mode."""
        if self._updating_controls or self._mode_switching:
            return
        self._mode_switching = True
        try:
            self.cancel_area_interaction()
            self._detail_drag = None
            if checked:
                if not self.detail_view_checkbox.isChecked():
                    self.detail_view_checkbox.setChecked(True)
                self.edit_checkbox.setChecked(False)
                self.stop_area_navigation()
        finally:
            self._mode_switching = False
        self.clear_region_hover()
        self.draw_detail_window()
        self.update_drawing_buttons()
        self.status_label.setText(
            "Drag a new box on the overview, drag inside it to move it, or drag a corner to resize. Click Draw to draw regions."
            if checked
            else self.drawing_hint()
        )

    def reset_detail_view(self):
        """Restore the detail view to its initial extent."""
        shape = self.base_shape()
        if shape is None:
            return
        rows, cols = shape
        self.state.area_analysis_settings.detail_bounds = [-0.5, cols - 0.5, -0.5, rows - 0.5]
        self.refresh_detail_views()

    def on_detail_region_mode(self, text):
        """Change how regions are chosen for the detail chart."""
        if self._updating_controls:
            return
        aa = self.state.area_analysis_settings
        if (
            text == "Checked regions"
            and not aa.detail_region_ids
            and self._detail_result is not None
        ):
            aa.detail_region_ids = [r["region_id"] for r in self._detail_result["regions"]]
        self.state.area_analysis_settings.detail_region_mode = text
        self.draw_detail_panel()

    def on_detail_region_check(self, item):
        """Update the manually selected region identifiers."""
        aa = self.state.area_analysis_settings
        if aa.detail_region_mode != "Checked regions":
            aa.detail_region_ids = (
                [r["region_id"] for r in self._detail_result["regions"]]
                if self._detail_result
                else []
            )
        region = self.state.area_analysis_settings.regions[item.row()]
        ids = set(aa.detail_region_ids)
        if item.checkState() == Qt.Checked:
            ids.add(region.region_id)
        else:
            ids.discard(region.region_id)
        aa.detail_region_ids = sorted(ids)
        aa.detail_region_mode = "Checked regions"
        self.detail_region_combo.blockSignals(True)
        self.detail_region_combo.setCurrentText("Checked regions")
        self.detail_region_combo.blockSignals(False)

    def draw_detail_window(self):
        """Draw the current detail bounds on the full map."""
        for artist in self._detail_window_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        self._detail_window_artists = []
        aa = self.state.area_analysis_settings
        if not aa.detail_enabled or self.map_ax is None:
            return
        bounds = self.valid_detail_bounds()
        if bounds is None:
            return
        x0, x1, y0, y1 = bounds
        outline = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
        self._detail_window_artists.extend(
            self.map_ax.plot(
                outline[:, 0],
                outline[:, 1],
                color="white",
                linestyle="--",
                linewidth=1.5,
                zorder=70,
                scalex=False,
                scaley=False,
                path_effects=[patheffects.withStroke(linewidth=3.2, foreground="black")],
            )
        )
        self._detail_window_artists.append(
            self.map_ax.text(
                x0,
                y0,
                "Detail view",
                color="white",
                fontsize=8,
                va="bottom",
                bbox=dict(facecolor="black", alpha=0.8, edgecolor="none", pad=2),
                zorder=72,
                clip_on=True,
            )
        )
        if self.detail_box_button.isChecked():
            self._detail_window_artists.extend(
                self.map_ax.plot(
                    outline[:4, 0],
                    outline[:4, 1],
                    linestyle="none",
                    marker="s",
                    markersize=5,
                    markerfacecolor="white",
                    markeredgecolor="black",
                    zorder=73,
                    scalex=False,
                    scaley=False,
                )
            )

    def detail_box_press(self, event):
        """Start drawing the detail rectangle."""
        point = np.array([event.xdata, event.ydata], dtype=float)
        bounds = self.valid_detail_bounds()
        x0, x1, y0, y1 = bounds
        corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        distance = np.linalg.norm(
            self.map_ax.transData.transform(corners) - [event.x, event.y], axis=1
        )
        handle = int(distance.argmin()) if distance.min() <= 10 else None
        kind = (
            "corner"
            if handle is not None
            else "move"
            if x0 <= point[0] <= x1 and y0 <= point[1] <= y1
            else "new"
        )
        self._detail_drag = dict(kind=kind, handle=handle, start=point, bounds=list(bounds))

    def detail_box_move(self, event):
        """Show the tentative opposite corner of the rectangle."""
        drag = self._detail_drag
        if drag is None:
            return
        point = self.map_ax.transData.inverted().transform((event.x, event.y))
        rows, cols = self.base_shape()
        point = np.clip(point, [-0.5, -0.5], [cols - 0.5, rows - 0.5])
        x0, x1, y0, y1 = drag["bounds"]
        if drag["kind"] == "move":
            delta = point - drag["start"]
            delta = np.clip(delta, [-0.5 - x0, -0.5 - y0], [cols - 0.5 - x1, rows - 0.5 - y1])
            bounds = [x0 + delta[0], x1 + delta[0], y0 + delta[1], y1 + delta[1]]
        elif drag["kind"] == "corner":
            opposite = np.array([[x1, y1], [x0, y1], [x0, y0], [x1, y0]])[drag["handle"]]
            bounds = [
                min(point[0], opposite[0]),
                max(point[0], opposite[0]),
                min(point[1], opposite[1]),
                max(point[1], opposite[1]),
            ]
        else:
            start = drag["start"]
            bounds = [
                min(point[0], start[0]),
                max(point[0], start[0]),
                min(point[1], start[1]),
                max(point[1], start[1]),
            ]
        self.state.area_analysis_settings.detail_bounds = self.wizard().engine.bounded_map_view(
            bounds, (rows, cols)
        )
        self.draw_detail_window()
        self.combined_canvas.draw_idle()
        self._detail_timer.start(45)

    def detail_box_release(self, event):
        """Commit the new detail bounds."""
        self.detail_box_move(event)
        self._detail_drag = None
        self._detail_timer.stop()
        self.refresh_detail_views()

    def refresh_detail_views(self):
        """Refresh the enlarged view and its chart."""
        self.draw_detail_window()
        self.draw_detail_panel()
        self.combined_canvas.draw_idle()

    def draw_detail_panel(self):
        """Draw the selected view and comparison on the detail axes."""
        self.clear_region_hover()
        self.update_interaction_feedback()
        aa = self.state.area_analysis_settings
        enabled = bool(aa.detail_enabled and self.base_shape() is not None)
        self.detail_panel.setVisible(enabled)
        for widget in (self.detail_box_button, self.detail_reset_button, self.detail_close_button):
            widget.setEnabled(enabled)
        self.map_ax.set_navigate(not enabled) if self.map_ax is not None else None
        if not enabled:
            self._detail_result = None
            return
        bounds = self.valid_detail_bounds()
        engine = self.wizard().engine
        fig = self.detail_figure
        self._detail_limits_guard = True
        if self.detail_map_ax is not None and self.detail_map_ax in fig.axes:
            for axis in list(fig.axes):
                if axis is not self.detail_map_ax:
                    axis.remove()
            self.detail_map_ax.clear()
        else:
            self.detail_map_ax = fig.add_axes([0.11, 0.21, 0.43, 0.67])
        self.detail_map_ax.set_position([0.11, 0.21, 0.43, 0.67])
        chart = fig.add_axes([0.665, 0.21, 0.24, 0.67])
        self.detail_chart_ax = chart
        colorbar = fig.add_axes([0.085, 0.21, 0.012, 0.67])
        try:
            engine.plot_area_analysis_map_axis(
                self.detail_map_ax,
                colorbar,
                self.output_arrays_cache,
                self.raw_arrays_cache,
                selected_index=self.selected_region_index(),
                pixel_size_um=self.base_pixel_size_um(),
                view_bounds=bounds,
            )
            self.detail_map_ax.set_xlim(bounds[:2])
            self.detail_map_ax.set_ylim(bounds[3], bounds[2])
            self.detail_map_ax.set_title("Enlarged detail", fontsize=10)
        except Exception as exc:
            self.detail_map_ax.text(
                0.5,
                0.5,
                str(exc),
                ha="center",
                va="center",
                transform=self.detail_map_ax.transAxes,
                wrap=True,
            )
        self._detail_result = None
        if self._last_result is not None:
            try:
                self._detail_result = engine.detail_area_result(self._last_result)
                engine.plot_area_analysis_axis(chart, self._detail_result)
            except ValueError as exc:
                chart.text(
                    0.5,
                    0.5,
                    str(exc),
                    ha="center",
                    va="center",
                    transform=chart.transAxes,
                    wrap=True,
                )
        else:
            chart.text(
                0.5,
                0.5,
                self._result_message or "Draw a region in the detail map",
                ha="center",
                va="center",
                transform=chart.transAxes,
                wrap=True,
            )
            chart.set_axis_off()
        fig.canvas.draw()
        map_position = self.detail_map_ax.get_position()
        colorbar.set_position(
            [map_position.x0 - 0.025, map_position.y0, 0.012, map_position.height]
        )
        chart_position = chart.get_position()
        chart.set_position(
            [chart_position.x0, map_position.y0, chart_position.width, map_position.height]
        )
        right = getattr(chart, "_elementti_right_axis", None)
        if right is not None:
            right.set_position(chart.get_position())
        fit_area_chart_legend(chart)
        count = len(self._detail_result["regions"]) if self._detail_result else 0
        self.detail_status.setText(
            f"{count} regions in this chart. Values use complete regions, including parts outside this view. "
            "Zooming alone does not change composition. Use ‘Analyse this zoom area’ to create a new region."
        )
        ready = bool(
            count
            and self._drawing is None
            and self._edit_drag is None
            and self._detail_drag is None
        )
        self.detail_csv_button.setEnabled(ready)
        self.detail_chart_image_button.setEnabled(ready)
        self.detail_excel_button.setEnabled(ready)
        self.detail_regions_csv_button.setEnabled(bool(aa.regions) and self._detail_drag is None)
        self.detail_map_image_button.setEnabled(self._detail_drag is None)
        self.detail_analyse_button.setEnabled(self._detail_drag is None)
        if self.detail_navigation._nav_stack() is None:
            self.detail_navigation.push_current()
        self.detail_map_ax.callbacks.connect("xlim_changed", self.on_detail_map_limits)
        self.detail_map_ax.callbacks.connect("ylim_changed", self.on_detail_map_limits)
        self._detail_limits_guard = False
        self.refresh_preview_artists()

    def on_detail_navigation_release(self, event):
        """Update the view after panning or zooming."""
        if not self.detail_navigation.mode or self.detail_map_ax is None:
            return
        self.sync_detail_navigation()

    def sync_detail_navigation(self):
        """Keep detail navigation and the full map in sync."""
        if not self.state.area_analysis_settings.detail_enabled or self.detail_map_ax is None:
            return
        bounds = list(self.detail_map_ax.get_xlim()) + sorted(self.detail_map_ax.get_ylim())
        bounds = self.wizard().engine.bounded_map_view(bounds, self.base_shape())
        if np.allclose(bounds, self.state.area_analysis_settings.detail_bounds):
            return
        self.state.area_analysis_settings.detail_bounds = bounds
        self.refresh_detail_views()

    def on_detail_map_limits(self, *_):
        """Handle changes to the limits of the enlarged axes."""
        if self._detail_limits_guard or self.detail_map_ax is None:
            return
        self._detail_nav_timer.start(45)

    def analyse_detail_area(self):
        """Recalculate the comparison for the selected complete regions."""
        bounds = self.valid_detail_bounds()
        if bounds is None:
            return
        rows, cols = self.base_shape()
        x0, x1, y0, y1 = bounds
        before = len(self.state.area_analysis_settings.regions)
        self.finish_region(
            "Rectangle", [[max(0, x0), max(0, y0)], [min(cols - 1, x1), min(rows - 1, y1)]]
        )
        regions = self.state.area_analysis_settings.regions
        if len(regions) > before:
            region = regions[-1]
            region.name = unique_area_region_name([r.name for r in regions[:-1]], "Detail area")
            if region.region_id not in self.state.area_analysis_settings.detail_region_ids:
                self.state.area_analysis_settings.detail_region_ids.append(region.region_id)
            self.redraw_all(select_row=len(regions) - 1)
