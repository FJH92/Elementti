"""Navigate the region map and undo edits to its outlines."""

import copy
from dataclasses import asdict

import numpy as np
from matplotlib import patheffects
from matplotlib.path import Path as MplPath
from PySide6.QtCore import Qt

from elementti.geometry import (
    area_points_array,
    area_region_is_complete,
    area_region_mask,
    area_region_outline,
    normalize_area_shape,
    square_second_corner,
)
from elementti.settings import AreaRegion


class MapNavigation:
    """Coordinate map navigation, region editing and undo."""

    def stop_area_navigation(self):
        """Leave the active map navigation tool."""
        for toolbar in (self.navigation, self.detail_navigation):
            if str(toolbar.mode) == "pan/zoom":
                toolbar.pan()
            elif toolbar.mode:
                toolbar.zoom()

    def activate_drawing(self, *_):
        """Return to the selected drawing mode."""
        if self._updating_controls or self._mode_switching:
            return
        self._mode_switching = True
        try:
            self.cancel_area_interaction()
            self._detail_drag = None
            self.stop_area_navigation()
            self.edit_checkbox.setChecked(False)
            self.detail_box_button.setChecked(False)
        finally:
            self._mode_switching = False
        self.clear_region_hover()
        self.draw_detail_window()
        self.update_drawing_buttons()
        self.refresh_preview_artists()
        self.status_label.setText(self.drawing_hint())

    def on_area_navigation_changed(self, toolbar):
        """Respond to a change in the active navigation tool."""
        if self._mode_switching:
            return
        self._mode_switching = True
        try:
            if toolbar.mode:
                self.cancel_area_interaction()
                self._detail_drag = None
                self.edit_checkbox.setChecked(False)
                self.detail_box_button.setChecked(False)
                other = self.detail_navigation if toolbar is self.navigation else self.navigation
                if str(other.mode) == "pan/zoom":
                    other.pan()
                elif other.mode:
                    other.zoom()
        finally:
            self._mode_switching = False
        self.clear_region_hover()
        self.draw_detail_window()
        self.update_drawing_buttons()
        self.refresh_preview_artists()
        if toolbar.mode:
            self.status_label.setText(
                "Drag to "
                + ("pan" if str(toolbar.mode) == "pan/zoom" else "zoom")
                + ". Click Draw to draw the selected shape again."
            )
        else:
            self.status_label.setText(self.drawing_hint())

    def update_interaction_feedback(self):
        """Update the instructions and pointer for this interaction."""
        if not hasattr(self, "mode_label"):
            return
        aa = self.state.area_analysis_settings if self.wizard() is not None else None
        detail_open = bool(aa and aa.detail_enabled)
        navigation = next((t for t in (self.navigation, self.detail_navigation) if t.mode), None)
        drawing = (
            navigation is None
            and not self.edit_checkbox.isChecked()
            and not self.detail_box_button.isChecked()
        )
        self.draw_button.setChecked(drawing)
        if navigation is not None:
            mode = "Pan" if str(navigation.mode) == "pan/zoom" else "Zoom"
            mode += " — detail map" if navigation is self.detail_navigation else " — overview"
            label = f"Mode: {mode}. Click Draw to draw regions."
        elif self.detail_box_button.isChecked():
            label = "Mode: Set / move detail box — overview. Click Draw to draw regions."
        elif self.edit_checkbox.isChecked():
            label = "Mode: Edit regions — drag an outline or its white handles."
        else:
            label = f"Mode: Draw {self.shape_combo.currentText()}"
            label += " — either map." if detail_open else " — overview."
        self.mode_label.setText(label)
        if not navigation:
            cursor = Qt.OpenHandCursor if self.edit_checkbox.isChecked() else Qt.CrossCursor
            self.combined_canvas.setCursor(cursor)
            self.detail_canvas.setCursor(cursor)

    def clear_region_hover(self, *_):
        """Remove the highlighted outline from the preview."""
        self._hover_region_id = None
        for artist in self._hover_artists:
            try:
                artist.remove()
            except (ValueError, NotImplementedError):
                pass
        if self._hover_artists:
            self.combined_canvas.draw_idle()
            self.detail_canvas.draw_idle()
        self._hover_artists = []

    def update_region_hover(self, event):
        """Highlight the region under the pointer."""
        axis = self.map_axes_for_event(event)
        if (
            axis is None
            or event.xdata is None
            or event.ydata is None
            or self._drawing is not None
            or self._edit_drag is not None
            or self._detail_drag is not None
            or self.detail_box_button.isChecked()
            or self.navigation.mode
            or self.detail_navigation.mode
        ):
            self.clear_region_hover()
            return
        regions = self.state.area_analysis_settings.regions
        found = None
        for region in reversed(regions):
            outline = area_region_outline(region)
            if len(outline) < 3:
                continue
            # Test the outline first so thin regions remain easy to find.
            screen = axis.transData.transform(outline)
            a, b = screen[:-1], screen[1:]
            vector = b - a
            fraction = np.clip(
                np.sum(([event.x, event.y] - a) * vector, axis=1)
                / np.maximum(np.sum(vector * vector, axis=1), 1e-12),
                0,
                1,
            )
            near = (
                np.min(np.linalg.norm(a + fraction[:, None] * vector - [event.x, event.y], axis=1))
                <= 7
            )
            if near or MplPath(outline).contains_point((event.xdata, event.ydata)):
                found = region
                break
        if found is None:
            self.clear_region_hover()
            return
        if found.region_id == self._hover_region_id:
            return
        self.clear_region_hover()
        self._hover_region_id = found.region_id
        outline = area_region_outline(found)
        axes = [self.map_ax] + (
            [self.detail_map_ax] if self.state.area_analysis_settings.detail_enabled else []
        )
        for target in axes:
            if target is None:
                continue
            self._hover_artists.extend(
                target.plot(
                    outline[:, 0],
                    outline[:, 1],
                    color=found.color,
                    linewidth=3.5,
                    solid_joinstyle="round",
                    zorder=43,
                    scalex=False,
                    scaley=False,
                    path_effects=[patheffects.withStroke(linewidth=5.1, foreground="black")],
                )
            )
            target.figure.canvas.draw_idle()

    def remember_area_edit(self, before):
        """Record an edit for the undo action."""
        current = dict(
            regions=[asdict(r) for r in self.state.area_analysis_settings.regions],
            grid_signature=self.state.area_analysis_settings.grid_signature,
        )
        if before != current:
            self._undo_history.append(copy.deepcopy(before))
            self._undo_history = self._undo_history[-30:]
        self.undo_button.setEnabled(bool(self._undo_history))

    def area_edit_snapshot(self):
        """Copy the region state needed to reverse an edit."""
        aa = self.state.area_analysis_settings
        return copy.deepcopy(
            dict(regions=[asdict(r) for r in aa.regions], grid_signature=aa.grid_signature)
        )

    def undo_area_edit(self):
        """Restore the preceding region state."""
        if not self._undo_history:
            return
        old = self._undo_history.pop()
        aa = self.state.area_analysis_settings
        aa.regions = [AreaRegion(**r) for r in old["regions"]]
        aa.grid_signature = old["grid_signature"]
        self._drawing = None
        self._edit_drag = None
        self.redraw_all(select_row=-1)
        self.undo_button.setEnabled(bool(self._undo_history))
        self.status_label.setText("Last region change undone.")

    def adopt_area_grid(self):
        """Use the current grid for the reviewed region outlines."""
        aa = self.state.area_analysis_settings
        try:
            signature, _ = self.wizard().engine.area_grid_info(
                self.output_arrays_cache, self.raw_arrays_cache, check_saved=False
            )
        except ValueError as exc:
            self.status_label.setText(str(exc))
            return
        before = self.area_edit_snapshot()
        aa.grid_signature = signature
        self.remember_area_edit(before)
        self._map_view = None
        self.redraw_all()
        self.status_label.setText(
            "Existing outline coordinates are now assigned to the current grid. Review their positions on the image."
        )

    def on_edit_toggled(self, checked):
        """Switch between editing and drawing."""
        if self._mode_switching:
            return
        self._mode_switching = True
        try:
            self._detail_drag = None
            self.cancel_area_interaction()
            if checked:
                self.detail_box_button.setChecked(False)
                self.stop_area_navigation()
        finally:
            self._mode_switching = False
        self.clear_region_hover()
        self.draw_detail_window()
        self.update_drawing_buttons()
        self.status_label.setText(
            "Select an outline, then drag it to move it. Drag a white handle to edit its shape."
            if checked
            else self.drawing_hint()
        )
        self.refresh_preview_artists()

    def handle_area_edit_press(self, event):
        """Begin a region edit at the pointer position."""
        axis = self.map_axes_for_event(event)
        if axis is None:
            return
        regions = self.state.area_analysis_settings.regions
        index = self.selected_region_index()
        handle = None
        if index is not None and 0 <= index < len(regions):
            coords = area_points_array(regions[index].points)
            distance = np.hypot(*(axis.transData.transform(coords) - [event.x, event.y]).T)
            if len(distance) and distance.min() <= 10:
                handle = int(distance.argmin())
        if handle is None:
            index = None
            for i in reversed(range(len(regions))):
                outline = area_region_outline(regions[i])
                if len(outline) < 3:
                    continue
                screen = axis.transData.transform(outline)
                a, b = screen[:-1], screen[1:]
                v = b - a
                length = np.sum(v * v, axis=1)
                t = np.clip(
                    np.sum(([event.x, event.y] - a) * v, axis=1) / np.maximum(length, 1e-12), 0, 1
                )
                near = np.min(np.linalg.norm(a + t[:, None] * v - [event.x, event.y], axis=1)) <= 8
                if near or MplPath(outline).contains_point((event.xdata, event.ydata)):
                    index = i
                    break
        if index is None:
            self.region_table.clearSelection()
            self.refresh_preview_artists()
            return
        self.region_table.selectRow(index)
        original = copy.deepcopy(regions[index])
        self._edit_drag = dict(
            index=index,
            handle=handle,
            start=(event.xdata, event.ydata),
            original=original,
            candidate=copy.deepcopy(original),
            before=self.area_edit_snapshot(),
        )

    def handle_area_edit_move(self, event):
        """Update the selected outline during a drag."""
        edit = self._edit_drag
        if edit is None:
            return
        point = self.event_point(event)
        if point is None:
            return
        region = edit["original"]
        pts = area_points_array(region.points).copy()
        rows, cols = self.base_shape()
        if edit["handle"] is None:
            delta = np.asarray(point) - edit["start"]
            delta = np.maximum(delta, -pts.min(axis=0))
            delta = np.minimum(delta, np.array([cols - 1, rows - 1]) - pts.max(axis=0))
            pts += delta
        else:
            index = edit["handle"]
            if normalize_area_shape(region.shape) in ("Square", "Circle"):
                other = 1 - index
                point = square_second_corner(*pts[other], *point, self.base_shape())
            pts[index] = point
        edit["candidate"].points = [[round(float(x), 2), round(float(y), 2)] for x, y in pts]
        self.refresh_preview_artists()

    def handle_area_edit_release(self):
        """Finish the edit and refresh the results."""
        edit = self._edit_drag
        self._edit_drag = None
        if edit is None:
            return
        regions = self.state.area_analysis_settings.regions
        index = next(
            (i for i, r in enumerate(regions) if r.region_id == edit["original"].region_id), None
        )
        if index is None:
            self.refresh_preview_artists()
            self.status_label.setText("The edited region no longer exists; the edit was cancelled.")
            return
        candidate = edit["candidate"]
        if (
            not area_region_is_complete(candidate)
            or not area_region_mask(candidate, self.base_shape()).any()
        ):
            self.status_label.setText(
                "That edit would enclose no area; the previous outline was retained."
            )
            self.refresh_preview_artists()
            return
        # Retain name/colour changes made through the table during an edit.
        candidate.name = regions[index].name
        candidate.color = regions[index].color
        regions[index] = candidate
        self.remember_area_edit(edit["before"])
        self.redraw_all(select_row=index)
        self.status_label.setText(
            f"'{candidate.name}' updated. Undo restores its previous outline."
        )

    def fit_area_view(self):
        """Show the full area map."""
        if self.map_ax is None or self.base_shape() is None:
            return
        rows, cols = self.base_shape()
        self.map_ax.set_xlim(-0.5, cols - 0.5)
        self.map_ax.set_ylim(rows - 0.5, -0.5)
        self._map_view = None
        self.combined_canvas.draw_idle()

    def on_area_scroll(self, event):
        """Zoom the map around the pointer."""
        aa = self.state.area_analysis_settings
        axis = self.map_axes_for_event(event)
        if (
            axis is None
            or self._drawing is not None
            or self._edit_drag is not None
            or self._detail_drag is not None
        ):
            return
        if event.xdata is None or event.ydata is None:
            return
        factor = 0.8 if event.button == "up" else 1.25
        rows, cols = self.base_shape()
        x, y = event.xdata, event.ydata
        if aa.detail_enabled:
            if self._detail_nav_timer.isActive():
                self._detail_nav_timer.stop()
                self.sync_detail_navigation()
            if self.detail_map_ax is not None:
                self.detail_navigation.push_current()
            x0, x1, y0, y1 = self.valid_detail_bounds()
            if axis is self.map_ax:
                width = (x1 - x0) * factor
                height = (y1 - y0) * factor
                bounds = [x - width / 2, x + width / 2, y - height / 2, y + height / 2]
            else:
                bounds = [
                    x + (x0 - x) * factor,
                    x + (x1 - x) * factor,
                    y + (y0 - y) * factor,
                    y + (y1 - y) * factor,
                ]
            aa.detail_bounds = self.wizard().engine.bounded_map_view(bounds, (rows, cols))
            self.refresh_detail_views()
            self.detail_navigation.push_current()
            return
        old = list(axis.get_xlim()) + sorted(axis.get_ylim())
        bounds = self.wizard().engine.bounded_map_view(
            [
                x + (old[0] - x) * factor,
                x + (old[1] - x) * factor,
                y + (old[2] - y) * factor,
                y + (old[3] - y) * factor,
            ],
            (rows, cols),
        )
        if np.allclose(old, bounds):
            return
        self.navigation.push_current()
        axis.set_xlim(bounds[:2])
        axis.set_ylim(bounds[3], bounds[2])
        self.navigation.push_current()
        self.combined_canvas.draw_idle()

    def on_area_resize(self, event):
        """Schedule an update after the area window changes size."""
        if hasattr(self, "_resize_timer"):
            self._resize_timer.start(80)

    def resize_area_preview(self):
        # Changing Qt constraints inside Matplotlib's resize event leaves the
        # Figure at the old size. Apply constraints after that event completes.
        """Fit the preview to the available space."""
        if self.wizard() is not None:
            target = max(230, min(400, self.wizard().height() - 400))
            if self.combined_canvas.maximumHeight() != target:
                self.combined_canvas.setMaximumHeight(target)
                self._resize_timer.start(80)
                return
        canvas = self.combined_canvas
        ratio = canvas.device_pixel_ratio
        self.combined_figure.set_size_inches(
            canvas.width() * ratio / self.combined_figure.dpi,
            canvas.height() * ratio / self.combined_figure.dpi,
            forward=False,
        )
        self.draw_combined_preview()
