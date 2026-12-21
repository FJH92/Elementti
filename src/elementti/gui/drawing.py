"""Draw, select and edit region outlines on the map."""

import copy
from typing import Optional, Tuple

import numpy as np
from matplotlib import patheffects
from matplotlib.colors import is_color_like
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTableWidgetItem

from elementti.geometry import (
    area_points_array,
    area_region_is_complete,
    area_region_mask,
    area_region_outline,
    canonical_region_color,
    clamp_area_points,
    format_area_points,
    format_area_um2,
    next_area_region_color,
    normalize_area_shape,
    parse_area_points,
    simplify_area_path,
    square_second_corner,
    unique_area_region_name,
)
from elementti.settings import AREA_TWO_POINT_SHAPES, AreaRegion


class RegionDrawing:
    """Manage the pointer interactions that create region outlines."""

    def drawing_hint(self) -> str:
        """Describe the next action for the current drawing mode."""
        shape = self.shape_combo.currentText()
        if shape == "Polygon":
            return "Polygon: click every corner on the map; double-click, right-click or click the first corner to close it."
        if shape == "Freehand":
            return "Freehand: hold the mouse button and draw around the region; release the button to close the outline."
        return f"{shape}: drag from one corner to the opposite corner, or click the two corners one after the other."

    def update_drawing_buttons(self):
        """Enable drawing actions according to the selection and pending points."""
        drawing = self._drawing
        self.cancel_button.setEnabled(
            drawing is not None or self._edit_drag is not None or self._detail_drag is not None
        )
        self.finish_button.setEnabled(
            drawing is not None and drawing["shape"] == "Polygon" and len(drawing["points"]) >= 3
        )
        has_regions = (
            bool(self.state.area_analysis_settings.regions) if self.wizard() is not None else False
        )
        self.clear_regions_button.setEnabled(has_regions)
        self.delete_region_button.setEnabled(
            has_regions and self.selected_region_index() is not None
        )

        self.refresh_area_export_buttons()
        self.update_interaction_feedback()

    def selected_region_index(self) -> Optional[int]:
        """Find the active entry in the region list."""
        model = self.region_table.selectionModel()
        if model is None:
            return None
        rows = model.selectedRows()
        if rows:
            return rows[0].row()
        items = self.region_table.selectedItems()
        return items[0].row() if items else None

    def refresh_region_table(self, select_row: Optional[int] = None):
        """Show the regions of the state in the table (the cells are updated in place)."""
        aa = self.state.area_analysis_settings
        shape = self.base_shape()
        pixel_size_um = self.base_pixel_size_um()
        engine = self.wizard().engine
        was_updating = self._updating_controls
        self._updating_controls = True
        self.region_table.blockSignals(True)

        while self.region_table.rowCount() > len(aa.regions):
            self.region_table.removeRow(self.region_table.rowCount() - 1)
        while self.region_table.rowCount() < len(aa.regions):
            self.region_table.insertRow(self.region_table.rowCount())

        for row, region in enumerate(aa.regions):
            pixels = (
                int(np.count_nonzero(area_region_mask(region, shape))) if shape is not None else 0
            )
            area_text = ""
            if pixel_size_um is not None and pixel_size_um > 0:
                area_text = format_area_um2(pixels * pixel_size_um * pixel_size_um)
            texts = {
                self.COL_NAME: region.name,
                self.COL_SHAPE: normalize_area_shape(region.shape),
                self.COL_COLOR: engine.resolve_area_region_color(region, row),
                self.COL_PIXELS: str(pixels),
                self.COL_AREA: area_text or "no pixel size",
                self.COL_POINTS: format_area_points(region.points),
            }
            for column, text in texts.items():
                item = self.region_table.item(row, column)
                if item is None:
                    item = QTableWidgetItem()
                    self.region_table.setItem(row, column, item)
                item.setText(text)
                if column in (self.COL_SHAPE, self.COL_PIXELS, self.COL_AREA):
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if column in (self.COL_PIXELS, self.COL_AREA):
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if column == self.COL_POINTS:
                    item.setToolTip(
                        "Pixels, as 'x y; x y': two opposite corners for a rectangle, square or ellipse; every corner for a polygon or freehand outline."
                    )

        for row, region in enumerate(aa.regions):
            item = QTableWidgetItem("")
            item.setFlags((item.flags() | Qt.ItemIsUserCheckable) & ~Qt.ItemIsEditable)
            item.setCheckState(
                Qt.Checked if region.region_id in aa.detail_region_ids else Qt.Unchecked
            )
            item.setToolTip(
                "Include this complete region in the detail chart; switches to Checked regions mode."
            )
            self.region_table.setItem(row, 6, item)
        if select_row is not None and 0 <= select_row < self.region_table.rowCount():
            self.region_table.selectRow(select_row)
        elif select_row is not None:
            self.region_table.clearSelection()
        self.region_table.blockSignals(False)
        self._updating_controls = was_updating

    def on_region_selection_changed(self):
        """Reflect the selected outline in the map controls."""
        if self._updating_controls:
            return
        if self._edit_drag is not None:
            self.cancel_area_interaction()
        self.update_drawing_buttons()
        self.draw_combined_preview()

    def on_region_item_changed(self, item):
        """Apply edits made in the region list."""
        if self._updating_controls:
            return
        aa = self.state.area_analysis_settings
        row, column = item.row(), item.column()
        if not (0 <= row < len(aa.regions)):
            return
        before = self.area_edit_snapshot()
        region = aa.regions[row]
        text = item.text().strip()

        try:
            if column == 6:
                self.on_detail_region_check(item)
            elif column == self.COL_NAME:
                if text == "":
                    raise ValueError("A region needs a name.")
                if any(
                    i != row and other.name.strip().lower() == text.lower()
                    for i, other in enumerate(aa.regions)
                ):
                    raise ValueError(f"Another region is already called '{text}'.")
                region.name = text
                self.status_label.setText(f"Region renamed to '{text}'.")
            elif column == self.COL_COLOR:
                if not is_color_like(text):
                    raise ValueError(
                        f"'{text}' is not a valid color. Use names like red, blue, orange, or hex codes like #FF0000."
                    )
                color = canonical_region_color(text)
                if any(
                    i != row and canonical_region_color(other.color) == color
                    for i, other in enumerate(aa.regions)
                ):
                    raise ValueError(
                        "That colour is already assigned to another region. Choose a unique colour."
                    )
                region.color = color
            elif column == self.COL_POINTS:
                shape = self.base_shape()
                points = parse_area_points(text)
                kind = normalize_area_shape(region.shape)
                if kind in AREA_TWO_POINT_SHAPES and len(points) != 2:
                    raise ValueError(
                        f"A {kind.lower()} needs exactly two points: two opposite corners."
                    )
                if kind not in AREA_TWO_POINT_SHAPES and len(points) < 3:
                    raise ValueError(f"A {kind.lower()} outline needs at least three points.")
                if shape is not None:
                    points = clamp_area_points(points, shape)
                    if kind in ("Square", "Circle"):
                        x1, y1 = square_second_corner(
                            points[0][0], points[0][1], points[1][0], points[1][1], shape
                        )
                        points[1] = [round(x1, 2), round(y1, 2)]
                    candidate = AreaRegion(
                        name=region.name, shape=kind, points=points, color=region.color
                    )
                    if not np.any(area_region_mask(candidate, shape)):
                        raise ValueError("These points do not enclose any pixel.")
                region.points = points
                self.status_label.setText(f"Outline of '{region.name}' updated.")
        except ValueError as exc:
            self.status_label.setText(str(exc))

        self.remember_area_edit(before)
        self.redraw_all(select_row=row)

    def delete_selected_region(self):
        """Remove the selected outline from the analysis."""
        index = self.selected_region_index()
        if index is None:
            return
        self.cancel_area_interaction()
        aa = self.state.area_analysis_settings
        before = self.area_edit_snapshot()
        name = aa.regions.pop(index).name
        if not aa.regions:
            aa.grid_signature = {}
        self.remember_area_edit(before)
        self.redraw_all(select_row=min(index, len(aa.regions) - 1))
        self.status_label.setText(f"'{name}' deleted. Undo restores it.")

    def clear_regions(self):
        """Clear the current set of regions."""
        before = self.area_edit_snapshot()
        aa = self.state.area_analysis_settings
        aa.regions = []
        aa.grid_signature = {}
        self._drawing = None
        self._edit_drag = None
        self.remember_area_edit(before)
        self.redraw_all(select_row=-1)
        self.status_label.setText("All regions cleared. Undo restores them.")

    def clamp_point_to_base_array(self, x: float, y: float) -> Tuple[float, float]:
        """Constrain an outline point to the background pixel centres."""
        shape = self.base_shape()
        if shape is None:
            return float(x), float(y)
        rows, cols = shape
        return float(np.clip(x, 0, cols - 1)), float(np.clip(y, 0, rows - 1))

    def event_point(self, event):
        """Convert a pointer event into a map point."""
        axis = (
            self._interaction_ax
            if self._interaction_ax is not None
            else self.map_axes_for_event(event)
        )
        if axis is None or event.x is None or event.y is None:
            return None
        point = axis.transData.inverted().transform((event.x, event.y))
        if not np.isfinite(point).all():
            return None
        return self.clamp_point_to_base_array(*point)

    def on_mouse_press(self, event):
        """Start or extend the current drawing on a map press."""
        self.clear_region_hover()
        axis = self.map_axes_for_event(event)
        if axis is None or self.base_shape() is None:
            return
        if event.xdata is None or event.ydata is None:
            return
        self._interaction_ax = axis
        if self.detail_box_button.isChecked() and self.state.area_analysis_settings.detail_enabled:
            if axis is self.map_ax and event.button == 1:
                self.detail_box_press(event)
            return
        if self.navigation.mode or self.detail_navigation.mode:
            return
        if self.edit_checkbox.isChecked():
            if event.button == 1:
                self.handle_area_edit_press(event)
            return
        shape = self.shape_combo.currentText()
        drawing = self._drawing

        if event.button == 3:  # right-click: close a polygon, or cancel
            if drawing is not None and drawing["shape"] == "Polygon":
                self.finish_polygon()
            elif drawing is not None:
                self.cancel_drawing()
            return
        if event.button != 1:
            return

        point = list(self.clamp_point_to_base_array(event.xdata, event.ydata))

        if shape == "Polygon":
            if drawing is None or drawing["shape"] != "Polygon":
                self._drawing = {"shape": "Polygon", "points": [point], "cursor": tuple(point)}
                self.status_label.setText(
                    "First corner set. Click the next corners; double-click or right-click to close the polygon."
                )
            elif event.dblclick:
                self.finish_polygon()
                return
            else:
                first_x, first_y = axis.transData.transform(drawing["points"][0])
                near_first = (
                    np.hypot(event.x - first_x, event.y - first_y) <= self.CLOSE_DISTANCE_PX
                )
                if near_first and len(drawing["points"]) >= 3:
                    self.finish_polygon()
                    return
                drawing["points"].append(point)
                drawing["cursor"] = tuple(point)
                self.status_label.setText(
                    f"{len(drawing['points'])} corners. Double-click, right-click or click the first corner to close the polygon."
                )
        elif shape == "Freehand":
            self._drawing = {
                "shape": "Freehand",
                "points": [point],
                "cursor": tuple(point),
                "dragging": True,
            }
        else:
            if drawing is not None and drawing["shape"] == shape and drawing.get("click_mode"):
                self.finish_two_point_shape(point)  # the second click
                return
            self._drawing = {
                "shape": shape,
                "points": [point],
                "cursor": tuple(point),
                "dragging": True,
                "click_mode": False,
                "press_xy": (event.x, event.y),
            }

        self.update_drawing_buttons()
        self.refresh_preview_artists()

    def on_mouse_move(self, event):
        """Update the tentative outline as the pointer moves."""
        self.update_region_hover(event)
        if self._detail_drag is not None:
            self.detail_box_move(event)
            return
        if self.active_map_navigation().mode:
            self.cancel_area_interaction()
            return
        if self._edit_drag is not None:
            self.handle_area_edit_move(event)
            return
        drawing = self._drawing
        if drawing is None:
            return
        point = self.event_point(event)
        if point is None:
            return
        shape = drawing["shape"]
        if shape == "Freehand":
            if not drawing.get("dragging"):
                return
            last_x, last_y = drawing["points"][-1]
            if (
                np.hypot(point[0] - last_x, point[1] - last_y) >= 0.75
                and len(drawing["points"]) < 20000
            ):
                drawing["points"].append([point[0], point[1]])
        elif shape == "Polygon":
            drawing["cursor"] = point
        else:
            if not (drawing.get("dragging") or drawing.get("click_mode")):
                return
            drawing["cursor"] = point
        self.refresh_preview_artists()

    def on_mouse_release(self, event):
        """Finish a drag operation on release."""
        if self._detail_drag is not None:
            self.detail_box_release(event)
            return
        if self.active_map_navigation().mode:
            self.cancel_area_interaction()
            return
        if self._edit_drag is not None and event.button == 1:
            self.handle_area_edit_release()
            return
        drawing = self._drawing
        if drawing is None or event.button != 1 or not drawing.get("dragging"):
            return
        shape = drawing["shape"]
        point = self.event_point(event)

        if shape == "Freehand":
            if point is not None:
                drawing["points"].append([point[0], point[1]])
            self.finish_region("Freehand", drawing["points"])
            return

        press_x, press_y = drawing.get("press_xy", (event.x, event.y))
        moved = np.hypot((event.x or press_x) - press_x, (event.y or press_y) - press_y)
        if moved < self.CLICK_DISTANCE_PX:
            # A click without a drag: wait for a second click on the opposite corner.
            drawing["dragging"] = False
            drawing["click_mode"] = True
            self.status_label.setText(
                "First corner set. Move the mouse and click the opposite corner."
            )
            self.update_drawing_buttons()
            self.refresh_preview_artists()
            return
        self.finish_two_point_shape(list(point) if point is not None else list(drawing["cursor"]))

    def finish_two_point_shape(self, second_point):
        """Create a box or ellipse from its two corners."""
        drawing = self._drawing
        if drawing is None:
            return
        shape = drawing["shape"]
        first = drawing["points"][0]
        second = [float(second_point[0]), float(second_point[1])]
        if shape in ("Square", "Circle"):
            second = list(
                square_second_corner(first[0], first[1], second[0], second[1], self.base_shape())
            )
        self.finish_region(shape, [first, second])

    def finish_polygon(self):
        """Close the current polygon from its recorded vertices."""
        drawing = self._drawing
        if drawing is None or drawing["shape"] != "Polygon":
            return
        if len(drawing["points"]) < 3:
            self.status_label.setText(
                "A polygon needs at least three corners. Click more corners, or cancel the shape."
            )
            return
        self.finish_region("Polygon", drawing["points"])

    def cancel_drawing(self):
        """Discard the outline currently being drawn."""
        self._detail_drag = None
        self.cancel_area_interaction()
        self.update_drawing_buttons()
        self.refresh_preview_artists()
        self.status_label.setText("Drawing/edit cancelled. " + self.drawing_hint())

    def finish_region(self, shape, points):
        """Validate and add the finished outline to the region list."""
        aa = self.state.area_analysis_settings
        base_shape = self.base_shape()
        self._drawing = None
        if base_shape is None:
            return
        if shape == "Freehand":
            points = simplify_area_path(points)
        region = AreaRegion(
            name=unique_area_region_name([r.name for r in aa.regions]),
            shape=shape,
            points=clamp_area_points(points, base_shape),
            color=next_area_region_color(
                [
                    self.wizard().engine.resolve_area_region_color(r, i)
                    for i, r in enumerate(aa.regions)
                ]
            ),
        )
        if not area_region_is_complete(region) or not area_region_mask(region, base_shape).any():
            self.status_label.setText(
                "That shape has no area or contains no pixel centres. Draw it again."
            )
            self.update_drawing_buttons()
            self.refresh_preview_artists()
            return
        try:
            signature, _ = self.wizard().engine.area_grid_info(
                self.output_arrays_cache, self.raw_arrays_cache
            )
        except ValueError as exc:
            self.status_label.setText(str(exc))
            self.update_drawing_buttons()
            self.refresh_preview_artists()
            return
        before = self.area_edit_snapshot()
        aa.grid_signature = signature
        aa.regions.append(region)
        if (
            aa.detail_enabled
            and aa.detail_region_mode == "Checked regions"
            and self._interaction_ax is self.detail_map_ax
        ):
            aa.detail_region_ids.append(region.region_id)
        self.remember_area_edit(before)
        self.redraw_all(select_row=len(aa.regions) - 1)
        self.status_label.setText(
            f"'{region.name}' added. Rename it in Regions, or draw another area."
        )

    def clear_preview_artists(self):
        """Remove temporary drawing artists from the preview."""
        for artist in self._preview_artists:
            try:
                artist.remove()
            except Exception:
                pass
        self._preview_artists = []

    def add_preview_artists(self):
        """Draw the tentative shape on the preview."""
        for axis in [self.map_ax] + (
            [self.detail_map_ax] if self.state.area_analysis_settings.detail_enabled else []
        ):
            if axis is None:
                continue
            if self.edit_checkbox.isChecked():
                index = self.selected_region_index()
                if index is None or index >= len(self.state.area_analysis_settings.regions):
                    continue
                region = (
                    self._edit_drag["candidate"]
                    if self._edit_drag is not None
                    else self.state.area_analysis_settings.regions[index]
                )
                outline = area_region_outline(region)
                points = area_points_array(region.points)
                self._preview_artists.extend(
                    axis.plot(
                        outline[:, 0],
                        outline[:, 1],
                        color="white",
                        linestyle="--",
                        linewidth=1.3,
                        zorder=45,
                        scalex=False,
                        scaley=False,
                    )
                )
                self._preview_artists.extend(
                    axis.plot(
                        points[:, 0],
                        points[:, 1],
                        linestyle="none",
                        marker="o",
                        markersize=4,
                        markerfacecolor="white",
                        markeredgecolor="black",
                        zorder=46,
                        scalex=False,
                        scaley=False,
                    )
                )
                continue
            drawing = self._drawing
            if drawing is None:
                continue
            points = copy.deepcopy(drawing["points"])
            cursor = drawing.get("cursor")
            shape = drawing["shape"]
            if shape in AREA_TWO_POINT_SHAPES:
                if cursor is None:
                    continue
                second = list(cursor)
                if shape in ("Square", "Circle"):
                    second = list(square_second_corner(*points[0], *second, self.base_shape()))
                outline = area_region_outline(AreaRegion(shape=shape, points=[points[0], second]))
            else:
                outline = np.array(
                    points
                    + (
                        [points[0]]
                        if shape == "Freehand" and len(points) > 2
                        else [list(cursor)]
                        if cursor is not None
                        else []
                    )
                )
            if len(outline) >= 2:
                self._preview_artists.extend(
                    axis.plot(
                        outline[:, 0],
                        outline[:, 1],
                        color="white",
                        linestyle="--",
                        linewidth=1.6,
                        zorder=40,
                        scalex=False,
                        scaley=False,
                        path_effects=[patheffects.withStroke(linewidth=3.2, foreground="black")],
                    )
                )
            if shape != "Freehand" and points:
                self._preview_artists.extend(
                    axis.plot(
                        [p[0] for p in points],
                        [p[1] for p in points],
                        linestyle="none",
                        marker="o",
                        markersize=4,
                        markerfacecolor="white",
                        markeredgecolor="black",
                        zorder=41,
                        scalex=False,
                        scaley=False,
                    )
                )

    def refresh_preview_artists(self):
        """Replace the temporary outline and request a redraw."""
        self.clear_preview_artists()
        self.add_preview_artists()
        self.combined_canvas.draw_idle()
        if self.state.area_analysis_settings.detail_enabled:
            self.detail_canvas.draw_idle()
