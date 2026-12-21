"""Display region statistics in the table, map and chart."""

from typing import Optional

from matplotlib.colors import is_color_like
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QHeaderView, QMessageBox, QTableWidgetItem

from elementti.figures import align_map_chart
from elementti.geometry import format_area_um2
from elementti.legends import fit_area_chart_legend
from elementti.reports.csv import area_csv_cell
from elementti.settings import normalize_line_profile_legend_position


class AreaResults:
    """Calculate and present area statistics for the selected regions."""

    def compute_result(self):
        """Recompute the current comparison and retain any error for display."""
        self._last_result = None
        self._result_message = ""
        aa = self.state.area_analysis_settings
        if not self.output_arrays_cache:
            self._result_message = "No data available"
            return
        if not aa.regions:
            self._result_message = "Draw a region on the map"
            return
        if not aa.selected_output_names:
            self._result_message = "Select at least one output in the Outputs tab"
            return
        try:
            self._last_result = self.wizard().engine.compute_area_analysis(
                self.output_arrays_cache, self.raw_arrays_cache
            )
        except Exception as e:
            self._result_message = str(e)

    @staticmethod
    def format_result_cell(entry):
        """Format a regional result for the table."""

        def number(v, digits=4):
            return "n/a" if v is None else f"{v:.{digits}g}"

        spread = number(entry["sd"], 3)
        mean = f"{number(entry['mean'])} ± {spread}"
        if entry["value_kind"] == "ratio of means":
            text = number(entry["value"])
            first = f"Ratio of means: {text}; {entry['ratio_pixels_used']} paired pixels.\nMean of pixel ratios: {mean}; {entry['pixels_used']} finite pixel ratios."
        elif entry["value_kind"] == "normalised mean":
            text = f"{number(entry['value'])}%  ({mean})"
            first = "Relative composition of the selected elements. Parentheses: original mean ± sample SD."
        else:
            text = mean if entry["mean"] is not None else "no values"
            first = "Mean ± sample SD (spatial variation). SD is n/a for fewer than two pixels."
        tip = (
            f"{first}\nUnit: {entry['unit']}. Display uses {entry['display_pixels_used']} pixels.\n"
            f"{entry['pixels_masked']} masked; {entry['pixels_empty']} non-finite on the chosen common/input basis; "
            f"{entry['pixels_undefined']} additional undefined pixel ratios/values.\n"
            f"median {number(entry['median'])}, minimum {number(entry['min'])}, maximum {number(entry['max'])}"
        )
        return text, tip

    def refresh_results_table(self):
        """Populate the table from the latest comparison."""
        result = self._last_result
        table = self.results_table
        table.clear()
        if result is None:
            table.setRowCount(0)
            table.setColumnCount(0)
            self.results_hint.setText(self._result_message or "Draw a region on the map")
            self.copy_results_button.setEnabled(False)
            return

        regions = result["regions"]
        names = result["selected_output_names"]
        table.setColumnCount(len(regions))
        table.setHorizontalHeaderLabels([region["name"] for region in regions])
        row_labels = [
            "Pixels in region",
            "Selected area",
            "Common pixels used",
            "Common area used",
        ] + [f"{n} ({result['units'][n]['unit']})" for n in names]
        table.setRowCount(len(row_labels))
        table.setVerticalHeaderLabels(row_labels)
        for column, region in enumerate(regions):
            cells = [
                (str(region["pixels"]), ""),
                (format_area_um2(region["area_um2"]) or "no pixel size", ""),
                (
                    str(region["common_pixels_used"])
                    if region["common_pixels_used"] is not None
                    else "per output",
                    "See each cell tooltip for the count used by the displayed statistic.",
                ),
                (format_area_um2(region["common_area_um2"]) or "n/a", ""),
            ]
            cells += [self.format_result_cell(region["stats"][name]) for name in names]
            for row, (text, tip) in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if tip:
                    item.setToolTip(tip)
                table.setItem(row, column, item)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)

        notes = ["Mean ± standard deviation of the pixel values in each region."]
        if any(
            entry.get("value_kind") == "ratio of means"
            for region in regions
            for entry in region["stats"].values()
        ):
            notes.append("Ratios: ratio of the region means.")
        if result["normalization_names"]:
            notes.append("Normalised to 100 over " + ", ".join(result["normalization_names"]) + ".")
        if result["exclude_masked"] and result["masking_active"]:
            notes.append("Masked pixels are left out.")
        notes.append(result["data_basis"] + ".")
        notes.append(
            "Shared valid pixels."
            if result["common_pixels"]
            else "Valid pixels are counted per output."
        )
        notes.extend(meta["warning"] for meta in result["units"].values() if meta["warning"])
        notes.append("SD describes spatial variation; n/a for fewer than two pixels.")
        self.results_hint.setText(" ".join(notes))
        self.copy_results_button.setEnabled(True)

    def results_as_text(self):
        """Prepare the displayed results as delimited text."""
        result = self._last_result
        if result is None:
            return ""
        # Paste the same explicit statistics and provenance as the CSV, with counts for both ratio summaries.
        header = [
            "Region",
            "Output",
            "Input unit",
            "Displayed unit",
            "Displayed value",
            "Display kind",
            "Display pixels",
            "Mean",
            "SD",
            "Pixel-statistics pixels",
            "Ratio of means",
            "Paired pixels",
            "Relative %",
            "Selected area (µm²)",
            "Used area (µm²)",
            "Data basis",
            "Common pixels",
            "Exclude masked pixels",
        ]
        lines = [header]
        for r in result["regions"]:
            for name in result["selected_output_names"]:
                e = r["stats"][name]
                lines.append(
                    [
                        r["name"],
                        name,
                        e["unit"],
                        e["display_unit"],
                        e["value"],
                        e["value_kind"],
                        e["display_pixels_used"],
                        e["mean"],
                        e["sd"],
                        e["pixels_used"],
                        e["ratio_of_means"],
                        e["ratio_pixels_used"],
                        e["normalized"],
                        r["area_um2"],
                        e["display_area_um2"],
                        result["data_basis"],
                        result["common_pixels"],
                        result["exclude_masked"],
                    ]
                )
        return "\n".join("\t".join(str(area_csv_cell(v)) for v in row) for row in lines)

    def copy_results(self):
        """Copy the regional comparison to the clipboard."""
        text = self.results_as_text()
        if not text:
            self.status_label.setText("There are no results to copy yet.")
            return
        QGuiApplication.clipboard().setText(text)
        self.status_label.setText("Results copied. Paste them into a spreadsheet.")

    def draw_combined_preview(self):
        """Draw the map, region outlines and comparison chart."""
        self.clear_region_hover()
        base = self.base_output_combo.currentText()
        key = (base, self.base_shape())
        if self._has_area_view and self._view_key == key and self.map_ax is not None:
            self._map_view = (self.map_ax.get_xlim(), self.map_ax.get_ylim())
        elif self._view_key != key:
            self._map_view = None
        self._view_key = key
        if self.map_ax is not None and self.map_ax in self.combined_figure.axes:
            for axis in list(self.combined_figure.axes):
                if axis is not self.map_ax:
                    axis.remove()
            self.map_ax.clear()
        else:
            self.map_ax = None
        self._preview_artists = []
        aa = self.state.area_analysis_settings
        engine = self.wizard().engine
        legend_outside = (
            normalize_line_profile_legend_position(aa.legend_position) == "Outside right"
        )

        # The map gets most of the room, because the regions are drawn on it; the chart is as tall as the map.
        panel_y = max(0.17, min(0.27, 54.0 / max(self.combined_canvas.height(), 1)))
        panel_h = 0.88 - panel_y
        map_x = 0.105
        map_w = 0.36 if legend_outside else 0.44
        chart_x = 0.565 if legend_outside else 0.665
        chart_w = 0.20 if legend_outside else 0.24
        if self.map_ax is None:
            self.map_ax = self.combined_figure.add_axes([map_x, panel_y, map_w, panel_h])
        else:
            self.map_ax.set_position([map_x, panel_y, map_w, panel_h])
        self.chart_ax = self.combined_figure.add_axes([chart_x, panel_y, chart_w, panel_h])
        cax = self.combined_figure.add_axes([map_x - 0.022, panel_y, 0.012, panel_h])

        base_name = self.base_output_combo.currentText().strip()
        if base_name == "" or base_name not in self.output_arrays_cache:
            self.map_ax.text(0.5, 0.5, "No output available", ha="center", va="center")
            self.map_ax.set_axis_off()
            self.chart_ax.set_axis_off()
            cax.set_axis_off()
            self.combined_canvas.draw_idle()
            return

        try:
            engine.plot_area_analysis_map_axis(
                self.map_ax,
                cax,
                self.output_arrays_cache,
                self.raw_arrays_cache,
                selected_index=self.selected_region_index(),
                pixel_size_um=self.base_pixel_size_um(),
            )
        except Exception as e:
            self.map_ax.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
            self.map_ax.set_axis_off()

        if self._last_result is not None:
            try:
                engine.plot_area_analysis_axis(self.chart_ax, self._last_result)
            except Exception as e:
                self.chart_ax.text(0.5, 0.5, str(e), ha="center", va="center", wrap=True)
                self.chart_ax.set_axis_off()
        else:
            self.chart_ax.text(
                0.5,
                0.5,
                self._result_message or "Draw a region on the map",
                ha="center",
                va="center",
                wrap=True,
            )
            self.chart_ax.set_axis_off()

        try:
            align_map_chart(
                self.combined_figure, self.map_ax, self.chart_ax, cax, keep_chart_width=True
            )
            fit_area_chart_legend(self.chart_ax)
        except Exception:
            pass

        if self.state.area_analysis_settings.detail_enabled:
            rows, cols = self.base_shape()
            self.map_ax.set_xlim(-0.5, cols - 0.5)
            self.map_ax.set_ylim(rows - 0.5, -0.5)
            if not self.state.area_analysis_settings.image_title:
                self.map_ax.set_title("Overview", fontsize=10)
        elif self._map_view is not None:
            self.map_ax.set_xlim(self._map_view[0])
            self.map_ax.set_ylim(self._map_view[1])
        self._has_area_view = True
        if self.navigation._nav_stack() is None:
            self.navigation.push_current()
        self.add_preview_artists()
        self.refresh_area_export_buttons()
        self.draw_detail_window()
        self.draw_detail_panel()
        self.combined_canvas.draw_idle()

    def redraw_all(self, select_row: Optional[int] = None):
        """Recalculate and show region values. Keep the current selection unless a row is requested."""
        self.sync_controls_to_state()
        self.compute_result()
        if select_row is None:
            select_row = self.selected_region_index()
            if select_row is None:
                select_row = -1
        self.refresh_region_table(select_row=select_row)
        self.refresh_results_table()
        self.update_drawing_buttons()
        self.draw_combined_preview()

    def validatePage(self):
        """Check the area selection and calculation before continuing."""
        if self._detail_nav_timer.isActive():
            self._detail_nav_timer.stop()
            self.sync_detail_navigation()
        self.sync_controls_to_state()
        aa = self.state.area_analysis_settings
        if not aa.enabled:
            return True

        if (
            self._drawing is not None
            or self._edit_drag is not None
            or self._detail_drag is not None
        ):
            QMessageBox.warning(
                self,
                "Shape not finished",
                "A shape is still being drawn. Finish it (for a polygon: double-click or 'Close polygon'), or click 'Cancel shape'.",
            )
            return False

        try:
            self.load_data_cache()
        except Exception as e:
            QMessageBox.warning(
                self,
                "Area-analysis data unavailable",
                f"The app could not prepare the area-analysis data.\n\n{str(e)}",
            )
            return False

        if not aa.base_output_name:
            QMessageBox.warning(
                self,
                "Missing background output",
                "Please choose a background output for the area analysis.",
            )
            return False

        if not aa.selected_output_names:
            QMessageBox.warning(
                self, "No outputs selected", "Please select at least one output in the Outputs tab."
            )
            return False

        if not aa.regions:
            QMessageBox.warning(
                self,
                "No region",
                "Please draw at least one region on the map, or choose 'No' for area analysis.",
            )
            return False

        seen = set()
        for region in aa.regions:
            key = region.name.strip().lower()
            if key == "" or key in seen:
                QMessageBox.warning(
                    self,
                    "Region names",
                    "Every region needs its own name. Please rename the regions in the Regions tab.",
                )
                return False
            seen.add(key)
            if region.color.strip() and not is_color_like(region.color.strip()):
                QMessageBox.warning(
                    self,
                    "Invalid outline color",
                    f"'{region.color}' is not a valid color for '{region.name}'.",
                )
                return False

        try:
            self.wizard().engine.compute_area_analysis(
                self.output_arrays_cache, self.raw_arrays_cache
            )
        except Exception as e:
            QMessageBox.warning(self, "Invalid area analysis", str(e))
            return False

        return True
