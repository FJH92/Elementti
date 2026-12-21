"""Export the overview and detail charts, outlines and workbooks."""

import copy

from PySide6.QtWidgets import QMessageBox

from elementti.engine import ProcessingEngine
from elementti.gui.exports import run_quick_export
from elementti.projects import project_dict


class AreaExports:
    """Save maps, tables and charts from the current area preview."""

    def refresh_area_export_buttons(self):
        """Enable exports for the map and results currently available."""
        pending = (
            self._drawing is not None
            or self._edit_drag is not None
            or self._detail_drag is not None
        )
        has_map = (
            bool(self.output_arrays_cache)
            and self.base_output_combo.currentText() in self.output_arrays_cache
        )
        if hasattr(self, "map_csv_button"):
            self.map_csv_button.setEnabled(
                has_map and bool(self.state.area_analysis_settings.regions) and not pending
            )
            self.map_image_button.setEnabled(has_map and not pending)
            ready = self._last_result is not None and not pending
            self.chart_csv_button.setEnabled(ready)
            self.chart_image_button.setEnabled(ready)
            self.chart_excel_button.setEnabled(ready)
        if hasattr(self, "detail_excel_button"):
            self.detail_excel_button.setEnabled(
                bool(
                    self.wizard() is not None
                    and self.state.area_analysis_settings.detail_enabled
                    and self._detail_result
                    and self._detail_result["regions"]
                    and not pending
                )
            )

    def export_area_chart_csv(self):
        """Write the current region statistics to a chosen CSV file."""
        if self._last_result is None:
            return
        snapshot = copy.deepcopy(self._last_result)
        run_quick_export(
            self,
            "area_chart_data",
            "csv",
            lambda path: self.wizard().engine.save_area_analysis_csv(snapshot, path),
        )

    def export_area_chart_excel(self):
        """Save the regional results and settings in a workbook."""
        if self._last_result is None or not self._last_result["regions"]:
            return
        result = copy.deepcopy(self._last_result)
        context = copy.deepcopy(project_dict(self.state))
        engine = ProcessingEngine(copy.deepcopy(self.state))
        arrays = self.output_arrays_cache
        raw = self.raw_arrays_cache
        run_quick_export(
            self,
            "area_analysis_report",
            "xlsx",
            lambda path: engine.save_area_analysis_excel(result, path, context, arrays, raw),
        )

    def export_detail_chart_excel(self):
        """Save the selected detail results in a workbook."""
        if self._detail_result is None or not self._detail_result["regions"]:
            return
        result = copy.deepcopy(self._detail_result)
        context = copy.deepcopy(project_dict(self.state))
        engine = ProcessingEngine(copy.deepcopy(self.state))
        arrays = self.output_arrays_cache
        raw = self.raw_arrays_cache
        run_quick_export(
            self,
            "detail_analysis_report",
            "xlsx",
            lambda path: engine.save_area_analysis_excel(result, path, context, arrays, raw),
        )

    def export_area_chart_image(self):
        """Save the current comparison chart as an image."""
        if self._last_result is None:
            return
        snapshot = copy.deepcopy(self._last_result)
        run_quick_export(
            self,
            "area_chart",
            "png",
            lambda path: self.wizard().engine.save_area_analysis_figure(
                snapshot, path, dpi=self.state.figure_dpi
            ),
        )

    def export_area_regions_csv(self):
        """Save the complete outlines on the main map."""
        try:
            snapshot = self.wizard().engine.area_map_snapshot(
                self.output_arrays_cache, self.raw_arrays_cache
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Regions unavailable", str(exc))
            return
        run_quick_export(
            self,
            "area_regions",
            "csv",
            lambda path: self.wizard().engine.save_area_regions_csv(snapshot, path),
        )

    def export_area_map_image(self):
        """Export the regional map at its current view."""
        try:
            self.wizard().engine.area_map_snapshot(self.output_arrays_cache, self.raw_arrays_cache)
        except ValueError as exc:
            QMessageBox.warning(self, "Map unavailable", str(exc))
            return
        view = (self.map_ax.get_xlim(), self.map_ax.get_ylim())
        run_quick_export(
            self,
            self.base_output_combo.currentText() + "_regions",
            "png",
            lambda path: self.wizard().engine.save_area_map_figure(
                self.output_arrays_cache, self.raw_arrays_cache, path, view, self.state.figure_dpi
            ),
        )

    def export_detail_chart_csv(self):
        """Write the detail chart statistics to a CSV file."""
        if self._detail_result is None:
            return
        result = copy.deepcopy(self._detail_result)
        run_quick_export(
            self,
            "detail_chart_data",
            "csv",
            lambda p: self.wizard().engine.save_area_analysis_csv(result, p),
        )

    def export_detail_chart_image(self):
        """Save the detail comparison chart as an image."""
        if self._detail_result is None:
            return
        result = copy.deepcopy(self._detail_result)
        run_quick_export(
            self,
            "detail_chart",
            "png",
            lambda p: self.wizard().engine.save_area_analysis_figure(
                result, p, dpi=self.state.figure_dpi
            ),
        )

    def export_detail_regions_csv(self):
        """Export complete outlines intersecting the detail window."""
        try:
            result = self.wizard().engine.detail_map_snapshot(
                self.output_arrays_cache, self.raw_arrays_cache
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Detail unavailable", str(exc))
            return
        run_quick_export(
            self,
            "detail_regions",
            "csv",
            lambda p: self.wizard().engine.save_area_regions_csv(result, p),
        )

    def export_detail_map_image(self):
        """Save the map inside the detail window."""
        try:
            self.wizard().engine.detail_map_snapshot(
                self.output_arrays_cache, self.raw_arrays_cache
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Detail unavailable", str(exc))
            return
        run_quick_export(
            self,
            "detail_map",
            "png",
            lambda p: self.wizard().engine.save_detail_map_figure(
                self.output_arrays_cache, self.raw_arrays_cache, p, dpi=self.state.figure_dpi
            ),
        )
