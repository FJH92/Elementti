"""Coordinate map processing and generate the selected files."""

import os
from typing import Optional, Tuple

import numpy as np

from elementti.areas import AreaAnalysis
from elementti.calculations import MapCalculations
from elementti.figures import Figures
from elementti.geometry import area_region_is_complete
from elementti.masking import Masking
from elementti.paths import make_unique_output_path, sanitize_filename
from elementti.profiles import LineProfiles
from elementti.projects import PROJECT_EXTENSION, write_project_file
from elementti.readers import MapReader
from elementti.reports.csv import CsvExports
from elementti.reports.excel import ExcelExports
from elementti.reports.summary import SummaryReports
from elementti.reports.word import REPORT_FILE_NAME, write_explanations_docx
from elementti.scales import ScaleBars
from elementti.settings import AppState


class ProcessingEngine(
    MapReader,
    Masking,
    MapCalculations,
    LineProfiles,
    CsvExports,
    Figures,
    ScaleBars,
    AreaAnalysis,
    ExcelExports,
    SummaryReports,
):
    """Keep the original processing interface and share one state across all operations."""

    def __init__(self, state: AppState):
        self.state = state

    def generate_outputs(self, progress=None) -> Tuple[str, Optional[str]]:
        """Save every output. Returns (project file, Detailed explanations.docx). `progress(done, total, text)`
        is called before each output, so a window can show how far it is."""
        output_folder = self.state.output_folder.strip()
        if output_folder == "":
            raise ValueError("Output folder is empty.")

        os.makedirs(output_folder, exist_ok=True)

        prefix = (
            sanitize_filename(self.state.project_name.strip())
            if self.state.project_name.strip()
            else ""
        )
        ext = self.state.figure_format.strip().lower()
        dpi = int(self.state.figure_dpi)
        reserved_output_paths = set()
        written_files: list[str] = []
        lp_settings = self.state.line_profile_settings
        total_steps = (
            len(self.state.selected_maps)
            + len(self.state.selected_ratios)
            + len([f for f in self.state.selected_formulas if f.name.strip()])
            + (1 if lp_settings.enabled else 0)
            + (1 if self.state.area_analysis_settings.enabled else 0)
            + 1
        )
        done_steps = 0

        def tick(text: str) -> None:
            nonlocal done_steps
            if progress is not None:
                progress(done_steps, total_steps, text)
            done_steps += 1

        def output_path(file_stub: str, extension: str) -> str:
            path = make_unique_output_path(
                output_folder, file_stub, extension, reserved_output_paths
            )
            written_files.append(path)
            return path

        def add_prefix(file_stub: str) -> str:
            safe_stub = sanitize_filename(file_stub)
            return f"{prefix}_{safe_stub}" if prefix else safe_stub

        raw_arrays = self.load_raw_arrays()
        working_arrays = self.apply_processing_rules(raw_arrays)
        if self.state.area_analysis_settings.enabled:
            preflight = self.compute_area_analysis(self.prepare_area_arrays(raw_arrays), raw_arrays)
            if self.state.area_analysis_settings.detail_enabled:
                self.detail_area_result(preflight)

        def write_map(name: str, array: np.ndarray, stub: str) -> None:
            """Write the numerical matrix and the requested views of a single output."""
            settings = self.state.display_settings[name]
            layers = self.build_grayscale_mask_layers(raw_arrays, output_name=name)
            filename = add_prefix(stub)
            if self.state.save_csv:
                # The standard CSV retains values hidden by the display mask.
                np.savetxt(output_path(filename, "csv"), array, delimiter=",", fmt="%.9g")
            if not self.state.save_png:
                return
            self.save_map_figure(
                array, name, settings, output_path(filename, ext), dpi=dpi, mask_layers=layers
            )
            if self.state.scale_bar_settings.enabled:
                pixel_size = self.get_pixel_size_um_for_output(name)
                if pixel_size is None:
                    raise ValueError(
                        f"Scale-bar export is enabled, but no pixel size is available for '{name}'."
                    )
                self.save_map_figure(
                    array,
                    name,
                    settings,
                    output_path(f"{filename}_with_scale", ext),
                    dpi=dpi,
                    mask_layers=layers,
                    add_scale_bar=True,
                    pixel_size_um=pixel_size,
                )

        for name in self.state.selected_maps:
            tick(f"Map {name}")
            if name not in working_arrays:
                raise ValueError(f"Selected map '{name}' was not loaded.")
            write_map(name, working_arrays[name], name)

        for numerator, denominator in self.state.selected_ratios:
            name = f"{numerator} / {denominator}"
            tick(f"Ratio {name}")
            array = self.calculate_ratio_array(working_arrays, numerator, denominator)
            write_map(name, array, f"{numerator}_over_{denominator}")

        for formula in self.state.selected_formulas:
            name = formula.name.strip()
            if name:
                tick(f"Formula {name}")
                array = self.calculate_formula_array(working_arrays, name, formula.expression)
                write_map(name, array, name)
        lp = self.state.line_profile_settings
        if lp.enabled:
            tick("Line profile")
            if lp.start_x is None or lp.start_y is None or lp.end_x is None or lp.end_y is None:
                raise ValueError(
                    "Line-profile export is enabled, but no complete line has been drawn."
                )
            if not lp.base_output_name:
                raise ValueError("Line-profile export is enabled, but no base output is selected.")
            if not lp.selected_output_names:
                raise ValueError(
                    "Line-profile export is enabled, but no profile outputs are selected."
                )

            output_arrays = {name: np.array(arr, copy=True) for name, arr in working_arrays.items()}
            output_arrays.update(self.build_output_arrays(raw_arrays, working_arrays))
            profile_data = self.extract_line_profile_data(
                output_arrays,
                lp.base_output_name,
                lp.selected_output_names,
                lp.start_x,
                lp.start_y,
                lp.end_x,
                lp.end_y,
                lp.normalize_mode,
            )

            profile_stub = add_prefix("line_profile")

            if self.state.save_csv:
                profile_csv_path = output_path(profile_stub, "csv")
                self.save_line_profile_csv(profile_data, profile_csv_path)

            if self.state.save_png:
                profile_fig_path = output_path(profile_stub, ext)
                self.save_line_profile_figure(profile_data, profile_fig_path, dpi=dpi)

                combined_stub = add_prefix(f"{lp.base_output_name}_with_line_profile")
                combined_fig_path = output_path(combined_stub, ext)
                line_pixel_size_um = None
                try:
                    line_pixel_size_um = self.get_pixel_size_um_for_output(lp.base_output_name)
                except Exception:
                    line_pixel_size_um = None
                self.save_line_profile_combined_figure(
                    profile_data,
                    output_arrays,
                    raw_arrays,
                    combined_fig_path,
                    dpi=dpi,
                    pixel_size_um=line_pixel_size_um,
                )

                if self.state.scale_bar_settings.enabled:
                    pixel_size_um = self.get_pixel_size_um_for_output(lp.base_output_name)
                    if pixel_size_um is None:
                        raise ValueError(
                            f"Scale-bar export is enabled, but no pixel size is available for line-profile base output '{lp.base_output_name}'."
                        )
                    combined_scale_stub = add_prefix(
                        f"{lp.base_output_name}_with_line_profile_and_scale"
                    )
                    combined_scale_fig_path = output_path(combined_scale_stub, ext)
                    self.save_line_profile_combined_figure(
                        profile_data,
                        output_arrays,
                        raw_arrays,
                        combined_scale_fig_path,
                        dpi=dpi,
                        add_scale_bar=True,
                        pixel_size_um=pixel_size_um,
                    )

        aa = self.state.area_analysis_settings
        if aa.enabled:
            tick("Area analysis")
            if not aa.base_output_name:
                raise ValueError("Area analysis is enabled, but no background output is selected.")
            if not aa.selected_output_names:
                raise ValueError("Area analysis is enabled, but no outputs are selected.")
            if not any(area_region_is_complete(region) for region in aa.regions):
                raise ValueError("Area analysis is enabled, but no region has been drawn.")

            area_arrays = self.prepare_area_arrays(raw_arrays)
            area_result = self.compute_area_analysis(area_arrays, raw_arrays)

            if self.state.save_csv:
                self.save_area_analysis_csv(
                    area_result, output_path(add_prefix("area_analysis"), "csv")
                )
                self.save_area_regions_csv(
                    area_result, output_path(add_prefix("area_analysis_regions"), "csv")
                )

            if self.state.save_png:
                self.save_area_analysis_figure(
                    area_result, output_path(add_prefix("area_analysis"), ext), dpi=dpi
                )

                area_pixel_size_um = None
                try:
                    area_pixel_size_um = self.get_pixel_size_um_for_output(aa.base_output_name)
                except Exception:
                    area_pixel_size_um = None
                self.save_area_analysis_combined_figure(
                    area_result,
                    area_arrays,
                    raw_arrays,
                    output_path(add_prefix(f"{aa.base_output_name}_with_area_analysis"), ext),
                    dpi=dpi,
                    pixel_size_um=area_pixel_size_um,
                )

                if self.state.scale_bar_settings.enabled:
                    pixel_size_um = self.get_pixel_size_um_for_output(aa.base_output_name)
                    if pixel_size_um is None:
                        raise ValueError(
                            f"Scale-bar export is enabled, but no pixel size is available for area-analysis background '{aa.base_output_name}'."
                        )
                    self.save_area_analysis_combined_figure(
                        area_result,
                        area_arrays,
                        raw_arrays,
                        output_path(
                            add_prefix(f"{aa.base_output_name}_with_area_analysis_and_scale"), ext
                        ),
                        dpi=dpi,
                        add_scale_bar=True,
                        pixel_size_um=pixel_size_um,
                    )

        if (
            self.state.area_analysis_settings.enabled
            and self.state.area_analysis_settings.detail_enabled
        ):
            detail = self.detail_area_result(area_result)
            if self.state.save_csv:
                self.save_area_analysis_csv(
                    detail, output_path(add_prefix("detail_area_analysis"), "csv")
                )
                self.save_area_regions_csv(
                    self.detail_map_snapshot(area_arrays, raw_arrays),
                    output_path(add_prefix("detail_regions"), "csv"),
                )
            if self.state.save_png:
                self.save_detail_map_figure(
                    area_arrays, raw_arrays, output_path(add_prefix("detail_map"), ext), dpi=dpi
                )
                self.save_area_analysis_figure(
                    detail, output_path(add_prefix("detail_chart"), ext), dpi=dpi
                )

        tick("Word report and project file" if self.state.save_word else "Project file")
        project_path = output_path(add_prefix("Project"), PROJECT_EXTENSION)
        report_path = (
            output_path(add_prefix(REPORT_FILE_NAME), "docx") if self.state.save_word else None
        )
        write_project_file(self.state, project_path)
        if report_path is not None:
            write_explanations_docx(self, report_path, written_files)
        if progress is not None:
            progress(total_steps, total_steps, "Finished")
        return project_path, report_path
