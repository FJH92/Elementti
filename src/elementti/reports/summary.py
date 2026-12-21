"""Collect the processing summary and methods text."""

from elementti.geometry import describe_area_region_outline, normalize_area_shape
from elementti.metadata import APP_CITATION_TEXT, APP_DEVELOPER_TEXT, APP_NAME, APP_VERSION
from elementti.settings import (
    FileReadSettings,
    LineProfileCurveSettings,
    normalize_conditional_operator,
    normalize_grayscale_condition,
    normalize_line_profile_legend_position,
)


class SummaryReports:
    """Build the earlier summary and methods text from the current settings."""

    def build_summary_dict(self) -> dict:
        """Collect the analysis settings in the summary format."""
        renamed_files = {
            self.state.renamed_names_by_path.get(path, ""): path
            for path in self.state.selected_file_paths
        }

        processing = {}
        for path in self.state.selected_file_paths:
            name = self.state.renamed_names_by_path.get(path, "")
            settings = self.state.file_processing_settings.get(path, FileReadSettings())
            processing[name] = {
                "manual_rows": settings.manual_rows,
                "manual_columns": settings.manual_columns,
                "scale_factor": settings.scale_factor,
                "pixel_size_um_per_pixel": settings.pixel_size_um,
            }

        low_value_by_name = {}
        for name, rule in self.state.masking_and_noise_settings.low_value_by_name.items():
            low_value_by_name[name] = {
                "enabled": rule.enabled,
                "floor": rule.floor,
            }

        grayscale_rules = []
        for rule in self.state.masking_and_noise_settings.grayscale_rules:
            grayscale_rules.append(
                {
                    "enabled": rule.enabled,
                    "source_name": rule.source_name,
                    "target_output_name": rule.target_output_name,
                    "condition": normalize_grayscale_condition(rule.condition),
                    "value_a": rule.value_a,
                    "value_b": rule.value_b,
                    "color": rule.color,
                }
            )

        conditional_rules = []
        for rule in self.state.masking_and_noise_settings.conditional_rules:
            conditional_rules.append(
                {
                    "enabled": rule.enabled,
                    "condition_source_name": rule.condition_source_name,
                    "condition_operator": normalize_conditional_operator(rule.condition_operator),
                    "value_a": rule.value_a,
                    "value_b": rule.value_b,
                    "target_name": rule.target_name,
                    "replacement_value": rule.replacement_value,
                }
            )

        display_settings = {}
        for name, settings in self.state.display_settings.items():
            display_settings[name] = {
                "mode": settings.mode,
                "colormap": settings.colormap,
                "colorbar_side": settings.colorbar_side,
                "colorbar_label": settings.colorbar_label,
                "display_min": settings.display_min,
                "display_max": settings.display_max,
                "bins": settings.bins,
                "bin_colors": settings.bin_colors,
                "colorbar_number_size": settings.tick_label_size,
                "colorbar_text_size": settings.text_label_size,
            }

        lp = self.state.line_profile_settings
        line_profile_settings = {
            "enabled": lp.enabled,
            "base_output_name": lp.base_output_name,
            "selected_output_names": lp.selected_output_names,
            "start_point": {"x": lp.start_x, "y": lp.start_y},
            "end_point": {"x": lp.end_x, "y": lp.end_y},
            "normalize_mode": lp.normalize_mode,
            "image_title": lp.image_title,
            "image_x_label": lp.image_x_label,
            "image_guide_bar_label": lp.image_y_label,
            "title": lp.title,
            "x_label": lp.x_label,
            "x_label_is_custom": lp.x_label_is_custom,
            "left_y_label": lp.y_label,
            "left_y_min": lp.y_min,
            "left_y_max": lp.y_max,
            "right_y_label": lp.right_y_label,
            "right_y_min": lp.right_y_min,
            "right_y_max": lp.right_y_max,
            "legend_position": normalize_line_profile_legend_position(lp.legend_position),
            "axis_number_size": lp.tick_label_size,
            "text_label_size": lp.text_label_size,
            "curve_settings": {
                name: {
                    "enabled": settings.enabled,
                    "color": settings.color,
                    "line_width": settings.line_width,
                }
                for name, settings in lp.curve_settings.items()
            },
        }

        aa = self.state.area_analysis_settings
        area_analysis_settings = {
            "enabled": aa.enabled,
            "base_output_name": aa.base_output_name,
            "selected_output_names": aa.selected_output_names,
            "regions": [
                {
                    "name": region.name,
                    "shape": normalize_area_shape(region.shape),
                    "color": region.color,
                    "points": [list(point) for point in region.points],
                }
                for region in aa.regions
            ],
            "exclude_masked_pixels": aa.exclude_masked,
            "use_processed_values": aa.use_processed_values,
            "common_pixels": aa.common_pixels or aa.normalize_to_100,
            "grid_signature": aa.grid_signature,
            "normalize_means_to_100": aa.normalize_to_100,
            "error_bars": aa.error_bars,
            "show_region_labels": aa.show_region_labels,
            "detail_view": {
                "enabled": aa.detail_enabled,
                "bounds": aa.detail_bounds,
                "region_mode": aa.detail_region_mode,
                "region_ids": aa.detail_region_ids,
            },
            "image_title": aa.image_title,
            "title": aa.title,
            "y_label": aa.y_label,
            "right_y_label": aa.right_y_label,
            "legend_position": normalize_line_profile_legend_position(aa.legend_position),
            "axis_number_size": aa.tick_label_size,
            "text_label_size": aa.text_label_size,
        }

        return {
            "app_name": APP_NAME,
            "app_version": APP_VERSION,
            "developer": APP_DEVELOPER_TEXT,
            "citation": APP_CITATION_TEXT,
            "sample_data": {
                "used": bool(self.state.sample_data_mode),
                "mode": self.state.sample_data_mode or None,
            },
            "renamed_files": renamed_files,
            "selected_maps": self.state.selected_maps,
            "selected_ratios": [
                {"numerator": num, "denominator": den} for num, den in self.state.selected_ratios
            ],
            "selected_formulas": [
                {"name": formula.name, "expression": formula.expression}
                for formula in self.state.selected_formulas
            ],
            "file_processing_settings": processing,
            "masking_and_noise_settings": {
                "enabled": self.state.masking_and_noise_settings.enabled,
                "grayscale_enabled": self.state.masking_and_noise_settings.grayscale_enabled,
                "grayscale_rules": grayscale_rules,
                "low_value_enabled": self.state.masking_and_noise_settings.low_value_enabled,
                "low_value_by_name": low_value_by_name,
                "conditional_enabled": self.state.masking_and_noise_settings.conditional_enabled,
                "conditional_rules": conditional_rules,
            },
            "processed_min_max_by_name": {
                name: {"min": vals[0], "max": vals[1]}
                for name, vals in self.state.processed_min_max_by_name.items()
            },
            "display_settings": display_settings,
            "line_profile_settings": line_profile_settings,
            "area_analysis_settings": area_analysis_settings,
            "scale_bar_settings": {
                "enabled": self.state.scale_bar_settings.enabled,
                "length_um": self.state.scale_bar_settings.length_um,
                "color": self.state.scale_bar_settings.color,
                "position": self.state.scale_bar_settings.position,
                "pixel_size_source": "per input file in file_processing_settings",
            },
            "output_options": {
                "output_folder": self.state.output_folder,
                "project_name": self.state.project_name,
                "save_figures": self.state.save_png,
                "save_csv": self.state.save_csv,
                "save_word": self.state.save_word,
                "figure_format": self.state.figure_format,
                "figure_dpi": self.state.figure_dpi,
            },
        }

    def build_methods_text(self) -> str:
        """Describe the chosen processing and display steps in text."""
        lines = []

        lines.append(f"{APP_NAME} methods summary")
        lines.append("")
        lines.append(f"Version: {APP_VERSION}")
        lines.append(APP_DEVELOPER_TEXT)
        lines.append("")
        lines.append("Citation:")
        lines.append(APP_CITATION_TEXT)
        lines.append("")

        lines.append("Demo data:")
        if self.state.sample_data_mode:
            lines.append("- Used")
        else:
            lines.append("- Not used")
        lines.append("")

        lines.append("Input files:")
        for path in self.state.selected_file_paths:
            name = self.state.renamed_names_by_path.get(path, "")
            lines.append(f"- {name}: {path}")
        lines.append("")

        lines.append("Selected maps:")
        if self.state.selected_maps:
            for name in self.state.selected_maps:
                lines.append(f"- {name}")
        else:
            lines.append("- None")
        lines.append("")

        lines.append("Selected ratios:")
        if self.state.selected_ratios:
            for num, den in self.state.selected_ratios:
                lines.append(f"- {num} / {den}")
        else:
            lines.append("- None")
        lines.append("")

        lines.append("Selected custom formulas:")
        if self.state.selected_formulas:
            for formula in self.state.selected_formulas:
                lines.append(f"- {formula.name} = {formula.expression}")
        else:
            lines.append("- None")
        lines.append("")

        lines.append("File processing settings:")
        for path in self.state.selected_file_paths:
            name = self.state.renamed_names_by_path.get(path, "")
            settings = self.state.file_processing_settings.get(path, FileReadSettings())
            lines.append(f"- {name}")
            lines.append(
                f"  Rows removed: {settings.manual_rows if settings.manual_rows else 'None'}"
            )
            lines.append(
                f"  Columns removed: {settings.manual_columns if settings.manual_columns else 'None'}"
            )
            lines.append(f"  Scale factor: {settings.scale_factor}")
            lines.append(
                f"  Pixel size (µm/pixel): {settings.pixel_size_um if settings.pixel_size_um else 'None'}"
            )
        lines.append("")

        ms = self.state.masking_and_noise_settings
        lines.append("Masking and noise-removal settings:")
        lines.append(f"- Enabled: {'Yes' if ms.enabled else 'No'}")

        lines.append(f"- Grayscale masking enabled: {'Yes' if ms.grayscale_enabled else 'No'}")
        if ms.grayscale_enabled:
            active_grayscale_rules = [rule for rule in ms.grayscale_rules if rule.enabled]
            if active_grayscale_rules:
                for idx, rule in enumerate(active_grayscale_rules, start=1):
                    condition = normalize_grayscale_condition(rule.condition)
                    if condition == "between":
                        condition_text = (
                            f"{rule.source_name} between {rule.value_a} and {rule.value_b}"
                        )
                    elif condition == "outside":
                        condition_text = (
                            f"{rule.source_name} outside {rule.value_a} and {rule.value_b}"
                        )
                    elif condition == "above":
                        condition_text = f"{rule.source_name} above {rule.value_a}"
                    else:
                        condition_text = f"{rule.source_name} below {rule.value_a}"

                    lines.append(
                        f"  - Rule {idx}: apply to {rule.target_output_name}; mask pixels where {condition_text}"
                    )
                    lines.append(f"    Color: {rule.color}")
            else:
                lines.append("  - None")

        lines.append(f"- Low-value protection enabled: {'Yes' if ms.low_value_enabled else 'No'}")
        if ms.low_value_enabled:
            any_low_rules = False
            for name, rule in ms.low_value_by_name.items():
                if rule.enabled:
                    lines.append(f"  - {name}: minimum allowed value = {rule.floor}")
                    any_low_rules = True
            if not any_low_rules:
                lines.append("  - None")

        lines.append(
            f"- Conditional replacement enabled: {'Yes' if ms.conditional_enabled else 'No'}"
        )
        if ms.conditional_enabled:
            active_conditional_rules = [rule for rule in ms.conditional_rules if rule.enabled]
            if active_conditional_rules:
                for idx, rule in enumerate(active_conditional_rules, start=1):
                    operator = normalize_conditional_operator(rule.condition_operator)
                    if operator == "between":
                        condition_text = f"{rule.condition_source_name} between {rule.value_a} and {rule.value_b}"
                    elif operator == "above":
                        condition_text = f"{rule.condition_source_name} above {rule.value_a}"
                    else:
                        condition_text = f"{rule.condition_source_name} below {rule.value_a}"
                    lines.append(
                        f"  - Rule {idx}: if {condition_text}, set {rule.target_name} = {rule.replacement_value}"
                    )
            else:
                lines.append("  - None")
        lines.append("")

        lines.append("Display settings:")
        if self.state.display_settings:
            for output_name, settings in self.state.display_settings.items():
                lines.append(f"- {output_name}")
                lines.append(f"  Mode: {settings.mode}")
                lines.append(f"  Colormap: {settings.colormap}")
                lines.append(f"  Guide bar side: {settings.colorbar_side}")
                lines.append(f"  Guide bar label: {settings.colorbar_label}")
                lines.append(
                    f"  Display min: {settings.display_min if settings.display_min else 'Data min'}"
                )
                lines.append(
                    f"  Display max: {settings.display_max if settings.display_max else 'Data max'}"
                )
                lines.append(
                    f"  Colorbar number size: {settings.tick_label_size if settings.tick_label_size else 'Default'}"
                )
                lines.append(
                    f"  Colorbar text size: {settings.text_label_size if settings.text_label_size else 'Default'}"
                )
                if settings.mode == "Manual bins":
                    lines.append(f"  Bins: {settings.bins}")
                    lines.append(f"  Bin colors: {settings.bin_colors}")
        else:
            lines.append("- None")
        lines.append("")

        sb = self.state.scale_bar_settings
        lines.append("Scale-bar settings:")
        lines.append(f"- Enabled: {'Yes' if sb.enabled else 'No'}")
        lines.append("- Pixel size source: per input file")
        lines.append(f"- Scale-bar length (µm): {sb.length_um if sb.length_um else 'Automatic'}")
        lines.append(f"- Color: {sb.color}")
        lines.append(f"- Position: {sb.position}")
        lines.append("")

        lp = self.state.line_profile_settings
        lines.append("Line profile settings:")
        lines.append(f"- Enabled: {'Yes' if lp.enabled else 'No'}")
        if lp.enabled:
            lines.append(f"- Base output: {lp.base_output_name}")
            lines.append(
                f"- Profiled outputs: {', '.join(lp.selected_output_names) if lp.selected_output_names else 'None'}"
            )
            lines.append(f"- Start point: x={lp.start_x}, y={lp.start_y}")
            lines.append(f"- End point: x={lp.end_x}, y={lp.end_y}")
            lines.append(f"- Normalization: {lp.normalize_mode}")
            lines.append(f"- Image title: {lp.image_title if lp.image_title else 'None'}")
            lines.append(
                f"- Image X-axis label: {lp.image_x_label if lp.image_x_label else 'None'}"
            )
            lines.append(
                f"- Image guide-bar label: {lp.image_y_label if lp.image_y_label else 'None'}"
            )
            lines.append(f"- Line-profile title: {lp.title if lp.title else 'None'}")
            if lp.x_label_is_custom:
                x_label_report = lp.x_label if lp.x_label else "None (no label shown)"
            else:
                x_label_report = "Automatic"
            lines.append(f"- Line-profile X-axis label: {x_label_report}")
            lines.append(
                f"- Line-profile left Y-axis label: {lp.y_label if lp.y_label else 'Automatic'}"
            )
            lines.append(
                f"- Line-profile left Y-axis range: {lp.y_min if lp.y_min else 'Automatic'} to {lp.y_max if lp.y_max else 'Automatic'}"
            )
            lines.append(
                f"- Line-profile right Y-axis label: {lp.right_y_label if lp.right_y_label else 'Ratio value'}"
            )
            lines.append(
                f"- Line-profile right Y-axis range: {lp.right_y_min if lp.right_y_min else 'Automatic'} to {lp.right_y_max if lp.right_y_max else 'Automatic'}"
            )
            lines.append(
                f"- Line-profile legend position: {normalize_line_profile_legend_position(lp.legend_position)}"
            )
            lines.append(
                f"- Line-profile axis number size: {lp.tick_label_size if lp.tick_label_size else 'Default'}"
            )
            lines.append(
                f"- Line-profile text size: {lp.text_label_size if lp.text_label_size else 'Default'}"
            )
            if lp.curve_settings:
                lines.append("- Curve settings:")
                for output_name in lp.selected_output_names:
                    curve = lp.curve_settings.get(output_name, LineProfileCurveSettings())
                    lines.append(
                        f"  - {output_name}: color={curve.color if curve.color else 'automatic'}, "
                        f"line width={curve.line_width if curve.line_width else '2.0'}"
                    )
        lines.append("")

        aa = self.state.area_analysis_settings
        lines.append("Area analysis settings:")
        if aa.enabled:
            lines.append(self.area_analysis_description())
        lines.append(f"- Enabled: {'Yes' if aa.enabled else 'No'}")
        if aa.enabled:
            lines.append(f"- Background output: {aa.base_output_name}")
            lines.append(
                f"- Analysed outputs: {', '.join(aa.selected_output_names) if aa.selected_output_names else 'None'}"
            )
            lines.append(f"- Masked pixels left out: {'Yes' if aa.exclude_masked else 'No'}")
            lines.append(
                f"- Means of the element maps normalised to 100: {'Yes' if aa.normalize_to_100 else 'No'}"
            )
            lines.append(f"- Error bars: {aa.error_bars if aa.error_bars else 'None'}")
            lines.append("- Regions:")
            for region in aa.regions:
                lines.append(
                    f"  - {region.name}: {normalize_area_shape(region.shape).lower()}, "
                    f"{describe_area_region_outline(region)} (pixels)"
                )
        lines.append("")

        lines.append("Output options:")
        lines.append(f"- Output folder: {self.state.output_folder}")
        lines.append(
            f"- Project name: {self.state.project_name if self.state.project_name else 'None'}"
        )
        lines.append(f"- Save figure files: {'Yes' if self.state.save_png else 'No'}")
        lines.append(f"- Save processed CSV files: {'Yes' if self.state.save_csv else 'No'}")
        lines.append(f"- Save Word report: {'Yes' if self.state.save_word else 'No'}")
        lines.append(f"- Figure format: {self.state.figure_format}")
        lines.append(f"- Figure DPI: {self.state.figure_dpi}")
        lines.append(
            f"- Additional figures with scale bar: {'Yes' if self.state.scale_bar_settings.enabled else 'No'}"
        )

        return "\n".join(lines)
