"""Write display, profile and region tables."""

import csv

import numpy as np

from elementti.geometry import format_area_points


def area_csv_cell(value):
    """Prepare a regional result for a CSV cell."""
    if value is None:
        return ""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


class CsvExports:
    """Write numerical maps, line data, regional statistics and outlines."""

    def save_line_profile_csv(self, profile_data: dict, save_path: str) -> None:
        """Write the sampled coordinates, distances and profile values."""
        selected_output_names = profile_data["selected_output_names"]
        normalize_mode = profile_data.get("normalize_mode", "Raw values")
        include_raw_columns = normalize_mode.strip().lower() != "raw values"
        distance_unit = profile_data.get("distance_axis_unit", "pixels")
        distance_axis = profile_data.get("distance_axis", profile_data["distance_pixels"])
        safe_unit = str(distance_unit).replace("µ", "u")

        header = ["distance_pixels"]
        if distance_unit != "pixels":
            header.append(f"distance_{safe_unit}")
        header.extend(["x_pixels", "y_pixels"])
        for output_name in selected_output_names:
            header.append(f"{output_name}_plotted")
            if include_raw_columns:
                header.append(f"{output_name}_raw")

        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["normalization_mode", normalize_mode])
            writer.writerow(["data_basis", "Modified values after numerical processing rules"])
            for name in selected_output_names:
                writer.writerow(["unit:" + name, self.area_output_units(name)["unit"]])
            writer.writerow(
                [
                    "distance_axis",
                    profile_data.get("distance_axis_label", "Distance along line (pixels)"),
                ]
            )
            if profile_data.get("pixel_size_um_per_pixel") is not None:
                writer.writerow(
                    ["pixel_size_um_per_pixel", profile_data.get("pixel_size_um_per_pixel")]
                )
            writer.writerow(header)

            distances = profile_data["distance_pixels"]
            xs = profile_data["x_pixels"]
            ys = profile_data["y_pixels"]
            values_by_name = profile_data["values_by_name"]
            raw_values_by_name = profile_data["raw_values_by_name"]

            for i in range(len(distances)):
                row = [distances[i]]
                if distance_unit != "pixels":
                    row.append(distance_axis[i])
                row.extend([xs[i], ys[i]])
                for output_name in selected_output_names:
                    row.append(values_by_name[output_name][i])
                    if include_raw_columns:
                        row.append(raw_values_by_name[output_name][i])
                writer.writerow(row)

    def save_display_csv(self, array, name, path, mask_layers=None, pixel_size=None):
        """Write display metadata and replace pixels hidden by mask layers with NaN."""
        values = np.array(array, copy=True, dtype=float)
        for mask, _ in mask_layers or []:
            values[mask] = np.nan
        unit = self.area_output_units(name)["unit"]
        data_type = {"at.%": "AT%", "wt.%": "WT%", "greyscale": "Video"}.get(unit, unit)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerows(
                [
                    ["Image Name", name],
                    ["Number X Pixels", values.shape[1]],
                    ["Number Y Pixels", values.shape[0]],
                    ["Pixel Size", "" if pixel_size is None else f"{pixel_size:.12g} um"],
                    ["Data Type", data_type],
                    ["Data basis", "Modified values; display-masked pixels are NaN"],
                ]
            )
            np.savetxt(f, values, delimiter=",", fmt="%.12g")

    def save_area_analysis_csv(self, result, save_path):
        """Write statistics and counts for each region and output."""
        header = [
            "region",
            "region_color",
            "shape",
            "output",
            "unit",
            "display_unit",
            "display_value",
            "display_kind",
            "display_pixels_used",
            "pixels_in_region",
            "pixels_used",
            "pixels_masked_left_out",
            "pixels_empty",
            "pixel_ratios_undefined",
            "area_um2",
            "used_area_um2",
            "display_area_um2",
            "mean",
            "sd",
            "median",
            "min",
            "max",
            "relative_mean_percent",
            "scaled_spatial_sd",
            "ratio_of_means",
            "ratio_pixels_used",
            "data_basis",
            "common_pixels",
            "exclude_masked",
            "declared_data_type",
            "scale_factor",
            "pixel_size_um",
            "chart_title",
            "error_bars",
            "fill_opacity_percent",
            "view_scope",
            "view_x_min",
            "view_x_max",
            "view_y_min",
            "view_y_max",
        ]
        with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for r in result["regions"]:
                for name in result["selected_output_names"]:
                    e = r["stats"][name]
                    u = result["units"][name]
                    writer.writerow(
                        [
                            area_csv_cell(v)
                            for v in [
                                r["name"],
                                r["color"],
                                r["shape"],
                                name,
                                e["unit"],
                                e["display_unit"],
                                e["value"],
                                e["value_kind"],
                                e["display_pixels_used"],
                                r["pixels"],
                                e["pixels_used"],
                                e["pixels_masked"],
                                e["pixels_empty"],
                                e["pixels_undefined"],
                                r["area_um2"],
                                e["used_area_um2"],
                                e["display_area_um2"],
                                e["mean"],
                                e["sd"],
                                e["median"],
                                e["min"],
                                e["max"],
                                e["normalized"],
                                e["normalized_sd"],
                                e["ratio_of_means"],
                                e["ratio_pixels_used"],
                                result["data_basis"],
                                result["common_pixels"],
                                result["exclude_masked"],
                                u["data_type"],
                                u["scale_factor"],
                                result["pixel_size_um_per_pixel"],
                                result.get("plot_settings", {}).get("title", ""),
                                result.get("plot_settings", {}).get("error_bars", "None"),
                                result.get("plot_settings", {}).get("region_fill_opacity", 0),
                                result.get("view_scope", "Overview; whole-region statistics"),
                            ]
                            + list(result.get("viewport_bounds", [None] * 4))
                        ]
                    )

    def save_area_regions_csv(self, result: dict, save_path: str) -> None:
        """The outline of every region, so that the same regions can be drawn again."""
        header = [
            "region",
            "shape",
            "color",
            "pixels_in_region",
            "area_um2",
            "pixel_size_um_per_pixel",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
            "outline_points_x_y",
            "view_scope",
            "view_x_min",
            "view_x_max",
            "view_y_min",
            "view_y_max",
        ]
        pixel_size = result.get("pixel_size_um_per_pixel")
        with open(save_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for region in result["regions"]:
                writer.writerow(
                    [
                        area_csv_cell(region["name"]),
                        region["shape"],
                        region["color"],
                        region["pixels"],
                        "" if region["area_um2"] is None else region["area_um2"],
                        "" if pixel_size is None else pixel_size,
                        region["x_min"],
                        region["x_max"],
                        region["y_min"],
                        region["y_max"],
                        format_area_points(region["points"]),
                        result.get("view_scope", "Overview; complete region coordinates"),
                    ]
                    + list(result.get("viewport_bounds", [None] * 4))
                )
