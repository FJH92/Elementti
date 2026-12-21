"""Calculate area statistics and select complete regions for detail views."""

import copy
import os
from typing import List

import numpy as np
from matplotlib.colors import is_color_like

from elementti.geometry import (
    area_points_array,
    area_region_is_complete,
    area_region_mask,
    ensure_unique_region_colors,
    normalize_area_shape,
)
from elementti.grids import area_spatial_grid
from elementti.settings import (
    DEFAULT_AREA_REGION_COLORS,
    AreaRegion,
    OutputDisplaySettings,
    default_colorbar_label,
    is_grayscale_name,
)
from elementti.sources import source_key, source_manifest
from elementti.units import area_unit_info


class AreaAnalysis:
    """Check map grids and compute region statistics and detail selections."""

    def area_source_grid(self, name, array_shape, settings_override=None):
        """Describe the source grid after the configured crop."""
        path = self.state.get_named_files()[name]
        settings = settings_override or self.state.file_processing_settings[path]
        stat = os.stat(path)
        grid_key = (
            path,
            stat.st_mtime_ns,
            stat.st_size,
            settings.manual_rows,
            settings.manual_columns,
            settings.pixel_size_um,
            tuple(array_shape),
        )
        grids = getattr(self, "_area_grid_cache", {})
        if grid_key in grids:
            return copy.deepcopy(grids[grid_key])
        cache = getattr(self, "_area_source_tables", {})
        entry = cache.get(path)
        if entry is None or entry[:2] != (stat.st_mtime_ns, stat.st_size):
            cells = self.read_csv_cells(path)
            entry = (stat.st_mtime_ns, stat.st_size, cells)
            cache[path] = entry
            self._area_source_tables = cache
        info = area_spatial_grid(path, settings, array_shape, csv_cells=entry[2])
        grids[grid_key] = info
        self._area_grid_cache = grids
        return copy.deepcopy(info)

    def area_map_snapshot(self, output_arrays, raw_arrays):
        """Validate outlines and copy their full coordinates and pixel counts for export."""
        aa = self.state.area_analysis_settings
        signature, px = self.area_grid_info(output_arrays, raw_arrays)
        shape = output_arrays[aa.base_output_name].shape
        records = []
        for i, r in enumerate(aa.regions):
            pts = area_points_array(r.points)
            if not area_region_is_complete(r):
                raise ValueError(f"Region '{r.name}' has no enclosed area.")
            if (
                np.any(pts < 0)
                or np.any(pts[:, 0] > shape[1] - 1)
                or np.any(pts[:, 1] > shape[0] - 1)
            ):
                raise ValueError(f"Region '{r.name}' is outside the map.")
            count = int(area_region_mask(r, shape).sum())
            records.append(
                dict(
                    region_id=r.region_id,
                    name=r.name,
                    shape=r.shape,
                    color=r.color,
                    points=copy.deepcopy(r.points),
                    pixels=count,
                    area_um2=count * px**2 if px is not None else None,
                    x_min=float(pts[:, 0].min()),
                    x_max=float(pts[:, 0].max()),
                    y_min=float(pts[:, 1].min()),
                    y_max=float(pts[:, 1].max()),
                )
            )
        return dict(
            regions=records,
            pixel_size_um_per_pixel=px,
            base_output_name=aa.base_output_name,
            grid_signature=signature,
        )

    @staticmethod
    def bounded_map_view(bounds, shape, minimum_span=2.0):
        """Return increasing horizontal and vertical limits constrained to the image."""
        rows, cols = shape
        values = np.asarray(bounds, dtype=float)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("A detail view needs four finite bounds.")
        x0, x1 = sorted(values[:2])
        y0, y1 = sorted(values[2:])
        width = min(float(cols), max(minimum_span, x1 - x0))
        height = min(float(rows), max(minimum_span, y1 - y0))
        left = float(np.clip((x0 + x1 - width) / 2, -0.5, cols - 0.5 - width))
        top = float(np.clip((y0 + y1 - height) / 2, -0.5, rows - 0.5 - height))
        return [left, left + width, top, top + height]

    @staticmethod
    def region_intersects_detail(region, bounds, shape):
        """Test whether the detail window contains a pixel centre belonging to the region."""
        x0, x1, y0, y1 = bounds
        rows, cols = shape
        a, b = max(0, int(np.ceil(x0))), min(cols - 1, int(np.floor(x1)))
        c, d = max(0, int(np.ceil(y0))), min(rows - 1, int(np.floor(y1)))
        if a > b or c > d:
            return False
        mask = area_region_mask(
            AreaRegion(name=region["name"], shape=region["shape"], points=region["points"]), shape
        )
        return bool(mask[c : d + 1, a : b + 1].any())

    def detail_area_result(self, result, settings=None):
        """Select complete region records for the detail view without recalculating their composition."""
        aa = settings if settings is not None else self.state.area_analysis_settings
        bounds = self.bounded_map_view(aa.detail_bounds, result["array_shape"])
        selected = set(aa.detail_region_ids)
        regions = [
            r
            for r in result["regions"]
            if (
                r["region_id"] in selected
                if aa.detail_region_mode == "Checked regions"
                else self.region_intersects_detail(r, bounds, result["array_shape"])
            )
        ]
        detail = copy.deepcopy(result)
        detail["regions"] = copy.deepcopy(regions)
        detail["view_scope"] = "Detail view; whole-region statistics"
        detail["viewport_bounds"] = bounds
        detail["region_selection"] = aa.detail_region_mode
        return detail

    def detail_map_snapshot(self, output_arrays, raw_arrays):
        """Keep complete outlines that intersect the bounded detail view."""
        result = self.area_map_snapshot(output_arrays, raw_arrays)
        shape = output_arrays[result["base_output_name"]].shape
        bounds = self.bounded_map_view(self.state.area_analysis_settings.detail_bounds, shape)
        result["regions"] = [
            r for r in result["regions"] if self.region_intersects_detail(r, bounds, shape)
        ]
        result["viewport_bounds"] = bounds
        result["view_scope"] = "Detail map; complete region coordinates"
        return result

    def area_input_names(self, output_name):
        """Identify the input maps required by an area output."""
        if output_name in self.state.get_named_files():
            return [output_name]
        for num, den in self.state.selected_ratios:
            if output_name == f"{num} / {den}":
                return list(dict.fromkeys([num, den]))
        for formula in self.state.selected_formulas:
            if formula.name == output_name:
                return self.get_formula_referenced_names(formula.expression)
        raise ValueError(f"Unknown area-analysis output '{output_name}'.")

    def prepare_area_arrays(self, raw_arrays):
        """Build the area inputs and derived maps on the selected data basis."""
        values = (
            self.apply_processing_rules(raw_arrays)
            if self.state.area_analysis_settings.use_processed_values
            else {n: np.array(a, copy=True) for n, a in raw_arrays.items()}
        )
        result = dict(values)
        result.update(self.build_output_arrays(raw_arrays, values))
        return result

    def area_output_units(self, name):
        """Describe an output unit using the input declarations and scale factors."""
        named = self.state.get_named_files()
        if name in named:
            path = named[name]
            loaded = self.state.loaded_source_fingerprints.get(source_key(path), {})
            if "data_type" not in loaded:
                self.read_csv_cells(path)
                loaded = self.state.loaded_source_fingerprints[source_key(path)]
            return area_unit_info(
                loaded["data_type"], self.state.file_processing_settings[path].scale_factor
            )
        for num, den in self.state.selected_ratios:
            if name == f"{num} / {den}":
                nu, de = self.area_output_units(num)["unit"], self.area_output_units(den)["unit"]
                unit = "ratio" if nu == de else f"{nu} / {de}"
                return dict(
                    unit=unit,
                    data_type="Calculated ratio",
                    scale_factor="",
                    expected_scale_factor=None,
                    warning="",
                )
        return dict(
            unit="derived values",
            data_type="Calculated formula",
            scale_factor="",
            expected_scale_factor=None,
            warning="",
        )

    def area_grid_info(self, output_arrays, raw_arrays, settings=None, check_saved=True):
        """Check grid compatibility and return the grid signature and pixel size."""
        aa = settings if settings is not None else self.state.area_analysis_settings
        names = list(dict.fromkeys([aa.base_output_name] + aa.selected_output_names))
        if aa.base_output_name not in output_arrays:
            raise ValueError("Choose an available background for area analysis.")
        shape = output_arrays[aa.base_output_name].shape
        if len(shape) != 2:
            raise ValueError("Area analysis needs two-dimensional maps.")
        inputs = {}
        for name in names:
            if name not in output_arrays or output_arrays[name].shape != shape:
                raise ValueError(f"'{name}' and the background have different pixel dimensions.")
            for source in self.area_input_names(name):
                if source not in raw_arrays or raw_arrays[source].shape != shape:
                    raise ValueError(f"Input '{source}' has a different grid from the background.")
                info = self.area_source_grid(source, raw_arrays[source].shape)
                if info["pixel_size_um"] is not None and info["pixel_size_um"] <= 0:
                    raise ValueError(f"Pixel size for '{source}' must be positive.")
                inputs[source] = info
        base_sources = self.area_input_names(aa.base_output_name)
        if not base_sources:
            raise ValueError("The background has no input image grid.")
        reference = inputs[base_sources[0]]
        spatial_keys = ("shape", "spatial_rows", "spatial_columns")
        for name, info in inputs.items():
            if any(info[k] != reference[k] for k in spatial_keys):
                raise ValueError(
                    f"Input '{name}' has different image cropping or pixel dimensions. CSV header lengths may differ; image coordinates must match."
                )
        known = [v["pixel_size_um"] for v in inputs.values() if v["pixel_size_um"] is not None]
        if known and any(not np.isclose(v, known[0], rtol=1e-6, atol=0) for v in known):
            raise ValueError(
                "Area-analysis maps have different pixel sizes. Correct preprocessing calibration."
            )
        masks = {}
        ms = self.state.masking_and_noise_settings
        if aa.exclude_masked and ms.enabled and ms.grayscale_enabled:
            targets = set(aa.selected_output_names)
            for name in aa.selected_output_names:
                targets.update(self.area_input_names(name))
            for rule in ms.grayscale_rules:
                if not rule.enabled or not any(
                    self.grayscale_rule_applies_to_output(rule, n) for n in targets
                ):
                    continue
                source = rule.source_name
                if source not in raw_arrays:
                    raise ValueError(f"Mask source '{source}' is unavailable.")
                info = self.area_source_grid(source, raw_arrays[source].shape)
                if any(info[k] != reference[k] for k in spatial_keys):
                    raise ValueError(
                        f"Mask source '{source}' uses a different image grid or cropping."
                    )
                if (
                    known
                    and info["pixel_size_um"] is not None
                    and not np.isclose(info["pixel_size_um"], known[0], rtol=1e-6, atol=0)
                ):
                    raise ValueError(f"Mask source '{source}' has a different pixel size.")
                masks[source] = info
        signature = dict(
            background=dict(reference),
            background_input=base_sources[0],
            input_grids=inputs,
            mask_grids=masks,
            grid_format=2,
        )
        if check_saved and aa.regions:
            saved = aa.grid_signature
            if not saved:
                raise ValueError(
                    "These outlines have no recorded grid. Review them and use 'Use current grid', or clear and redraw them."
                )

            def migrate(info, name):
                if "spatial_rows" in info:
                    return info
                old = copy.deepcopy(
                    self.state.file_processing_settings[self.state.get_named_files()[name]]
                )
                old.manual_rows = ",".join(str(i + 1) for i in info.get("removed_rows", []))
                old.manual_columns = ",".join(str(i + 1) for i in info.get("removed_columns", []))
                if "pixel_size_um" in info:
                    old.pixel_size_um = (
                        "" if info["pixel_size_um"] is None else str(info["pixel_size_um"])
                    )
                return self.area_source_grid(name, info.get("shape", list(shape)), old)

            def compare(previous, current, name):
                try:
                    previous = migrate(previous, name)
                except (ValueError, KeyError, OSError) as exc:
                    raise ValueError(
                        "The saved grid could not be verified after preprocessing changed. Restore preprocessing, or review the outlines and use 'Use current grid'."
                    ) from exc
                for key in spatial_keys + ("pixel_size_um",):
                    if previous.get(key) != current.get(key):
                        raise ValueError(
                            "The image grid, cropping or calibration changed since these regions were drawn. Restore preprocessing, or review the outlines and use 'Use current grid'."
                        )

            compare(
                saved.get("background", {}),
                reference,
                saved.get("background_input", base_sources[0]),
            )
            for group, current in (("input_grids", inputs), ("mask_grids", masks)):
                for name, info in current.items():
                    if name in saved.get(group, {}):
                        compare(saved[group][name], info, name)
        px = (
            known[0]
            if known and all(v["pixel_size_um"] is not None for v in inputs.values())
            else None
        )
        return signature, px

    def area_analysis_description(self, result=None):
        """Describe the settings used for regional measurements."""
        aa = self.state.area_analysis_settings
        basis = (
            "modified values after low-value protection and conditional replacements"
            if aa.use_processed_values
            else "scaled input values before low-value protection and conditional replacements"
        )
        common = aa.common_pixels or aa.normalize_to_100
        return (
            f"Area analysis uses {basis}. "
            + (
                "All selected outputs use the same finite pixels and the union of their applicable masks. "
                if common
                else "Each output uses its own finite pixels and applicable masks. "
            )
            + (
                "Masked pixels are excluded. "
                if aa.exclude_masked
                else "Greyscale masks are not excluded. "
            )
            + "Real zeros are included. Pixel centres inside or on boundaries are selected; polygon and freehand paths use non-zero winding. "
            "Sample SD describes spatial variation, not measurement uncertainty; SD is unavailable for fewer than two pixels. "
            "Ratio-of-means counts and valid pixel-ratio counts are recorded separately. "
            + (
                "Relative composition refers only to the selected quantified elements, rescaled to 100%; scaled SD uses the region total as a fixed scaling factor. "
                if aa.normalize_to_100
                else "No normalization to 100% is applied. "
            )
            + "An optional linked detail view filters complete regions; viewport changes never clip their statistics. "
            "Analyse this zoom area explicitly creates a new region for the viewport. "
            "Physical areas require matching calibration for all map dependencies. These results are map averages; they do not quantify a summed EDS spectrum."
        )

    def get_base_display_settings(self, base_output_name: str) -> OutputDisplaySettings:
        """Look up the display settings for the area background."""
        return self.state.display_settings.get(
            base_output_name,
            OutputDisplaySettings(
                mode="Continuous",
                colormap="gray" if is_grayscale_name(base_output_name) else "viridis",
                colorbar_label=default_colorbar_label(base_output_name),
            ),
        )

    @staticmethod
    def resolve_area_region_color(region: AreaRegion, index: int) -> str:
        """Choose the outline colour for a region at this position in the list."""
        color = str(region.color or "").strip()
        if color and is_color_like(color):
            return color
        return DEFAULT_AREA_REGION_COLORS[index % len(DEFAULT_AREA_REGION_COLORS)]

    def get_area_normalization_names(self, selected_output_names: List[str]) -> List[str]:
        """The selected element maps whose means are rescaled to add up to 100 (greyscale images are left out)."""
        return [
            name
            for name in selected_output_names
            if name in self.state.get_named_files() and not is_grayscale_name(name)
        ]

    def compute_area_analysis(self, output_arrays, raw_arrays, settings=None):
        """Calculate counts, statistics and displayed values for each complete region."""
        aa = settings if settings is not None else self.state.area_analysis_settings
        ensure_unique_region_colors(aa.regions)
        names = list(dict.fromkeys(aa.selected_output_names))
        if not names:
            raise ValueError("Select at least one output for area analysis.")
        signature, px = self.area_grid_info(output_arrays, raw_arrays, aa)
        shape = output_arrays[aa.base_output_name].shape
        if not aa.regions:
            raise ValueError("Draw at least one region for area analysis.")
        units = {n: self.area_output_units(n) for n in names}
        ratios = {f"{n} / {d}": (n, d) for n, d in self.state.selected_ratios}
        normalization_names = (
            self.get_area_normalization_names(names) if aa.normalize_to_100 else []
        )
        if aa.normalize_to_100:
            if len(normalization_names) < 2:
                raise ValueError("Relative composition needs at least two selected elemental maps.")
            base_units = {units[n]["unit"] for n in normalization_names}
            if len(base_units) != 1 or not base_units.issubset({"at.%", "wt.%"}):
                raise ValueError(
                    "Relative composition requires quantified element maps with matching at.% or wt.% units and correct scale factors."
                )
        common_mode = aa.common_pixels or aa.normalize_to_100
        hidden, finite = {}, {}
        for name in names:
            sources = list(ratios[name]) if name in ratios else [name]
            mask = np.zeros(shape, dtype=bool)
            # A ratio uses the masks of both its inputs as well as its own mask.
            if aa.exclude_masked:
                for target in set([name] + self.area_input_names(name)):
                    part = self.build_combined_grayscale_mask(raw_arrays, output_name=target)
                    if part is not None:
                        if part.shape != shape:
                            raise ValueError(f"Mask for '{target}' has a different shape.")
                        mask |= part
            hidden[name] = mask
            good = np.ones(shape, dtype=bool)
            for source in sources:
                good &= np.isfinite(output_arrays[source])
            finite[name] = good
        union_hidden = np.logical_or.reduce(list(hidden.values()))
        common_finite = np.logical_and.reduce(list(finite.values()))
        results, seen = [], set()
        for index, region in enumerate(aa.regions):
            if not region.name.strip() or region.name.strip().casefold() in seen:
                raise ValueError("Each region needs its own non-empty name.")
            seen.add(region.name.strip().casefold())
            if not area_region_is_complete(region):
                raise ValueError(f"Region '{region.name}' has an invalid or zero-area outline.")
            pts = area_points_array(region.points)
            if (
                np.any(pts < -1e-8)
                or np.any(pts[:, 0] > shape[1] - 1 + 1e-8)
                or np.any(pts[:, 1] > shape[0] - 1 + 1e-8)
            ):
                raise ValueError(
                    f"Region '{region.name}' lies outside the current map. Edit it or restore the original grid."
                )
            selected = area_region_mask(region, shape)
            pixels = int(selected.sum())
            if pixels == 0:
                raise ValueError(f"Region '{region.name}' contains no pixel centres.")
            stats = {}
            common = selected & ~union_hidden & common_finite
            for name in names:
                excluded = union_hidden if common_mode else hidden[name]
                valid = common_finite if common_mode else finite[name]
                basis = selected & ~excluded & valid
                values = output_arrays[name]
                keep = basis & np.isfinite(values)
                a = values[keep]
                count = int(a.size)
                entry = dict(
                    pixels_used=count,
                    pixels_masked=int((selected & excluded).sum()),
                    pixels_empty=int((selected & ~excluded & ~valid).sum()),
                    pixels_undefined=int((basis & ~np.isfinite(values)).sum()),
                    mean=float(np.mean(a)) if count else None,
                    sd=float(np.std(a, ddof=1)) if count > 1 else None,
                    median=float(np.median(a)) if count else None,
                    min=float(a.min()) if count else None,
                    max=float(a.max()) if count else None,
                    normalized=None,
                    normalized_sd=None,
                    ratio_of_means=None,
                    ratio_pixels_used=0,
                    unit=units[name]["unit"],
                    used_area_um2=count * px**2 if px is not None else None,
                )
                if name in ratios:
                    num, den = ratios[name]
                    both = basis & np.isfinite(output_arrays[num]) & np.isfinite(output_arrays[den])
                    entry["ratio_pixels_used"] = int(both.sum())
                    if both.any():
                        den_mean = float(output_arrays[den][both].mean())
                        if den_mean != 0:
                            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                                ratio = float(output_arrays[num][both].mean() / den_mean)
                            if np.isfinite(ratio):
                                entry["ratio_of_means"] = ratio
                stats[name] = entry
            if normalization_names:
                means = [stats[n]["mean"] for n in normalization_names]
                if all(v is not None for v in means):
                    if any(v < 0 for v in means):
                        raise ValueError(
                            "Relative composition cannot use negative elemental means."
                        )
                    total = float(sum(means))
                    if total > 0:
                        for name in normalization_names:
                            entry = stats[name]
                            entry["normalized"] = 100 * entry["mean"] / total
                            # Scaled spatial SD, not uncertainty of a normalized composition.
                            entry["normalized_sd"] = (
                                100 * entry["sd"] / total if entry["sd"] is not None else None
                            )
            for name, entry in stats.items():
                if name in ratios:
                    entry.update(
                        value=entry["ratio_of_means"],
                        value_kind="ratio of means",
                        value_sd=None,
                        display_pixels_used=entry["ratio_pixels_used"],
                    )
                elif name in normalization_names:
                    entry.update(
                        value=entry["normalized"],
                        value_kind="normalised mean",
                        value_sd=entry["normalized_sd"],
                        display_pixels_used=entry["pixels_used"],
                    )
                else:
                    entry.update(
                        value=entry["mean"],
                        value_kind="mean",
                        value_sd=entry["sd"],
                        display_pixels_used=entry["pixels_used"],
                    )
                entry["display_area_um2"] = (
                    entry["display_pixels_used"] * px**2 if px is not None else None
                )
                entry["display_unit"] = (
                    "% of selected elements" if name in normalization_names else entry["unit"]
                )
            results.append(
                dict(
                    region_id=region.region_id,
                    name=region.name,
                    shape=normalize_area_shape(region.shape),
                    color=self.resolve_area_region_color(region, index),
                    points=pts.tolist(),
                    x_min=float(pts[:, 0].min()),
                    x_max=float(pts[:, 0].max()),
                    y_min=float(pts[:, 1].min()),
                    y_max=float(pts[:, 1].max()),
                    pixels=pixels,
                    area_um2=pixels * px**2 if px is not None else None,
                    common_pixels_used=int(common.sum()) if common_mode else None,
                    common_area_um2=int(common.sum()) * px**2
                    if common_mode and px is not None
                    else None,
                    stats=stats,
                )
            )
        return dict(
            base_output_name=aa.base_output_name,
            selected_output_names=names,
            array_shape=shape,
            source_manifest=source_manifest(self.state),
            source_decisions=copy.deepcopy(self.state.source_decisions),
            source_mode=self.state.source_mode,
            source_dataset_id=self.state.source_dataset_id,
            pixel_size_um_per_pixel=px,
            exclude_masked=aa.exclude_masked,
            masking_active=bool(union_hidden.any()),
            normalize_to_100=aa.normalize_to_100,
            normalization_names=normalization_names,
            common_pixels=common_mode,
            data_basis="Modified values" if aa.use_processed_values else "Scaled input values",
            units=units,
            grid_signature=signature,
            regions=results,
            plot_settings=dict(
                error_bars=aa.error_bars,
                title=aa.title,
                region_fill_opacity=aa.region_fill_opacity,
                legend_position=aa.legend_position,
                y_label=aa.y_label,
                right_y_label=aa.right_y_label,
            ),
        )
