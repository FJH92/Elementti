"""Prepare the figures embedded in reports."""

import copy
import io

import matplotlib.pyplot as plt

from elementti.settings import AreaRegion, OutputDisplaySettings

REPORT_IMAGE_DPI = 170


def area_report_image(engine, result, output_arrays=None, raw_arrays=None):
    """Render one matching map/chart pair from an existing result snapshot."""
    state = copy.deepcopy(engine.state)
    settings = state.area_analysis_settings
    settings.base_output_name = result["base_output_name"]
    settings.selected_output_names = list(result["selected_output_names"])
    settings.regions = [
        AreaRegion(
            name=r["name"],
            shape=r["shape"],
            color=r["color"],
            region_id=r["region_id"],
            points=copy.deepcopy(r["points"]),
        )
        for r in result["regions"]
    ]
    settings.use_processed_values = result["data_basis"] == "Modified values"
    for key, value in result.get("plot_settings", {}).items():
        if hasattr(settings, key):
            setattr(settings, key, value)
    from ..engine import ProcessingEngine

    frozen = ProcessingEngine(state)
    raw = frozen.load_raw_arrays() if raw_arrays is None else raw_arrays
    arrays = frozen.prepare_area_arrays(raw) if output_arrays is None else output_arrays
    bounds = result.get("viewport_bounds")
    buffer = io.BytesIO()
    before = set(plt.get_fignums())
    try:
        frozen.save_area_analysis_combined_figure(
            result,
            arrays,
            raw,
            buffer,
            dpi=REPORT_IMAGE_DPI,
            pixel_size_um=result["pixel_size_um_per_pixel"],
            view_bounds=bounds,
        )
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    scope = result.get("view_scope", "Overview; whole-region statistics")
    caption = (
        f"{scope}. Background: {result['base_output_name']}. "
        f"Regions: {', '.join(r['name'] for r in result['regions']) or 'none'}. "
        f"Outputs: {', '.join(result['selected_output_names'])}. Data basis: {result['data_basis']}."
    )
    return dict(
        title="Detail map and region comparison"
        if bounds is not None
        else "Map and region comparison",
        caption=caption,
        png=buffer.getvalue(),
    )


def output_report_image(engine, name, record):
    """Render the selected output for embedding in the report."""
    buffer = io.BytesIO()
    before = set(plt.get_fignums())
    try:
        engine.save_map_figure(
            record["outputs"][name],
            name,
            engine.state.display_settings.get(name, OutputDisplaySettings()),
            buffer,
            dpi=REPORT_IMAGE_DPI,
            mask_layers=engine.build_grayscale_mask_layers(record["raw"], output_name=name),
            add_scale_bar=engine.state.scale_bar_settings.enabled,
            pixel_size_um=engine.get_pixel_size_um_for_output(name)
            if engine.state.scale_bar_settings.enabled
            else None,
        )
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    return dict(
        png=buffer.getvalue(),
        caption=f"{name}. Map after scaling and numerical processing, with the selected colour scale and display masks.",
    )


def line_report_image(engine, record):
    """Render the marked map and profile for embedding in the report."""
    settings = engine.state.line_profile_settings
    # A background such as Grey can be loaded without being selected for export.
    arrays = dict(record["working"])
    arrays.update(record["outputs"])
    profile = engine.extract_line_profile_data(
        arrays,
        settings.base_output_name,
        settings.selected_output_names,
        settings.start_x,
        settings.start_y,
        settings.end_x,
        settings.end_y,
        settings.normalize_mode,
    )
    buffer = io.BytesIO()
    before = set(plt.get_fignums())
    try:
        engine.save_line_profile_combined_figure(
            profile,
            arrays,
            record["raw"],
            buffer,
            dpi=REPORT_IMAGE_DPI,
            add_scale_bar=engine.state.scale_bar_settings.enabled,
            pixel_size_um=engine.get_pixel_size_um_for_output(settings.base_output_name)
            if engine.state.scale_bar_settings.enabled
            else None,
        )
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
    return dict(
        png=buffer.getvalue(),
        caption=f"Line drawn on {settings.base_output_name} and its profile. "
        f"Outputs: {', '.join(settings.selected_output_names)}. Values: {settings.normalize_mode}.",
    )
