"""Write Excel workbooks with area results."""

import copy
import io
import os
import re
import tempfile
from datetime import datetime, timezone

import numpy as np
from matplotlib.colors import to_rgb

from elementti.metadata import APP_CITATION_TEXT, APP_NAME, APP_VERSION
from elementti.projects import project_dict
from elementti.reports.images import area_report_image
from elementti.sources import SourceVerificationError, source_key, source_mode_label


def add_excel_report_images(workbook, figures, scope):
    """Place the available figure images in the workbook."""
    from openpyxl.drawing.image import Image as ExcelImage
    from openpyxl.styles import Alignment, Font, PatternFill

    sheet = workbook.create_sheet("Figures")
    sheet.sheet_view.showGridLines = False
    for letter in "ABCDEFGHIJKLMNOP":
        sheet.column_dimensions[letter].width = 10
    sheet.merge_cells("A1:P1")
    cell = sheet["A1"]
    cell.value = "Maps and comparison charts"
    cell.font = Font(name="Arial", size=16, bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="20334B")
    sheet.row_dimensions[1].height = 32
    sheet.merge_cells("A2:P2")
    sheet["A2"] = scope
    sheet["A2"].font = Font(name="Arial", size=10)
    sheet.row_dimensions[2].height = 24
    row = 4
    for figure in figures:
        sheet.merge_cells(start_row=row, start_column=1, end_row=row, end_column=16)
        cell = sheet.cell(row, 1, figure["title"])
        cell.font = Font(name="Arial", size=12, bold=True)
        sheet.row_dimensions[row].height = 25
        sheet.merge_cells(start_row=row + 1, start_column=1, end_row=row + 1, end_column=16)
        cell = sheet.cell(row + 1, 1, figure["caption"])
        cell.data_type = "s"
        cell.font = Font(name="Arial", size=10)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        sheet.row_dimensions[row + 1].height = max(32, 14 * (len(figure["caption"]) // 135 + 1))
        image = ExcelImage(io.BytesIO(figure["png"]))
        scale = min(1.0, 1080 / image.width)
        image.width, image.height = image.width * scale, image.height * scale
        sheet.add_image(image, f"A{row + 2}")
        row += 4 + int(np.ceil(image.height / 20))


def write_area_excel_report(result, save_path, project_snapshot, figures=None):
    """Export the current chart's existing statistics, without reprocessing maps.

    openpyxl is imported only when an Excel report is requested.
    """
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
    except ImportError as exc:
        raise RuntimeError(
            "Excel reports require openpyxl. Install it in the Python environment "
            "used to run Elementti:\n\npython -m pip install openpyxl"
        ) from exc

    names = list(result.get("selected_output_names", []))
    regions = result.get("regions", [])
    if not names or not regions:
        raise ValueError("An Excel report needs at least one displayed output and one region.")
    if 2 + 2 * len(names) > 16384:
        raise ValueError("This comparison exceeds Excel's column limit. Select fewer outputs.")
    if len(names) * len(regions) + 6 > 1048576:
        raise ValueError("This report exceeds Excel's row limit. Export fewer regions or outputs.")
    for region in regions:
        for name in names:
            if name not in region.get("stats", {}):
                raise ValueError(f"The result for '{name}' in '{region['name']}' is unavailable.")

    wb = Workbook()
    summary = wb.active
    summary.title = "Region comparison"
    details = wb.create_sheet("Detailed statistics")
    settings = wb.create_sheet("Analysis settings")
    navy, ink = "20334B", "172B42"
    thin = Side(style="thin", color="D8E1EC")
    font = Font(name="Arial", size=10, color=ink)
    scope = result.get("view_scope", "Overview; whole-region statistics")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    project_name = project_snapshot.get("output_options", {}).get("project_name", "").strip()
    wb.properties.creator = APP_NAME
    wb.properties.title = (
        project_name + " — " if project_name else ""
    ) + "Region composition report"
    wb.properties.description = f"{APP_NAME} {APP_VERSION}; {scope}; {result['data_basis']}."

    def put(ws, row, col, value):
        if row > 1048576:
            raise ValueError("Region outlines exceed Excel's row limit. Export fewer regions.")
        cell = ws.cell(row, col)
        if isinstance(value, (np.bool_, bool)):
            value = bool(value)
        elif isinstance(value, (np.integer, int)):
            value = int(value)
        elif isinstance(value, (np.floating, float)):
            value = float(value) if np.isfinite(value) else None
        if value is None:
            value = "n/a"
        if isinstance(value, str):
            value = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", value)
            if len(value) > 32767:
                raise ValueError(
                    "A report field exceeds Excel's text limit. Shorten its name or value."
                )
            cell.value = value
            cell.data_type = (
                "s"  # Names and expressions remain literal text, including leading '='.
            )
        else:
            cell.value = value
        cell.font = font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
        if value == "n/a":
            cell.alignment = Alignment(horizontal="right", vertical="center", indent=1)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cell.alignment = Alignment(horizontal="right", vertical="center", indent=1)
            cell.number_format = (
                "0"
                if isinstance(value, int)
                else "0.0000E+00"
                if value != 0 and (abs(value) < 0.001 or abs(value) >= 1e6)
                else "0.0000"
            )
        return cell

    def banner(ws, title, width):
        ws.sheet_view.showGridLines = False
        ws.sheet_properties.pageSetUpPr.fitToPage = False
        ws.page_setup.orientation = "landscape"
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=width)
        for col in range(1, width + 1):
            ws.cell(1, col).fill = PatternFill("solid", fgColor=navy)
        cell = put(ws, 1, 1, title)
        cell.font = Font(name="Arial", size=16, bold=True, color="FFFFFF")
        ws.row_dimensions[1].height = 32

    def note(ws, row, text, width, height=30):
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=width)
        put(ws, row, 1, text)
        ws.row_dimensions[row].height = height

    def header(ws, row, labels):
        for col, label in enumerate(labels, 1):
            cell = put(ws, row, col, label)
            cell.fill = PatternFill("solid", fgColor=navy)
            cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = Border(bottom=thin)
        ws.row_dimensions[row].height = 42

    def record(ws, row, values):
        for col, value in enumerate(values, 1):
            cell = put(ws, row, col, value)
            cell.border = Border(bottom=thin)
            if row % 2:
                cell.fill = PatternFill("solid", fgColor="F3F6FA")
        ws.row_dimensions[row].height = 30

    def region_marker(cell, region):
        rgb = to_rgb(region["color"])
        exact = "".join(f"{round(channel * 255):02X}" for channel in rgb)
        tint = "".join(f"{round((0.88 + 0.12 * channel) * 255):02X}" for channel in rgb)
        cell.fill = PatternFill("solid", fgColor=tint)
        cell.border = Border(left=Side(style="medium", color=exact), bottom=thin)
        cell.font = Font(name="Arial", size=10, bold=True, color=ink)

    # A compact comparison: one row per region, paired value/spatial-SD columns
    # for each displayed output, with that output's own unit in the group header.
    end = 2 + 2 * len(names)
    banner(summary, wb.properties.title, end)
    note(summary, 2, f"{APP_NAME} {APP_VERSION}  |  {stamp}  |  {scope}", end)
    note(
        summary,
        3,
        f"Background: {result['base_output_name']}  |  Data basis: {result['data_basis']}  |  "
        f"Shared valid pixels: {'Yes' if result['common_pixels'] else 'No'}",
        end,
    )
    note(
        summary,
        4,
        "Normalized to 100% over: " + ", ".join(result["normalization_names"])
        if result["normalization_names"]
        else "Normalization to 100%: off.",
        end,
    )
    note(
        summary,
        5,
        "Values match the chart, including ratio-of-means and normalized means. SD describes spatial variation, "
        "not measurement uncertainty; scaled spatial SD uses the normalization total as a fixed factor. "
        "n/a means unavailable, not zero.",
        end,
        45,
    )
    note(
        summary,
        6,
        "Detail exports retain complete-region statistics, including pixels outside the viewport."
        if "Detail" in scope
        else "Selected pixels count the full drawn region; used pixel counts are in Detailed statistics.",
        end,
    )
    header(summary, 7, ["Region", "Selected pixels"] + [""] * (end - 2))
    header(summary, 8, ["", ""] + [""] * (end - 2))
    summary.merge_cells("A7:A8")
    summary.merge_cells("B7:B8")
    for i, name in enumerate(names):
        col = 3 + 2 * i
        entry = regions[0]["stats"][name]
        summary.merge_cells(start_row=7, start_column=col, end_row=7, end_column=col + 1)
        group = put(summary, 7, col, f"{name} ({entry['display_unit']})")
        group.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
        group.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        value_label = {
            "mean": "Mean",
            "normalised mean": "Relative mean",
            "ratio of means": "Ratio of means",
        }.get(entry["value_kind"], "Value")
        for offset, label in enumerate(
            (
                value_label,
                "Scaled spatial SD" if name in result["normalization_names"] else "Spatial SD",
            )
        ):
            cell = put(summary, 8, col + offset, label)
            cell.font = Font(name="Arial", size=10, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row, region in enumerate(regions, 9):
        values = [region["name"], region["pixels"]]
        for name in names:
            entry = region["stats"][name]
            values.extend([entry["value"], entry["value_sd"]])
        record(summary, row, values)
        region_marker(summary.cell(row, 1), region)
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 18
    for col in range(3, end + 1):
        summary.column_dimensions[get_column_letter(col)].width = 20
    summary.freeze_panes = "C9"
    summary.print_title_rows = "1:8"
    summary.print_area = f"A1:{get_column_letter(end)}{summary.max_row}"

    # One flat, filterable record for each region/output; raw statistics and
    # plotted statistics remain separate, especially for ratios and normalization.
    labels = [
        "Region",
        "Output",
        "Displayed unit",
        "Displayed value",
        "Displayed kind",
        "Displayed spatial SD",
        "Displayed pixels used",
        "Input unit",
        "Mean",
        "Sample SD",
        "Median",
        "Minimum",
        "Maximum",
        "Pixel-statistics pixels used",
        "Pixels in region",
        "Masked pixels left out",
        "Empty / nonfinite pixels",
        "Undefined pixel ratios",
        "Ratio of means",
        "Ratio-of-means pixels used",
        "Relative mean (%)",
        "Scaled spatial SD",
        "Selected area (µm²)",
        "Pixel-statistics area (µm²)",
        "Displayed used area (µm²)",
        "Region shape",
        "Region color",
        "Region ID",
    ]
    banner(details, "Detailed region statistics", 8)
    note(details, 2, scope + "  |  " + result["data_basis"], 8)
    note(
        details,
        3,
        "Mean, sample SD, median, minimum and maximum describe finite pixel values. For ratios these are pixel-ratio "
        "statistics; the chart displays the separate ratio of region means.",
        8,
        35,
    )
    note(
        details,
        4,
        "SD uses n−1 and is unavailable below two pixels. It describes spatial variation. Real zeros are included. "
        "Physical areas require calibration; n/a indicates unavailable values.",
        8,
        35,
    )
    header(details, 6, labels)
    row = 7
    for region in regions:
        for name in names:
            e = region["stats"][name]
            record(
                details,
                row,
                [
                    region["name"],
                    name,
                    e["display_unit"],
                    e["value"],
                    e["value_kind"],
                    e["value_sd"],
                    e["display_pixels_used"],
                    e["unit"],
                    e["mean"],
                    e["sd"],
                    e["median"],
                    e["min"],
                    e["max"],
                    e["pixels_used"],
                    region["pixels"],
                    e["pixels_masked"],
                    e["pixels_empty"],
                    e["pixels_undefined"],
                    e["ratio_of_means"],
                    e["ratio_pixels_used"],
                    e["normalized"],
                    e["normalized_sd"],
                    region["area_um2"],
                    e["used_area_um2"],
                    e["display_area_um2"],
                    region["shape"],
                    region["color"],
                    region["region_id"],
                ],
            )
            region_marker(details.cell(row, 1), region)
            row += 1
    for col in range(1, len(labels) + 1):
        details.column_dimensions[get_column_letter(col)].width = (
            24 if col in (1, 2, 3, 5, 8, 28) else 20
        )
    details.freeze_panes = "C7"
    details.auto_filter.ref = f"A6:AB{details.max_row}"
    details.print_title_rows = "1:6"

    banner(settings, "Analysis settings and source records", 4)
    note(settings, 2, f"{APP_NAME} {APP_VERSION}  |  {stamp}  |  {scope}", 4)
    note(
        settings,
        3,
        "This is a saved snapshot. Changing cells does not rerun Elementti. The source records and processing settings "
        "below explain the exported values.",
        4,
        35,
    )
    note(
        settings,
        4,
        "Region coordinates use the original map's pixel coordinates. Two-corner shapes store opposite corners; "
        "polygon and freehand shapes store every outline point in order.",
        4,
        35,
    )
    header(settings, 6, ["Section", "Setting", "Value / X", "Explanation / Y"])
    row = 7

    def setting(section, key, value, explanation=""):
        nonlocal row
        if isinstance(value, (bool, np.bool_)):
            value = "Yes" if value else "No"
        record(settings, row, [section, key, value, explanation])
        row += 1

    for key, value in [
        ("Project", project_name or "Untitled"),
        ("Version", APP_VERSION),
        ("Generated", stamp),
        ("View scope", scope),
        ("Background", result["base_output_name"]),
        ("Data basis", result["data_basis"]),
        ("Rows", result["array_shape"][0]),
        ("Columns", result["array_shape"][1]),
        ("Pixel size (µm/pixel)", result["pixel_size_um_per_pixel"]),
        ("Shared valid pixels", result["common_pixels"]),
        ("Exclude masked pixels", result["exclude_masked"]),
        ("Excluded mask pixels present", result["masking_active"]),
        ("Normalize to 100%", result["normalize_to_100"]),
        ("Region selection", result.get("region_selection", "All regions")),
    ]:
        setting("Report", key, value)
    for key, value in zip(
        ("View X minimum", "View X maximum", "View Y minimum", "View Y maximum"),
        result.get("viewport_bounds", []),
    ):
        setting(
            "Detail viewport", key, value, "View only; complete regions are used for statistics."
        )
    for i, name in enumerate(names, 1):
        setting("Displayed outputs", str(i), name, result["units"][name]["unit"])
        unit = result["units"][name]
        if unit.get("warning"):
            setting("Unit notes", name, unit["warning"])
    for file in project_snapshot.get("files", []):
        section = "Source: " + (file.get("name") or file["file_name"])
        setting(section, "File", file["file_name"], file["path"])
        for key, value in file.get("settings", {}).items():
            setting(section, key.replace("_", " ").capitalize(), value)

    def flatten(section, value, key=""):
        if isinstance(value, dict):
            for child, item in value.items():
                flatten(section, item, (key + " / " if key else "") + str(child).replace("_", " "))
        elif isinstance(value, list):
            if not value:
                setting(section, key, "None")
            for i, item in enumerate(value, 1):
                flatten(section, item, f"{key} / {i}")
        else:
            setting(section, key, value)

    provenance = project_snapshot.get("source_provenance", {})
    setting("Source verification", "Dataset mode", source_mode_label(provenance.get("mode", "new")))
    setting("Source verification", "Dataset ID", provenance.get("dataset_id", "Not recorded"))
    for source_record in project_snapshot.get("source_manifest", []):
        section = "Fingerprint: " + source_record.get("name", source_record.get("file_name", ""))
        fingerprint_labels = {
            "file_name": "File",
            "sha256": "SHA-256",
            "size_bytes": "Bytes read",
            "loaded_utc": "Read at (UTC)",
            "verification": "Verification",
            "baseline_kind": "Baseline origin",
        }
        for key in (
            "file_name",
            "sha256",
            "size_bytes",
            "loaded_utc",
            "verification",
            "baseline_kind",
        ):
            setting(section, fingerprint_labels[key], source_record.get(key, "Not recorded"))
    for i, event in enumerate(provenance.get("decisions", []), 1):
        decision_labels = {
            "action": "Decision",
            "time_utc": "Recorded at (UTC)",
            "map": "Map",
            "file": "Current file",
            "previous_file": "Previous file",
            "previous_sha256": "Previous SHA-256",
            "current_sha256": "Current SHA-256",
            "reason": "Reason",
            "project": "Source project",
        }
        for key, value in event.items():
            setting(
                f"Source decision {i}",
                decision_labels.get(key, key.replace("_", " ")),
                value.replace("_", " ").capitalize()
                if key == "action" and isinstance(value, str)
                else value,
            )
    flatten("Processing configuration", project_snapshot.get("masking_and_noise_settings", {}))
    flatten("Chart settings", result.get("plot_settings", {}))
    for ratio in project_snapshot.get("selected_ratios", []):
        name = f"{ratio['numerator']} / {ratio['denominator']}"
        if name in names:
            setting(
                "Derived outputs",
                name,
                "Ratio of region means",
                "Pixel-ratio statistics are recorded separately.",
            )
    for formula in project_snapshot.get("selected_formulas", []):
        if formula["name"] in names:
            setting(
                "Derived outputs",
                formula["name"],
                formula["expression"],
                "Formula evaluated on the chosen data basis before averaging.",
            )
    for region in regions:
        section = "Region: " + region["name"]
        for key in (
            "region_id",
            "shape",
            "color",
            "pixels",
            "area_um2",
            "x_min",
            "x_max",
            "y_min",
            "y_max",
        ):
            setting(section, key.replace("_", " "), region[key])
        for i, (x, y) in enumerate(region["points"], 1):
            setting(section, f"Outline point {i} (X, Y)", x, y)
    setting(
        "Interpretation",
        "SD",
        "Sample SD describes spatial variation, not measurement uncertainty.",
    )
    setting(
        "Interpretation",
        "Relative composition",
        "Proportions of the selected quantified elements only; rescaled to 100%.",
    )
    setting(
        "Interpretation",
        "Area result",
        "Map averages; not quantification of a summed EDS spectrum.",
    )
    setting("Citation", "Elementti", APP_CITATION_TEXT)
    for col, width in zip("ABCD", (32, 38, 52, 72)):
        settings.column_dimensions[col].width = width
    # Source paths and scientific notes need more room than numerical records.
    for row_index in range(7, settings.max_row + 1):
        longest = max(
            len(str(settings.cell(row_index, col).value or "")) / width
            for col, width in ((1, 32), (2, 38), (3, 52), (4, 72))
        )
        settings.row_dimensions[row_index].height = max(30, 15 * (int(longest) + 1))
    settings.freeze_panes = "C7"
    settings.auto_filter.ref = f"A6:D{settings.max_row}"
    settings.print_title_rows = "1:6"
    if figures:
        add_excel_report_images(wb, figures, scope)
    for ws in wb:
        ws.sheet_properties.tabColor = navy
        ws.sheet_view.zoomScale = 90
    # An interrupted write must not truncate an existing report.
    destination = os.path.abspath(os.fspath(save_path))
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=".elementti_report_", suffix=".xlsx", dir=os.path.dirname(destination)
        )
        os.close(descriptor)
        wb.save(temporary)
        os.replace(temporary, destination)
        temporary = None
    finally:
        wb.close()
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass
    return destination


class ExcelExports:
    """Export the regional results and analysis settings to a workbook."""

    def save_area_analysis_excel(
        self, result, save_path, project_snapshot=None, output_arrays=None, raw_arrays=None
    ):
        """Assemble the project snapshot and figures for the area workbook."""
        snapshot = (
            copy.deepcopy(project_dict(self.state))
            if project_snapshot is None
            else project_snapshot
        )
        snapshot = copy.deepcopy(snapshot)
        if "source_manifest" in result:
            snapshot["source_manifest"] = copy.deepcopy(result["source_manifest"])
            snapshot["source_provenance"] = dict(
                schema_version=1,
                mode=result.get("source_mode", self.state.source_mode),
                dataset_id=result.get("source_dataset_id", self.state.source_dataset_id),
                decisions=copy.deepcopy(result.get("source_decisions", [])),
            )
            for record in result["source_manifest"]:
                current = self.state.source_fingerprints.get(source_key(record["path"]))
                if (
                    current
                    and record.get("sha256")
                    and current["sha256"].lower() != record["sha256"].lower()
                ):
                    raise SourceVerificationError(
                        "These cached results use an earlier source-file snapshot. Reload and recalculate the maps before exporting."
                    )
        figure = area_report_image(self, result, output_arrays, raw_arrays)
        return write_area_excel_report(result, save_path, snapshot, figures=[figure])
