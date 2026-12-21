"""Describe the processing steps and results in Word."""

import os
from datetime import datetime
from typing import List

import numpy as np

from elementti.geometry import format_area_um2
from elementti.masking import threshold_mask
from elementti.metadata import APP_CITATION_TEXT, APP_DEVELOPER_TEXT, APP_NAME
from elementti.numbers import parse_float_user_text
from elementti.reports.document import _dx_run, _DxDoc, _md, _mf, _mt
from elementti.reports.images import area_report_image, line_report_image, output_report_image
from elementti.settings import (
    FileReadSettings,
    OutputDisplaySettings,
    normalize_conditional_operator,
    normalize_grayscale_condition,
)
from elementti.sources import source_manifest, source_mode_label


def write_source_provenance_docx(doc, engine):
    """Record the source checks and review decisions in the document."""
    state = engine.state
    doc.heading(2, "Source file verification")
    doc.para("Dataset mode: " + source_mode_label(state.source_mode) + ".")
    doc.para("Dataset ID: " + state.source_dataset_id)
    rows = [["Map", "Source file", "Verification", "Bytes read"]]
    records = source_manifest(state)
    for source in records:
        rows.append(
            [
                source["name"],
                source["file_name"],
                source["verification"],
                str(source.get("size_bytes", "not recorded")),
            ]
        )
    doc.table(rows, [1000, 3300, 3600, 1800])
    for source in records:
        doc.para(source["name"] + " — SHA-256", keep_next=True)
        doc.para(
            _dx_run(source.get("sha256", "Not recorded"), font="Consolas", size=16),
            keep_next=bool(source.get("loaded_utc")),
        )
        if source.get("loaded_utc"):
            doc.para("Read at " + source["loaded_utc"])
    if state.source_decisions:
        doc.heading(2, "Source decisions")
        for event in state.source_decisions:
            doc.para(
                f"{event.get('time_utc', '')}: {event.get('action', '').replace('_', ' ')} — "
                f"{event.get('map', '')}, {event.get('file', '')}.",
                keep_next=True,
            )
            doc.para(
                event.get("reason", ""),
                keep_next=bool(event.get("previous_sha256") or event.get("current_sha256")),
            )
            if event.get("previous_sha256"):
                doc.para(
                    _dx_run(
                        "Previous SHA-256: " + event["previous_sha256"], font="Consolas", size=16
                    ),
                    keep_next=bool(event.get("current_sha256")),
                )
            if event.get("current_sha256"):
                doc.para(
                    _dx_run("Current SHA-256: " + event["current_sha256"], font="Consolas", size=16)
                )


REPORT_FILE_NAME = "Detailed explanations"


def _n(value, digits=6) -> str:
    """A number as it should read in the report."""
    if value is None:
        return "none"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "none"
    if v == 0:
        return "0"
    return f"{v:.{digits}g}"


def _pct(count, total) -> str:
    return (
        f"{count} of {total} pixels ({100.0 * count / total:.2f} %)" if total else f"{count} pixels"
    )


def run_record(engine) -> dict:
    """What each step did in this run, recalculated with Elementti's own functions, for the report."""
    st = engine.state
    raw = engine.load_raw_arrays()
    ms = st.masking_and_noise_settings

    low_counts = {}
    if ms.enabled and ms.low_value_enabled:
        for name, arr in raw.items():
            rule = ms.low_value_by_name.get(name)
            if rule and rule.enabled and str(rule.floor).strip():
                floor = parse_float_user_text(str(rule.floor).strip(), "Low-value floor")
                low_counts[name] = (
                    int(np.count_nonzero(threshold_mask(arr, "below", floor))),
                    floor,
                    int(arr.size),
                )
    protected = engine.apply_low_value_protection(raw)

    conditional_counts = []  # the same rules, in the same order, counting the pixels each one sets
    if ms.enabled and ms.conditional_enabled:
        work = {name: np.array(arr, copy=True) for name, arr in protected.items()}
        for rule in ms.conditional_rules:
            if not rule.enabled:
                continue
            source, target = (
                work[rule.condition_source_name.strip()],
                work[rule.target_name.strip()],
            )
            op = normalize_conditional_operator(rule.condition_operator)
            a = parse_float_user_text(rule.value_a.strip(), "Value A")
            if op == "between":
                b = parse_float_user_text(rule.value_b.strip(), "Value B")
                cond = threshold_mask(source, op, a, b)
            else:
                cond = threshold_mask(source, "above" if op == "above" else "below", a)
            target[cond] = parse_float_user_text(
                rule.replacement_value.strip(), "Replacement value"
            )
            conditional_counts.append((rule, int(np.count_nonzero(cond)), int(source.size)))
    working = engine.apply_processing_rules(raw)

    mask_counts = []
    if ms.enabled and ms.grayscale_enabled:
        for idx, rule in enumerate([r for r in ms.grayscale_rules if r.enabled], start=1):
            mask = engine.build_grayscale_rule_mask(raw, rule, idx)
            mask_counts.append((rule, int(np.count_nonzero(mask)), int(mask.size)))

    outputs = engine.build_output_arrays(raw, working)
    stats = {}
    for name, arr in outputs.items():
        mask = engine.build_combined_grayscale_mask(raw, output_name=name)
        visible = engine.get_visible_finite_values(arr, mask=mask)
        stats[name] = {
            "shape": arr.shape,
            "empty": int(np.count_nonzero(~np.isfinite(arr))),
            "masked": int(np.count_nonzero(mask)) if mask is not None else 0,
            "min": float(np.min(visible)) if visible.size else None,
            "max": float(np.max(visible)) if visible.size else None,
        }
    return {
        "raw": raw,
        "working": working,
        "outputs": outputs,
        "low": low_counts,
        "conditional": conditional_counts,
        "masks": mask_counts,
        "stats": stats,
    }


def _condition_text(source, condition, a, b) -> str:
    condition = normalize_grayscale_condition(condition)
    if condition == "between":
        return f"{source} between {a} and {b} (inclusive)"
    if condition == "outside":
        return f"{source} below {min(float(a), float(b)):g} or above {max(float(a), float(b)):g}"
    if condition == "above":
        return f"{source} at or above {a}"
    return f"{source} at or below {a}"


def _rows_text(text: str) -> str:
    text = str(text or "").strip()
    return text if text else "none"


def methods_paragraph(engine, record) -> str:
    """A plain description of this run that can be adapted for the methods section of a paper."""
    st = engine.state
    names = st.get_ordered_names()
    parts = [
        f"The SEM-EDS elemental maps ({', '.join(names)}) were exported as CSV files and processed with "
        f"{APP_NAME} [ref]."
    ]
    scales = {}
    for path in st.selected_file_paths:
        s = st.file_processing_settings.get(path, FileReadSettings())
        scales.setdefault(str(s.scale_factor).strip(), []).append(
            st.renamed_names_by_path.get(path, "")
        )
    removed = {
        _rows_text(st.file_processing_settings.get(p, FileReadSettings()).manual_rows)
        for p in st.selected_file_paths
    }
    if removed != {"none"}:
        parts.append("Header rows were removed before the values were read.")
    scale_texts = [f"{', '.join(v)} by {k}" for k, v in scales.items() if k not in ("1", "1.0")]
    if scale_texts:
        parts.append(
            "The values were multiplied by a scale factor (" + "; ".join(scale_texts) + ")."
        )
    for name, (count, floor, total) in record["low"].items():
        parts.append(
            f"Values of {name} at or below {floor:g} were set to {floor:g} to avoid unstable ratios "
            f"({100.0 * count / total:.2f} % of the pixels)."
        )
    for rule, count, total in record["conditional"]:
        op = normalize_conditional_operator(rule.condition_operator)
        cond = (
            f"between {rule.value_a} and {rule.value_b}"
            if op == "between"
            else f"at or {'above' if op == 'above' else 'below'} {rule.value_a}"
        )
        parts.append(
            f"Where {rule.condition_source_name} was {cond}, {rule.target_name} was set to "
            f"{rule.replacement_value} ({100.0 * count / total:.2f} % of the pixels)."
        )
    if st.selected_ratios:
        parts.append(
            "Ratio maps ("
            + ", ".join(f"{n}/{d}" for n, d in st.selected_ratios)
            + ") were calculated pixel "
            "by pixel; pixels where the ratio was not a finite number (for example a division by zero) were left blank."
        )
    if st.selected_formulas:
        parts.append(
            "Calculated maps were made pixel by pixel with the formulas "
            + "; ".join(f"{f.name} = {f.expression}" for f in st.selected_formulas)
            + "."
        )
    for rule, count, total in record["masks"]:
        target = (
            "all maps"
            if rule.target_output_name.strip() in ("", "All outputs")
            else rule.target_output_name
        )
        parts.append(
            f"In the figures of {target}, pixels with {_condition_text(rule.source_name, rule.condition, rule.value_a, rule.value_b)} "
            f"were masked ({100.0 * count / total:.2f} % of the pixels); masked pixels were excluded from the colour "
            "scale but not removed from the data."
        )
    if st.line_profile_settings.enabled:
        lp = st.line_profile_settings
        parts.append(
            f"A line profile of {', '.join(lp.selected_output_names)} was taken along a straight line on the "
            f"{lp.base_output_name} map, using the nearest pixel at steps of about one pixel"
            + (
                ""
                if lp.normalize_mode.strip().lower() == "raw values"
                else f" ({lp.normalize_mode.lower()})"
            )
            + "."
        )
    if st.area_analysis_settings.enabled:
        parts.append(engine.area_analysis_description())
    return " ".join(p for p in parts if p)


def write_explanations_docx(engine, path: str, written_files: List[str]) -> str:
    """Write the analysis description, result tables and figures to a Word file."""
    st = engine.state
    record = run_record(engine)
    doc = _DxDoc()
    title = (
        f"{st.project_name.strip()}: detailed explanations"
        if st.project_name.strip()
        else "Detailed explanations"
    )
    doc.para(title, style="Title")
    doc.para(
        f"{APP_NAME}, {datetime.now().strftime('%d %B %Y')}"
        + (", demo data" if st.sample_data_mode == "demo" else ""),
        style="Subtitle",
    )
    doc.para(
        "This document explains every step that turned the CSV files into the figures and files of this run, with "
        "the settings used and what each step changed. Section 10 is a short description of the run that can be "
        "adapted for the methods section of a paper."
    )

    # 1. outputs
    doc.heading(1, "1  What was made")
    rows = [["Output", "Type", "Definition", "Data minimum", "Data maximum", "Empty pixels"]]
    for name in st.get_output_names():
        if name in st.selected_maps:
            kind, definition = "Map", "the values of the file"
        elif any(f"{n} / {d}" == name for n, d in st.selected_ratios):
            kind, definition = "Ratio", name.replace(" / ", " ÷ ")
        else:
            kind = "Formula"
            definition = next(
                (f.expression for f in st.selected_formulas if f.name.strip() == name), ""
            )
        s = record["stats"].get(name, {})
        rows.append(
            [name, kind, definition, _n(s.get("min")), _n(s.get("max")), str(s.get("empty", 0))]
        )
    doc.table(
        rows,
        [1500, 900, 2900, 1400, 1400, 1300],
        align=["left", "left", "left", "right", "right", "right"],
    )
    doc.para(
        "Data minimum and maximum are those of the visible pixels (masked and empty pixels are left out); they set "
        "the colour scale when no display limits were typed."
    )

    # 2. files
    doc.heading(1, "2  Files and preprocessing")
    rows = [
        [
            "Name",
            "File",
            "Rows removed",
            "Columns removed",
            "Scale factor",
            "Pixel size (µm)",
            "Map size",
        ]
    ]
    for file_path in st.selected_file_paths:
        name = st.renamed_names_by_path.get(file_path, "")
        s = st.file_processing_settings.get(file_path, FileReadSettings())
        shape = record["raw"].get(name, np.zeros((0, 0))).shape
        rows.append(
            [
                name,
                os.path.basename(file_path),
                _rows_text(s.manual_rows),
                _rows_text(s.manual_columns),
                str(s.scale_factor),
                str(s.pixel_size_um).strip() or "not given",
                f"{shape[0]} × {shape[1]}",
            ]
        )
    doc.table(rows, [1100, 2300, 1300, 1300, 1000, 1200, 1200])
    write_source_provenance_docx(doc, engine)
    doc.lead(
        "The listed rows and columns (numbered from 1) were removed, every remaining cell was read as a number (an empty "
        "cell becomes an empty pixel), and every value was multiplied by the scale factor of its file:"
    )
    doc.math(_mt("value used = value in the file × scale factor"))
    doc.para("Every threshold and value in the following sections refers to these scaled values.")

    # 3. processing order and rules
    doc.heading(1, "3  Low-value protection and conditional replacement")
    doc.para(
        "These two steps change the values, in this order, before the ratios and formulas are calculated. The "
        "processed CSV files contain the values after these steps."
    )
    doc.heading(2, "Low-value protection")
    if record["low"]:
        doc.lead("In each map listed, every value at or below the minimum was set to the minimum:")
        doc.math(_mt("if value ≤ minimum:   value = minimum"))
        rows = [["Map", "Minimum", "Pixels changed"]]
        for name, (count, floor, total) in record["low"].items():
            rows.append([name, _n(floor), _pct(count, total)])
        doc.table(rows, [2000, 1600, 4000])
    else:
        doc.para("Not used in this run.")
    doc.heading(2, "Conditional replacement")
    if record["conditional"]:
        doc.para(
            "Each rule was applied in this order; a later rule sees the values changed by an earlier one. The limits "
            "are included (above A means value ≥ A, below A means value ≤ A, between A and B means A ≤ value ≤ B)."
        )
        rows = [["Rule", "Condition", "Then", "Pixels changed"]]
        for i, (rule, count, total) in enumerate(record["conditional"], start=1):
            op = normalize_conditional_operator(rule.condition_operator)
            cond = (
                f"{rule.condition_source_name} between {rule.value_a} and {rule.value_b}"
                if op == "between"
                else f"{rule.condition_source_name} {op} {rule.value_a}"
            )
            rows.append(
                [str(i), cond, f"{rule.target_name} = {rule.replacement_value}", _pct(count, total)]
            )
        doc.table(rows, [600, 3000, 2200, 3500])
    else:
        doc.para("Not used in this run.")

    # 4. ratios and formulas
    doc.heading(1, "4  Ratios and formulas")
    if st.selected_ratios or st.selected_formulas:
        doc.lead(
            "Ratios and formulas were calculated pixel by pixel from the values after section 3:"
        )
        doc.math(_mt("ratio") + _mt(" = ") + _mf(_mt("numerator"), _mt("denominator")))
        for num, den in st.selected_ratios:
            doc.bullet(
                f"{num} / {den}: {record['stats'].get(f'{num} / {den}', {}).get('empty', 0)} empty pixels."
            )
        for f in st.selected_formulas:
            doc.bullet(
                f"{f.name} = {f.expression}: {record['stats'].get(f.name.strip(), {}).get('empty', 0)} empty pixels."
            )
        doc.para(
            "A result that is not a finite number (a division by zero, the logarithm of zero or of a negative number) "
            "becomes an empty pixel: blank in the figures and nan in the CSV files."
        )
    else:
        doc.para("No ratios or formulas in this run.")

    # 5. masks
    doc.heading(1, "5  Greyscale masking")
    if record["masks"]:
        doc.para(
            "Masking hides pixels in the figures, drawn in the mask colour; it does not change any value, CSV "
            "file, ratio or formula. Each rule tested the scaled values of its source image (before section 3)."
        )
        rows = [["Rule", "Masked where", "Applied to", "Colour", "Pixels masked"]]
        for i, (rule, count, total) in enumerate(record["masks"], start=1):
            rows.append(
                [
                    str(i),
                    _condition_text(rule.source_name, rule.condition, rule.value_a, rule.value_b),
                    rule.target_output_name or "All outputs",
                    rule.color or "white",
                    _pct(count, total),
                ]
            )
        doc.table(rows, [600, 3100, 1500, 1000, 3100])
        doc.para(
            "A pixel is hidden in an output when any rule for that output masks it, and masked pixels are left out of "
            "the data minimum and maximum."
        )
    else:
        doc.para("Not used in this run.")

    # 6. display
    doc.heading(1, "6  Colour scales")
    rows = [["Output", "Scale", "Colours", "Range shown", "Colour bar"]]
    for name in st.get_output_names():
        s = st.display_settings.get(name, OutputDisplaySettings())
        stats = record["stats"].get(name, {})
        if s.mode == "Manual bins":
            scale, colours = f"bins {s.bins}", s.bin_colors
            shown = "the bins"
        else:
            scale, colours = "continuous", s.colormap
            low = s.display_min.strip() or f"{_n(stats.get('min'))} (data)"
            high = s.display_max.strip() or f"{_n(stats.get('max'))} (data)"
            shown = f"{low} to {high}"
        rows.append(
            [name, scale, colours, shown, f"{s.colorbar_side}; {s.colorbar_label.strip() or name}"]
        )
    doc.table(rows, [1500, 2100, 1900, 2400, 1900])
    doc.lead(
        "Continuous scale: each value gets the colour at its position between the lower and upper limit; values "
        "beyond a typed limit get the end colour, and that end of the colour bar is labelled with ≤ or ≥:"
    )
    doc.math(
        _mt("position")
        + _mt(" = ")
        + _mf(_mt("value − lower limit"), _mt("upper limit − lower limit"))
    )
    doc.para(
        "Manual bins: a value gets the colour of the interval boundary(k) ≤ value < boundary(k + 1); values below the "
        "first boundary get the first colour and values at or above the last boundary the last colour."
    )

    for name in st.get_output_names():
        figure = output_report_image(engine, name, record)
        doc.picture(figure["png"], figure["caption"])

    # 7. scale bars
    doc.heading(1, "7  Scale bars")
    if st.scale_bar_settings.enabled:
        rows = [["Output", "Pixel size (µm)", "Bar length", "Bar in pixels"]]
        for name in st.get_output_names():
            try:
                px = engine.get_pixel_size_um_for_output(name)
                info = engine.get_scale_bar_draw_info(record["outputs"][name].shape, px)
                rows.append(
                    [
                        name,
                        _n(px),
                        engine.format_scale_bar_label(info["length_um"]),
                        f"{info['length_px']:.1f}",
                    ]
                )
            except Exception as exc:
                rows.append([name, "", "not drawn", str(exc)])
        doc.table(rows, [2500, 1800, 2000, 2000])
        doc.para(
            ("The length was typed: " + st.scale_bar_settings.length_um + " µm. ")
            if st.scale_bar_settings.length_um.strip()
            else "The length was chosen automatically: a round value (1, 2, 5, 10, 15, 20, 30, 50 or 100 times a power of ten) "
            "close to 22.5 % of the map width. "
        )
        doc.math(
            _mt("bar in pixels")
            + _mt(" = ")
            + _mf(_mt("length in µm"), _mt("pixel size in µm per pixel"))
        )
    else:
        doc.para("No scale-bar figures in this run.")

    # 8. line profile
    doc.heading(1, "8  Line profile")
    lp = st.line_profile_settings
    if lp.enabled and None not in (lp.start_x, lp.start_y, lp.end_x, lp.end_y):
        length = float(np.hypot(lp.end_x - lp.start_x, lp.end_y - lp.start_y))
        points = max(int(np.ceil(length)) + 1, 2)
        try:
            px = engine.get_pixel_size_um_for_output(lp.base_output_name)
        except Exception:
            px = None
        doc.para(
            f"Map: {lp.base_output_name}. Line from ({lp.start_x:.1f}, {lp.start_y:.1f}) to ({lp.end_x:.1f}, "
            f"{lp.end_y:.1f}) pixels, {length:.2f} pixels long"
            + (f" ({engine.format_line_length_label(length * px)})" if px else "")
            + f", sampled at {points} equally spaced points; at each point the nearest pixel was used."
        )
        doc.math(
            [
                _mt("L = ")
                + f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{_mt("Δx² + Δy²")}</m:e></m:rad>',
                _mt("points = ") + _md(_mt("L"), beg="⌈", end="⌉") + _mt(" + 1"),
            ]
        )
        doc.para(
            f"Outputs: {', '.join(lp.selected_output_names)}. Values: {lp.normalize_mode.lower()}"
            + (
                " (value − minimum) / (maximum − minimum) along the line."
                if lp.normalize_mode.strip().lower() == "normalize 0-1"
                else " (value / maximum along the line)."
                if lp.normalize_mode.strip().lower() == "normalize by maximum"
                else "."
            )
        )
        figure = line_report_image(engine, record)
        doc.picture(figure["png"], figure["caption"])
    else:
        doc.para("No line profile in this run.")

    # 9. area analysis
    doc.heading(1, "9  Area analysis")
    aa = st.area_analysis_settings
    if aa.enabled:
        area_arrays = engine.prepare_area_arrays(record["raw"])
        area_result = engine.compute_area_analysis(area_arrays, record["raw"])
        doc.para(engine.area_analysis_description(area_result))
        figure = area_report_image(engine, area_result, area_arrays, record["raw"])
        doc.picture(figure["png"], figure["caption"])
        if aa.detail_enabled:
            detail = engine.detail_area_result(area_result)
            figure = area_report_image(engine, detail, area_arrays, record["raw"])
            doc.picture(figure["png"], figure["caption"])
            x0, x1, y0, y1 = detail["viewport_bounds"]
            doc.para(
                f"The linked detail view used x = {x0:g} to {x1:g}, y = {y0:g} to {y1:g} in original image pixel coordinates. "
                f"Region selection: {aa.detail_region_mode}. Its chart included: "
                + ", ".join(r["name"] for r in detail["regions"])
                + ". These are whole-region statistics, including any pixels outside the displayed detail window."
            )
        doc.para(
            f"Background: {aa.base_output_name}. Coordinates use pixel centres, x rightwards and y downwards from (0, 0) at the top left. "
            "Image dimensions, removed rows/columns and known pixel sizes were checked across map dependencies. "
            "The user must ensure the maps describe the same registered field of view."
        )
        rows = [["Region", "Shape", "Selected pixels", "Selected area", "Common pixels used"]]
        for r in area_result["regions"]:
            rows.append(
                [
                    r["name"],
                    r["shape"],
                    str(r["pixels"]),
                    format_area_um2(r["area_um2"]) or "not calibrated",
                    str(r["common_pixels_used"])
                    if r["common_pixels_used"] is not None
                    else "per output",
                ]
            )
        doc.table(rows, [2200, 1400, 1600, 2300, 1500])
        rows = [["Output", "Unit", "Declared type", "Applied scale factor"]]
        for name in area_result["selected_output_names"]:
            u = area_result["units"][name]
            rows.append([name, u["unit"], u["data_type"], str(u["scale_factor"])])
            if u["warning"]:
                doc.para(f"{name}: {u['warning']}")
        doc.table(rows, [2200, 1600, 3400, 1800])
        for r in area_result["regions"]:
            doc.heading(2, r["name"])
            rows = [["Output", "Displayed value", "Statistic", "Pixels used", "Used area"]]
            for name in area_result["selected_output_names"]:
                e = r["stats"][name]
                shown = _n(e["value"], 6) if e["value"] is not None else "n/a"
                rows.append(
                    [
                        name,
                        shown,
                        e["value_kind"],
                        str(e["display_pixels_used"]),
                        format_area_um2(e["display_area_um2"]) or "not calibrated",
                    ]
                )
            doc.table(rows, [2000, 1700, 2400, 1300, 1600])
            rows = [
                [
                    "Output",
                    "Pixel mean ± SD",
                    "Pixel-statistics n",
                    "Masked / nonfinite / undefined",
                ]
            ]
            for name in area_result["selected_output_names"]:
                e = r["stats"][name]
                spread = _n(e["sd"], 4) if e["sd"] is not None else "n/a"
                mean = _n(e["mean"], 6) if e["mean"] is not None else "n/a"
                rows.append(
                    [
                        name,
                        f"{mean} ± {spread}",
                        str(e["pixels_used"]),
                        f"{e['pixels_masked']} / {e['pixels_empty']} / {e['pixels_undefined']}",
                    ]
                )
            doc.table(rows, [2000, 2400, 1900, 2700])
        if aa.normalize_to_100:
            doc.para(
                "Relative composition was calculated only for "
                + ", ".join(area_result["normalization_names"])
                + ". These proportions sum to 100% among the selected elements. They are not the original full-composition percentages. "
                "The original mean and sample SD remain available in the CSV. Scaled spatial SD is not propagated measurement uncertainty."
            )
        doc.para(
            "For ratios, the displayed statistic is the ratio of means on finite paired numerator/denominator pixels. "
            "Pixel ratios with a zero denominator are undefined and have a separate count. If the mean denominator is zero, the ratio of means is n/a; it is not replaced with a different statistic."
        )
        doc.para(
            "The selected area includes every pixel centre in the outline. Used area includes only the pixels used for the stated statistic. "
            "Both are pixel count multiplied by squared pixel size when all inputs and the background have matching calibration."
        )
        if st.save_csv:
            doc.para(
                "area_analysis.csv contains units, data basis, displayed values and counts, all pixel statistics and separate ratio counts. "
                "area_analysis_regions.csv and the project retain the full outlines. The project also records the grid assigned to those outlines."
            )
    else:
        doc.para("No area analysis in this run.")

    # 10. methods text
    doc.heading(1, "10  Description for a methods section")
    doc.para("Adapt this text as needed; [ref] is the Elementti article below.")
    doc.para(methods_paragraph(engine, record), style="Methods")

    # 11. files and citation
    doc.heading(1, "11  Files of this run")
    for f in written_files:
        doc.bullet(os.path.basename(f))
    doc.heading(1, "How to cite Elementti")
    doc.para(APP_DEVELOPER_TEXT)
    doc.para(APP_CITATION_TEXT.replace("\n", " "))
    doc.save(path, title)
    return path
