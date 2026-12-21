"""Describe the spatial grid after preprocessing."""

import re

from elementti.calibration import parse_pixel_size_text_to_um
from elementti.readers import padded_csv_rows, parse_manual_index_list


def area_crop_settings(settings) -> dict:
    """Describe the row and column removals used to identify a map grid."""
    return dict(
        removed_rows=sorted(set(parse_manual_index_list(settings.manual_rows, "Rows to remove"))),
        removed_columns=sorted(
            set(parse_manual_index_list(settings.manual_columns, "Columns to remove"))
        ),
        pixel_size_um=(
            parse_pixel_size_text_to_um(settings.pixel_size_um, "Pixel size")
            if str(settings.pixel_size_um).strip()
            else None
        ),
    )


def area_spatial_grid(file_path, settings, array_shape, csv_cells=None):
    """Identify retained image indices before cropping. Declared dimensions take precedence over inferred bounds. Numeric metadata without labels can be ambiguous."""
    if csv_cells is None:
        with open(file_path, "rb") as f:
            cells, width = padded_csv_rows(f.read())
    else:
        cells = csv_cells
        width = max(map(len, cells), default=0)
    removed_rows = set(parse_manual_index_list(settings.manual_rows, "Rows to remove"))
    removed_cols = set(parse_manual_index_list(settings.manual_columns, "Columns to remove"))
    kept_rows = [i for i in range(len(cells)) if i not in removed_rows]
    kept_cols = [i for i in range(width) if i not in removed_cols]
    if (len(kept_rows), len(kept_cols)) != tuple(array_shape):
        raise ValueError(
            "The loaded array no longer matches its input file and preprocessing. Reload the maps."
        )
    declared_x = declared_y = None
    for row in cells[:30]:
        if len(row) < 2:
            continue
        key = re.sub(r"[^a-z]", "", row[0].lower())
        try:
            value = int(row[1])
        except ValueError:
            continue
        if key in ("numberxpixels", "xpixels", "columns"):
            declared_x = value
        if key in ("numberypixels", "ypixels", "rows"):
            declared_y = value

    def numeric_row(row):
        count = 0
        for col in kept_cols:
            value = row[col]
            if value == "":
                continue
            try:
                float(value)
            except ValueError:
                return False
            count += 1
        return count > 0

    candidates = [i for i, row in enumerate(cells) if numeric_row(row)]
    origin_row = candidates[0] if candidates else (min(kept_rows) if kept_rows else 0)
    if declared_y is not None and 0 < declared_y <= len(cells):
        candidate = len(cells) - declared_y
        if all(numeric_row(row) or not any(row) for row in cells[candidate:]):
            origin_row = candidate
    data_row = cells[origin_row] if origin_row < len(cells) else []
    origin_col = 0
    # Text row labels are metadata; a numeric index column can be identified
    # from a declared image width. Otherwise numeric columns are image data.
    while origin_col < len(data_row):
        value = data_row[origin_col]
        try:
            if value != "":
                float(value)
            break
        except ValueError:
            origin_col += 1
    if declared_x is not None and 0 < declared_x <= width:
        origin_col = max(origin_col, width - declared_x)
    info = area_crop_settings(settings)
    info.update(
        shape=list(array_shape),
        spatial_rows=[i - origin_row for i in kept_rows],
        spatial_columns=[i - origin_col for i in kept_cols],
        csv_data_origin=[origin_row, origin_col],
    )
    if any(i < 0 for i in info["spatial_rows"] + info["spatial_columns"]):
        raise ValueError(
            "Preprocessing still retains header rows or label columns. Remove them before area analysis."
        )
    return info
