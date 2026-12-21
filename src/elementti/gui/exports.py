"""Choose a destination and report the outcome of a quick export."""

import os

from PySide6.QtWidgets import QFileDialog, QMessageBox

from elementti.paths import sanitize_filename


def choose_quick_export_path(parent, suggested_name, extension="csv"):
    """Ask for the destination of a quick export."""
    state = parent.wizard().state
    folder = state.output_folder.strip()
    if not folder and state.selected_file_paths:
        folder = os.path.dirname(state.selected_file_paths[0])
    extension = extension.lower()
    name = sanitize_filename(suggested_name) + "." + extension
    file_path, _ = QFileDialog.getSaveFileName(
        parent,
        "Save " + suggested_name,
        os.path.join(folder, name),
        "CSV files (*.csv)"
        if extension == "csv"
        else "Excel workbook (*.xlsx)"
        if extension == "xlsx"
        else "PNG image (*.png);;TIFF image (*.tif);;JPEG image (*.jpg)",
    )
    if file_path and (
        not os.path.splitext(file_path)[1]
        or (extension == "xlsx" and not file_path.lower().endswith(".xlsx"))
    ):
        file_path += "." + extension
    return file_path


def run_quick_export(parent, stem, extension, write_file):
    """Invoke the selected writer and report success or failure."""
    path = choose_quick_export_path(parent, stem, extension)
    if not path:
        return False
    try:
        write_file(path)
    except Exception as exc:
        QMessageBox.warning(parent, "Export failed", str(exc))
        return False
    label = getattr(parent, "status_label", None) or getattr(parent, "quick_export_status", None)
    if label is not None:
        label.setText("Saved: " + os.path.basename(path))
    return True
