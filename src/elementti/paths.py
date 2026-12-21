"""Name outputs and manage temporary demonstration folders."""

import os
import re
import shutil
import tempfile


def suggest_name(file_name: str, used_names: set) -> str:
    """Suggest a distinct input name from the filename."""
    base = os.path.splitext(file_name)[0].strip()
    lower = base.lower()

    hints = {
        "chlorine": "Cl",
        "iron": "Fe",
        "oxygen": "O",
        "carbon": "C",
        "calcium": "Ca",
        "phosphorus": "P",
        "potassium": "K",
        "sodium": "Na",
        "magnesium": "Mg",
        "sulfur": "S",
        "sulphur": "S",
        "silicon": "Si",
        "aluminum": "Al",
        "aluminium": "Al",
        "manganese": "Mn",
        "nickel": "Ni",
        "chromium": "Cr",
        "zinc": "Zn",
        "copper": "Cu",
        "gray": "Grey",
        "grayscale": "Grey",
        "greyscale": "Grey",
    }

    suggested = None
    for key, short_name in hints.items():
        if key in lower:
            suggested = short_name
            break

    if suggested is None:
        suggested = base.replace(" ", "_")

    if suggested not in used_names:
        return suggested

    counter = 2
    while f"{suggested}_{counter}" in used_names:
        counter += 1
    return f"{suggested}_{counter}"


def sanitize_filename(name: str) -> str:
    """Prepare a name for use in an output filename."""
    cleaned = re.sub(r'[<>:"/\\|?*\n\r\t]+', "_", name).strip().strip(".")
    return cleaned if cleaned else "output"


def make_unique_output_path(
    folder: str,
    file_stub: str,
    extension: str,
    reserved_paths: set,
) -> str:
    """Return a safe, non-overwriting output path.

    Output names can contain scientific notation such as A/B, A:B, or
    formulas. Those names are sanitized for the file system, which can make
    different outputs collapse to the same filename. This helper reserves each
    generated path and also checks existing files, so exports never silently
    overwrite another result from the same run or a previous run in the same
    folder.
    """
    base_stub = sanitize_filename(file_stub)
    ext = str(extension).strip().lstrip(".")
    if not ext:
        raise ValueError("Output file extension is empty.")

    counter = 1
    while True:
        candidate_stub = base_stub if counter == 1 else f"{base_stub}_{counter}"
        candidate_path = os.path.join(folder, f"{candidate_stub}.{ext}")
        normalized = os.path.normcase(os.path.abspath(candidate_path))
        if normalized not in reserved_paths and not os.path.exists(candidate_path):
            reserved_paths.add(normalized)
            return candidate_path
        counter += 1


def is_safe_demo_sample_folder(folder: str) -> bool:
    """Check that a directory matches the temporary demo folder rules."""
    folder_text = str(folder).strip()
    if not folder_text:
        return False

    try:
        folder_abs = os.path.abspath(folder_text)
        temp_abs = os.path.abspath(tempfile.gettempdir())
        return (
            os.path.isdir(folder_abs)
            and os.path.basename(folder_abs).startswith("elementti_demo_")
            and os.path.commonpath([folder_abs, temp_abs]) == temp_abs
        )
    except Exception:
        return False


def cleanup_demo_sample_folder(folder: str) -> None:
    """Remove a demo directory only when it passes the safety check."""
    if not is_safe_demo_sample_folder(folder):
        return
    try:
        shutil.rmtree(os.path.abspath(folder), ignore_errors=True)
    except Exception:
        pass


def path_is_inside_folder(path: str, folder: str) -> bool:
    """Check whether the absolute path falls within the given folder."""
    try:
        path_abs = os.path.abspath(path)
        folder_abs = os.path.abspath(folder)
        return os.path.commonpath([path_abs, folder_abs]) == folder_abs
    except Exception:
        return False


def cleanup_unused_demo_sample_folder(state) -> None:
    """Release demo files once the selected paths no longer use them."""
    folder = getattr(state, "sample_data_folder", "")
    if not folder:
        return

    still_used = any(
        path_is_inside_folder(path, folder) for path in getattr(state, "selected_file_paths", [])
    )
    if still_used:
        return

    cleanup_demo_sample_folder(folder)
    state.sample_data_folder = ""
    state.sample_data_seed = None
    if getattr(state, "sample_data_mode", "") == "demo":
        state.sample_data_mode = ""
