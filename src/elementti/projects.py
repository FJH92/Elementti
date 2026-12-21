"""Read, restore and save Elementti projects."""

import copy
import json
import os
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from typing import List, Tuple

from elementti.geometry import area_points_array, ensure_unique_region_colors, normalize_area_shape
from elementti.grids import area_crop_settings
from elementti.metadata import APP_CITATION_TEXT, APP_DEVELOPER_TEXT, APP_NAME, APP_VERSION
from elementti.paths import suggest_name
from elementti.settings import (
    AppState,
    AreaAnalysisSettings,
    AreaRegion,
    ConditionalReplacementRule,
    FileReadSettings,
    FormulaOutput,
    GrayscaleMaskRule,
    LineProfileCurveSettings,
    LineProfileSettings,
    LowValueRule,
    MaskingAndNoiseSettings,
    OutputDisplaySettings,
    ScaleBarSettings,
)
from elementti.sources import source_key, source_manifest, valid_source_identity


def write_project_file(state, path):
    """Write the project through a temporary file before replacing the destination."""
    temporary = None
    try:
        descriptor, temporary = tempfile.mkstemp(
            prefix=".elementti_project_", suffix=".json", dir=os.path.dirname(os.path.abspath(path))
        )
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(project_dict(state), stream, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except OSError:
                pass


PROJECT_FORMAT = 4


PROJECT_EXTENSION = "elementti.json"


def _dataclass_from(cls, data):
    """Ignore unrecognised keys and retain defaults for values missing from a project."""
    if not isinstance(data, dict):
        return cls()
    names = {f.name for f in cls.__dataclass_fields__.values()}
    return cls(**{k: v for k, v in data.items() if k in names})


def project_dict(state: AppState) -> dict:
    """Everything needed to make the same outputs again, in a form that can be saved as JSON."""
    files = []
    for path in state.selected_file_paths:
        files.append(
            {
                "name": state.renamed_names_by_path.get(path, ""),
                "file_name": os.path.basename(path),
                "path": os.path.abspath(path),
                "settings": asdict(state.file_processing_settings.get(path, FileReadSettings())),
                "source_identity": copy.deepcopy(state.source_fingerprints.get(source_key(path))),
            }
        )
    lp = asdict(state.line_profile_settings)
    return {
        "app": APP_NAME,
        "app_version": APP_VERSION,
        "project_format": PROJECT_FORMAT,
        "source_manifest": source_manifest(state),
        "source_provenance": {
            "schema_version": 1,
            "dataset_id": state.source_dataset_id,
            "mode": state.source_mode,
            "decisions": copy.deepcopy(state.source_decisions),
        },
        "saved": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "developer": APP_DEVELOPER_TEXT,
        "citation": APP_CITATION_TEXT,
        "demo": state.sample_data_mode == "demo",
        "files": files,
        "acquisition_reference_index": (
            state.selected_file_paths.index(state.acquisition_reference_path)
            if state.acquisition_reference_path in state.selected_file_paths
            else None
        ),
        "selected_maps": list(state.selected_maps),
        "selected_ratios": [{"numerator": n, "denominator": d} for n, d in state.selected_ratios],
        "selected_formulas": [asdict(f) for f in state.selected_formulas],
        "masking_and_noise_settings": asdict(state.masking_and_noise_settings),
        "display_settings": {name: asdict(s) for name, s in state.display_settings.items()},
        "scale_bar_settings": asdict(state.scale_bar_settings),
        "line_profile_settings": lp,
        "area_analysis_settings": asdict(state.area_analysis_settings),
        "output_options": {
            "output_folder": state.output_folder,
            "project_name": state.project_name,
            "save_figures": state.save_png,
            "save_csv": state.save_csv,
            "save_word": state.save_word,
            "figure_format": state.figure_format,
            "figure_dpi": state.figure_dpi,
        },
        "data_min_max_by_output": {
            name: {"min": v[0], "max": v[1]} for name, v in state.processed_min_max_by_name.items()
        },
    }


def read_project_file(path: str) -> dict:
    """Read a project and check its format and file list."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(f"The project file could not be read.\n\n{exc}")
    if (
        not isinstance(data, dict)
        or data.get("app") != APP_NAME
        or not isinstance(data.get("files"), list)
    ):
        raise ValueError("This is not an Elementti project file.")
    if int(data.get("project_format", 0)) > PROJECT_FORMAT:
        raise ValueError(
            "This project was saved by a newer version of Elementti. Please use that version to open it."
        )
    if not data["files"]:
        raise ValueError("The project has no map files.")
    for entry in data["files"]:
        identity = entry.get("source_identity")
        if identity is not None and not valid_source_identity(identity):
            raise ValueError(
                "A saved source-file fingerprint is invalid. The original data cannot be verified from this project."
            )
    return data


def state_from_project(data: dict, paths: List[str], use_as_template=False) -> AppState:
    """A new AppState with the saved settings, using `paths` for the map files (in the saved order)."""
    files = data["files"]
    if len(paths) != len(files):
        raise ValueError("Every map of the project needs one file.")
    st = AppState()
    provenance = data.get("source_provenance") or {}
    if not isinstance(provenance, dict) or not isinstance(provenance.get("decisions", []), list):
        raise ValueError("The saved source history is invalid.")
    if not all(isinstance(event, dict) for event in provenance.get("decisions", [])):
        raise ValueError("The saved source decisions are invalid.")
    if not use_as_template:
        st.source_dataset_id = str(provenance.get("dataset_id") or st.source_dataset_id)
        st.source_decisions = copy.deepcopy(provenance.get("decisions", []))
        st.source_mode = (
            "original"
            if all(valid_source_identity(entry.get("source_identity")) for entry in files)
            else "legacy"
        )
    else:
        st.source_mode = "template"
    for entry, path in zip(files, paths):
        if not use_as_template and entry.get("source_identity") is not None:
            if not valid_source_identity(entry["source_identity"]):
                raise ValueError("A saved source-file fingerprint is invalid.")
            st.source_fingerprints[source_key(path)] = copy.deepcopy(entry["source_identity"])
        st.selected_file_paths.append(path)
        st.renamed_names_by_path[path] = str(entry.get("name", "")).strip() or suggest_name(
            os.path.basename(path), set()
        )
        st.file_processing_settings[path] = _dataclass_from(
            FileReadSettings, entry.get("settings", {})
        )
    reference_index = data.get("acquisition_reference_index")
    if (
        isinstance(reference_index, int)
        and not isinstance(reference_index, bool)
        and 0 <= reference_index < len(paths)
    ):
        st.acquisition_reference_path = paths[reference_index]
    st.selected_maps = [str(n) for n in data.get("selected_maps", [])]
    st.selected_ratios = [
        (str(r["numerator"]), str(r["denominator"])) for r in data.get("selected_ratios", [])
    ]
    st.selected_formulas = [
        _dataclass_from(FormulaOutput, f) for f in data.get("selected_formulas", [])
    ]

    ms_data = data.get("masking_and_noise_settings", {}) or {}
    ms = _dataclass_from(
        MaskingAndNoiseSettings,
        {
            k: v
            for k, v in ms_data.items()
            if k not in ("grayscale_rules", "low_value_by_name", "conditional_rules")
        },
    )
    ms.grayscale_rules = [
        _dataclass_from(GrayscaleMaskRule, r) for r in ms_data.get("grayscale_rules", [])
    ]
    ms.low_value_by_name = {
        str(k): _dataclass_from(LowValueRule, v)
        for k, v in (ms_data.get("low_value_by_name") or {}).items()
    }
    ms.conditional_rules = [
        _dataclass_from(ConditionalReplacementRule, r) for r in ms_data.get("conditional_rules", [])
    ]
    st.masking_and_noise_settings = ms

    st.display_settings = {
        str(k): _dataclass_from(OutputDisplaySettings, v)
        for k, v in (data.get("display_settings") or {}).items()
    }
    st.scale_bar_settings = _dataclass_from(ScaleBarSettings, data.get("scale_bar_settings", {}))

    lp_data = dict(data.get("line_profile_settings", {}) or {})
    curves = lp_data.pop("curve_settings", {}) or {}
    lp = _dataclass_from(LineProfileSettings, lp_data)
    lp.curve_settings = {
        str(k): _dataclass_from(LineProfileCurveSettings, v) for k, v in curves.items()
    }
    st.line_profile_settings = lp

    aa_data = dict(
        data.get("area_analysis_settings", {}) or {}
    )  # absent in projects saved before 1.1.1
    saved_regions = aa_data.pop("regions", []) or []
    aa = _dataclass_from(AreaAnalysisSettings, aa_data)
    if "use_processed_values" not in aa_data:
        aa.use_processed_values = True

    aa.selected_output_names = [str(n) for n in (aa.selected_output_names or [])]
    aa.regions = []
    for saved in saved_regions:
        region = _dataclass_from(AreaRegion, saved)
        region.shape = normalize_area_shape(region.shape)
        region.points = [[float(x), float(y)] for x, y in area_points_array(region.points)]
        aa.regions.append(region)
    ensure_unique_region_colors(aa.regions)
    st.area_analysis_settings = aa
    if aa.regions and not aa.grid_signature:
        from .engine import ProcessingEngine

        legacy_engine = ProcessingEngine(st)
        source_grids = {
            name: area_crop_settings(st.file_processing_settings[path])
            for name, path in st.get_named_files().items()
        }
        base_sources = legacy_engine.area_input_names(aa.base_output_name)
        aa.grid_signature = dict(
            background=source_grids[base_sources[0]] if base_sources else {},
            input_grids=source_grids,
        )

    out = data.get("output_options", {}) or {}
    st.output_folder = str(out.get("output_folder", "") or "")
    st.project_name = str(out.get("project_name", "") or "")
    st.save_png = bool(out.get("save_figures", True))
    st.save_csv = bool(out.get("save_csv", True))
    st.save_word = bool(out.get("save_word", True))
    st.figure_format = str(out.get("figure_format", "png") or "png")
    try:
        st.figure_dpi = int(out.get("figure_dpi", 300))
    except (TypeError, ValueError):
        st.figure_dpi = 300
    return st


def missing_project_files(data: dict) -> List[str]:
    """List the saved input paths that cannot be found."""
    return [
        entry.get("path", "")
        for entry in data["files"]
        if not os.path.isfile(entry.get("path", ""))
    ]


def find_files_in_folder(data: dict, folder: str) -> Tuple[List[str], List[str]]:
    """The project's files found in `folder` by their file names: (paths in saved order, names not found)."""
    found, missing = [], []
    for entry in data["files"]:
        candidate = os.path.join(
            folder, entry.get("file_name") or os.path.basename(entry.get("path", ""))
        )
        if os.path.isfile(candidate):
            found.append(candidate)
        else:
            missing.append(entry.get("file_name", ""))
    return found, missing
