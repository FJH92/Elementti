"""Reproduce a complete saved project without opening the desktop wizard."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .engine import ProcessingEngine
from .projects import (
    PROJECT_FORMAT,
    project_dict,
    read_project_file,
    state_from_project,
    write_project_file,
)
from .settings import AppState
from .sources import accept_reviewed_sources, inspect_source_files


def _check_settings(data, state):
    """Stop when restoring a project changed or filled in an analysis setting."""
    restored = project_dict(state)
    questions = []
    for key in (
        "selected_maps",
        "selected_ratios",
        "selected_formulas",
        "display_settings",
        "masking_and_noise_settings",
        "scale_bar_settings",
        "line_profile_settings",
        "area_analysis_settings",
        "output_options",
        "acquisition_reference_index",
    ):
        if key not in data or data[key] != restored[key]:
            questions.append(f"Which values should be used for {key.replace('_', ' ')}?")
    for old, new in zip(data["files"], restored["files"]):
        if old.get("settings") != new["settings"] or old.get("name") != new["name"]:
            questions.append(
                f"Which name and import settings should be used for {new['file_name']}?"
            )
    if not state.get_output_names():
        questions.append("Which maps, ratios or formulas should be exported?")
    if not (state.save_csv or state.save_png or state.save_word):
        questions.append("Which output formats should be saved?")
    for name in state.get_output_names():
        if name not in state.display_settings:
            questions.append(f"Which display settings should be used for {name}?")
    if questions:
        raise ValueError("\n".join(questions))


def open_project(project: str | Path, *, data_dir: str | Path | None = None) -> AppState:
    """Load a verified format 4 project for unattended processing.

    A data directory relocates all inputs by filename. Changed or unverified
    files and older projects require an explicit review in the wizard.
    """
    project = Path(project).resolve()
    data = read_project_file(str(project))
    if data.get("project_format") != PROJECT_FORMAT:
        raise ValueError(
            "Open the older project in the wizard and verify its inputs before exporting."
        )
    folder = Path(data_dir).resolve() if data_dir is not None else None
    paths = []
    for entry in data["files"]:
        name = entry.get("file_name")
        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Which input file corresponds to each saved map?")
        path = folder / name if folder else Path(entry.get("path", ""))
        if not path.is_absolute() or path.name != name:
            raise ValueError(f"Where is {name}? Supply the folder with --data-dir.")
        paths.append(str(path))
    rows = inspect_source_files(data["files"], paths)
    issues = [
        f"Which verified copy of {r['name']} should be used? The input is {r['status'].lower()}."
        for r in rows
        if r["status"] != "Unchanged"
    ]
    if issues:
        raise ValueError("\n".join(issues))
    state = state_from_project(data, paths)
    _check_settings(data, state)
    accept_reviewed_sources(
        state, rows, "Original file contents verified.", project_name=project.name
    )
    if data.get("demo"):
        state.sample_data_mode = "demo"
    state.output_folder = ""
    return state


def export_project(
    project: str | Path, output: str | Path, *, data_dir: str | Path | None = None
) -> Path:
    """Write all requested outputs into a new directory and return the new project path."""
    destination = Path(output).absolute()
    if destination.exists() or destination.is_symlink() or not destination.parent.is_dir():
        raise ValueError("Choose a new output directory inside an existing folder.")
    state = open_project(project, data_dir=data_dir)
    engine = ProcessingEngine(state)
    engine.compute_output_stats()
    with TemporaryDirectory(dir=destination.parent, prefix=".elementti-") as temp:
        stage = Path(temp) / "outputs"
        state.output_folder = str(stage)
        saved, _ = engine.generate_outputs()
        state.output_folder = str(destination)
        write_project_file(state, saved)
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        os.rename(stage, destination)
    return destination / Path(saved).name
