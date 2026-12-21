"""Run the command line checks and desktop entry point."""

import argparse
import os
import sys
import tempfile

from elementti.calibration import detect_pixel_size_um_from_file
from elementti.demo import create_sample_data_files
from elementti.engine import ProcessingEngine
from elementti.metadata import APP_NAME, APP_VERSION
from elementti.settings import AppState, FileReadSettings, OutputDisplaySettings
from elementti.workflow import export_project


def check_demo_cli() -> int:
    """`python -m elementti --check-demo`: make the demo outputs in a temporary folder, without a window."""
    import matplotlib.pyplot as _plt

    _plt.switch_backend("Agg")
    with tempfile.TemporaryDirectory(prefix="elementti_check_") as tmp:
        demo = os.path.join(tmp, "demo")
        out = os.path.join(tmp, "outputs")
        paths, _ = create_sample_data_files(demo)
        st = AppState()
        st.selected_file_paths = list(paths)
        for path, name in zip(paths, ["Grey", "Element1", "Element2"]):
            st.renamed_names_by_path[path] = name
            st.file_processing_settings[path] = FileReadSettings(
                manual_rows="[1-5]",
                scale_factor="1.0" if name == "Grey" else "0.01",
                pixel_size_um=detect_pixel_size_um_from_file(path),
            )
        st.selected_maps = ["Element1", "Element2"]
        st.selected_ratios = [("Element1", "Element2")]
        for name in st.get_output_names():
            st.display_settings[name] = OutputDisplaySettings()
        st.sample_data_mode = "demo"
        st.output_folder = out
        st.figure_dpi = 60
        engine = ProcessingEngine(st)
        engine.compute_output_stats()
        project_path, report_path = engine.generate_outputs()
        files = sorted(os.listdir(out))
        print(f"{APP_NAME} {APP_VERSION}: demo check made {len(files)} files")
        for name in files:
            print("  " + name)
        ok = os.path.isfile(project_path) and os.path.isfile(report_path)
    return 0 if ok else 1


def main() -> int:
    """Run the original desktop commands or reproduce a saved project."""
    args = sys.argv[1:]
    if "--make-exe" in args:
        from .build import make_exe_cli

        return make_exe_cli()
    if "--check-demo" in args:
        return check_demo_cli()
    if not args:
        try:
            from .gui.app import launch
        except ModuleNotFoundError as exc:
            if exc.name != "PySide6":
                raise
            print(
                'Install the desktop extra with python -m pip install ".[desktop]".',
                file=sys.stderr,
            )
            return 2
        return launch()
    parser = argparse.ArgumentParser(
        prog="elementti", description="Start the desktop wizard or reproduce a saved project."
    )
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION}")
    parser.add_argument(
        "--check-demo", action="store_true", help="Run the repeatable demonstration."
    )
    parser.add_argument(
        "--make-exe", nargs="?", metavar="FOLDER", help="Build the Windows program."
    )
    parser.add_argument("--project", required=True, help="Use a complete, verified project.")
    parser.add_argument("--data-dir", help="Locate the original input files in this folder.")
    parser.add_argument("--output", required=True, help="Create this new results directory.")
    options = parser.parse_args(args)
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    try:
        result = export_project(options.project, options.output, data_dir=options.data_dir)
    except (
        OSError,
        ValueError,
        RuntimeError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        print(f"Elementti could not export the project.\n{exc}", file=sys.stderr)
        return 2
    print(result)
    return 0
