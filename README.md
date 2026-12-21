# Elementti

Elementti processes elemental maps exported as CSV files from scanning electron microscopy with energy-dispersive X-ray spectroscopy (SEM–EDS). Use it to compare aligned maps, calculate ratios and formulas, draw a line profile or measure regions. It reads exported values. Spectrum fitting and elemental quantification take place upstream.

This working package retains **1.1.1**. The [SoftwareX paper](https://doi.org/10.1016/j.softx.2026.102826) describes **v1.0.0**. The package layout and unattended commands below apply to this source tree. See the [change log](CHANGELOG) for the release history.

**After an input or coordinate error, check the active map and line before exporting.** The desktop can retain earlier data. See the [known limitations](docs/known-limitations.md) for recovery steps and the differences between the two map CSV formats.

## Install

Use Python 3.10 or later. From the directory containing [pyproject.toml](pyproject.toml), create a virtual environment. On Windows, run these commands in PowerShell.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[desktop]"
python -m elementti
```

On Linux or macOS, use `python3 -m venv .venv` and `source .venv/bin/activate` before the two Python commands. The wizard needs PySide6. For command line and Python use alone, install the base package with `python -m pip install .`. The base dependencies are NumPy, Matplotlib, Pillow and openpyxl.

With the desktop dependencies installed, `python src/elementti.py` also starts the wizard from this directory. The installed command `elementti` and `python -m elementti` use the same entry point.

## Try a short run

Run the built-in demonstration without a window.

```bash
python -m elementti --version
python -m elementti --check-demo
```

The check makes eight files in a temporary directory and prints their names. To keep results, open the wizard, choose **Load demo data** and select an output folder in step 9. The [published CSV maps](sample_data) provide a second example. The [file guide](docs/files.md) explains how to check their headers, scales and dimensions.

## Use the wizard

| Step | What to do |
|---|---|
| 1. Files | Choose CSV files, load the demo or open a project. Check that the selected maps cover the same field of view. Review file identity and the reference image. |
| 2. Names | Give each input a distinct name. Keep the names stable when you build formulas. |
| 3. Outputs | Select direct maps, numerator and denominator pairs, or named formulas. For inputs A and B, try `100*A/(A+B)`. |
| 4. Preprocessing | Check the rows and columns to remove, scale factor and pixel size for each file against the original export. |
| 5. Masking and noise | Optionally set lower limits, replacements and grayscale masks. A floor or replacement changes values. A grayscale rule controls which pixels are visible or excluded. |
| 6. Display | Inspect the range and units. Choose continuous colours or manual bins. Check the scale bar and preview before a quick export. |
| 7. Line profile | Optionally select the background and curves. Draw a line or enter endpoints. Check its coordinates and the units of the distance axis. |
| 8. Area analysis | Optionally select the background, outputs and data basis. Draw named regions and inspect the pixel counts. A detail view uses complete regions. |
| 9. Generate | Choose a destination, optional prefix, formats and resolution. Select **Generate**, then check the requested files and the saved project. |

Use **Open project** in step 1 to return to a saved run. Keep the original CSV files with the project. [Project files and settings](docs/projects.md) explains how to relocate files and review changed inputs.

## Reproduce a saved analysis without the wizard

Start with a complete format 4 project and verified input files. The examples below use a project called `study.elementti.json`, with copies of all its CSV files in `inputs`. Choose a new output directory whose parent exists.

```bash
python -m elementti --project study.elementti.json --data-dir inputs --output results
```

Omit `--data-dir` to use the paths in the project. On success the command prints the new project path. For missing, changed or unverified inputs, review the project in the wizard. The [Python guide](docs/python.md) also includes a runnable example that creates a small project from scratch.

```python
from elementti import ProcessingEngine, export_project, open_project

state = open_project("study.elementti.json", data_dir="inputs")
arrays = ProcessingEngine(state).build_output_arrays()
for name, array in arrays.items():
    print(name, array.shape)
saved = export_project("study.elementti.json", "results_python", data_dir="inputs")
print(saved)
```

## Read the results

- [Input and output files](docs/files.md) covers CSV headers, map precision, figures, Word and Excel.
- [Project files and settings](docs/projects.md) explains defaults, source verification and older projects.
- [Calculations and references](docs/methods.md) explains thresholds, missing values, ratios, line sampling, calibration and region statistics.
- [Known limitations](docs/known-limitations.md) describes the checks to make before relying on an export.
- [Testing and development](docs/testing.md) explains the test suite and the source layout.

A generated map CSV keeps the numerical values beneath a display mask. A quick CSV from Display replaces them with `NaN`. Review personal information, filenames and local paths in projects and reports before sharing.

## Build a Windows application

The wizard offers **Create Elementti.exe**. The separate [builder](tools/build_windows.py) also accepts an output folder. Use a separate destination. Building can automatically install PyInstaller, use an available signing certificate and replace an existing executable. The ordinary install and demo commands above do not start a build.

```powershell
python tools/build_windows.py build-output
```

## Cite Elementti

Farzad Jafarihonar and Emil Vainio (2026). [Elementti: A Python-based desktop GUI application for processing and visualization of SEM-EDS elemental maps](https://doi.org/10.1016/j.softx.2026.102826). *SoftwareX*, 35, 102826.

Record the software version and exact source revision or archive digest with your analysis. See [CITATION.md](CITATION.md).

Farzad Jafarihonar, Åbo Akademi University, Turku, Finland. Elementti is distributed under the [GNU General Public License, version 3](LICENSE).
