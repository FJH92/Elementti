# Use Elementti from Python

[Installation](../README.md) · [File formats](files.md) · [Project format](projects.md) · [Methods](methods.md)

The package exposes the same processing engine used by the desktop wizard. The base install is sufficient for these examples. Python 3.10 or later is required.

## Make and reproduce a small project

Run the following script in a folder where you can create a new directory called `elementti-example`. It writes two synthetic CSV files, calculates their ratio and sum, saves a project, verifies the inputs and repeats the run in a second folder. Using a fresh directory prevents confusion with earlier results.

```python
from pathlib import Path

import numpy as np

from elementti import (
    AppState, FileReadSettings, FormulaOutput, OutputDisplaySettings,
    ProcessingEngine, export_project, open_project,
)

root = Path("elementti-example").resolve()
root.mkdir()
inputs = root / "inputs"
inputs.mkdir()
state = AppState(output_folder=str(root / "first"), save_png=False, save_word=False)

for name, rows in [("A", "1,2\n3,4"), ("B", "0,1\n2,4")]:
    path = inputs / f"{name}.csv"
    path.write_text(f"Data Type,AT%\n{rows}\n", encoding="utf-8")
    key = str(path)
    state.selected_file_paths.append(key)
    state.renamed_names_by_path[key] = name
    state.file_processing_settings[key] = FileReadSettings(
        manual_rows="1", manual_columns="", scale_factor="1", pixel_size_um="0.5"
    )

state.selected_maps = ["A", "B"]
state.selected_ratios = [("A", "B")]
state.selected_formulas = [FormulaOutput("Sum", "A+B")]
state.display_settings = {name: OutputDisplaySettings() for name in state.get_output_names()}

engine = ProcessingEngine(state)
engine.compute_output_stats()
project, _ = engine.generate_outputs()

reviewed = open_project(project, data_dir=inputs)
arrays = ProcessingEngine(reviewed).build_output_arrays()
np.testing.assert_array_equal(arrays["A / B"], [[np.nan, 2], [1.5, 1]])
np.testing.assert_array_equal(arrays["Sum"], [[1, 3], [5, 8]])
saved = export_project(project, root / "second", data_dir=inputs)
print(saved)
```

The first entry of the ratio is missing because the corresponding denominator is zero. The generated numerical CSV has no header. The disabled figure and Word options apply only to this example.

## Inspect data in memory

The next block continues the example. It shows where the numerical rules and display mask enter the calculation.

```python
engine = ProcessingEngine(reviewed)
scaled = engine.load_raw_arrays()
working = engine.apply_processing_rules(scaled)
outputs = engine.build_output_arrays(scaled, working)
mask = engine.build_combined_grayscale_mask(scaled, "A")
visible = engine.get_visible_finite_values(outputs["A"], mask=mask)
print(visible.min(), visible.max())
```

The example prints 1.0 and 4.0. In other projects, check `visible.size` before taking a minimum or maximum. The returned mask is `None` if no rule applies. A line samples the processed outputs. For a regional analysis use `prepare_area_arrays(scaled)` and the saved grid and regions to honour the area data basis.

## Choose an interface

| Operation | Return value and requirements |
|---|---|
| `open_project(project, data_dir=folder)` | An `AppState` with verified sources and an empty output destination. Use the original paths by omitting the optional directory. |
| `ProcessingEngine(state).build_output_arrays()` | A dictionary keyed by output names. Each array is indexed by row then column. |
| `ProcessingEngine(state).compute_output_stats()` | A dictionary of visible minimum and maximum values. The state also records these ranges. |
| `export_project(project, destination, data_dir=folder)` | The path to a newly saved project. The destination must be new and its parent must exist. The export is staged before the destination is renamed into place. |
| `engine.generate_outputs()` | The project path and optional report path. This lower-level operation writes directly to the configured folder. A later error can leave earlier files in place. |
| `read_project_file(path)` and `state_from_project(data, paths)` | Low-level loading and reconstruction for reviewed project data. Reconstruction alone does not establish that the current files match the saved ones. |

## Run the equivalent command

After the first example, run this from its original working directory. Choose a different new destination for each repeat.

```bash
python -m elementti --project elementti-example/first/Project.elementti.json --data-dir elementti-example/inputs --output elementti-example/third
```

Successful unattended processing prints the new project path and exits with code 0. For a rejected project or incomplete arguments the command normally returns 2 and writes the reason to standard error. Review the named inputs and settings in the wizard. Avoid inventing a missing calibration or accepting a different acquisition just to complete a run.
