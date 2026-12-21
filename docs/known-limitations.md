# Known limitations of Elementti 1.1.1

These observations describe the existing desktop workflow. They matter when checking
a new analysis or reproducing a saved one.

## Check the active data before exporting

| Situation | What can happen | How to check the run |
|---|---|---|
| An input fails to load on the Display page. | Quick export can save the previous map with the new file’s units. A missing file can leave the earlier preview available. | Stop exporting. Correct the input, reopen the project and confirm the filename, units, range and preview. Regenerate any export made after the failure. |
| A line coordinate contains invalid text. | The previous line can remain available for export, and the wizard can allow the next step. | Enter valid coordinates, confirm the line on the image and check the exported endpoints. |
| The final settings are invalid. | Generate can bypass page validation. For example, clearing every output option can still produce a project file. | Check the selected outputs, destination, figure format and resolution. A saved project alone does not establish that the outputs were written. |
| An outside mask uses a decimal comma. | The numerical step accepts a value such as `30,5`. The Word writer can fail later, leaving earlier outputs in the folder. | Use `30.5` for that limit. Repeat the run in a new folder and verify that the report and every requested data file are present. |

## Check how values are represented

- **Display CSV and Generate CSV have different purposes.** The Display CSV includes
  six metadata rows, uses twelve significant digits and replaces display-masked
  pixels with `NaN`. Generate writes the processed numerical matrix with nine
  significant digits and keeps the values beneath display masks. Check which
  export you are comparing before treating a difference as a data change.
- **Thresholds include the endpoints.** The below and above rules include equality.
  Between includes both endpoints. Outside excludes both endpoints. For a floor,
  the Word report can count an already equal value as changed. Conditional
  replacement counts can likewise include pixels already equal to their replacement.
- **A ratio of means can differ from a mean of ratios.** The displayed regional
  ratio uses paired input values. A finite zero denominator can contribute to
  the two input means. The mean of individual pixel ratios omits undefined
  ratios. Check the reported counts and data basis. A new area analysis uses
  scaled inputs by default. Display and profile outputs can use modified values.
- **A detail view uses complete regions.** Enlarging part of the image does not
  crop a region for the calculation. Check the region names in both the detail
  chart and its outline table, especially when selecting regions manually.

## Verify the physical scale

A bare numerical pixel size is interpreted as micrometres per pixel. Automatic
detection can select one value from conflicting width and height entries, while
the import review can withhold the suggestion. A profile can use the background
calibration when the selected maps have inconsistent pixel sizes. Area analysis
can reject that same combination. Check the original units, pixel sizes, grid and
crop of each input.

Some failed calibration lookups fall back to pixel distances or omit a scale bar.
Check the distance axis, numerical distance columns and each requested scale bar.
The profile samples the nearest pixel centre, so a short diagonal can sample one
pixel more than once.

## Check reports and saved projects

Some failures have no separate warning. For example, a plotting failure can
leave a legend or secondary axis in its default position. Unreadable type metadata
can leave a unit blank. An invalid saved resolution can fall back to 300 dpi.
Review the exported figures, units, resolution and region outlines. A project
and an Excel workbook can contain absolute file paths. Inspect them before sharing.

## Building the Windows program

The builder can install PyInstaller automatically if it is missing, sign the
executable when a suitable certificate is present and replace an existing
executable in the selected folder. Use a separate destination and check the
build environment before starting. The builder is unnecessary for running
Elementti from Python.
