# Input and output files

[Overview](../README.md) · [Calculations](methods.md) · [Project format](projects.md) · [Publication copies](publication.md)

## Read one map per file

Elementti reads comma-separated rows. The reader decodes UTF-8 with or without a byte order mark, ignores undecodable bytes and handles a non-breaking space byte as a space. It strips surrounding whitespace and pads short rows with empty cells to the widest row. Check the original file if an identifier or unit appears truncated.

The following synthetic file has five header rows and six numbers.

```csv
Image Name,A
Number X Pixels,3
Number Y Pixels,2
Pixel Size,500 nm
Data Type,AT% x 100
100,200,300
400,500,600
```

With rows `[1-5]` removed, no columns removed and a scale factor of `0.01`, the retained array has shape (2, 3) and values 1 through 6 in at.%. The calibration is 0.5 µm per pixel. Map values use a decimal point. A comma in a CSV row normally separates fields. Decimal commas are also accepted in many **settings fields**, which use a separate parser.

- Row and column selections count from one. Enter individual numbers or inclusive ranges, for example `[1-5],8`. Repeated positions are removed once. Check whether a wide header introduced extra blank columns.
- A blank numeric cell represents a missing value. A non-numeric field left after cropping produces a row and column error in the processed grid. Inspect units and decimal notation before changing the crop.
- The data type reader checks the first 20 CSV records in the first 65,536 bytes. A declaration of AT% or WT% with multiplier 100 needs a scale factor of 0.01 to report quantified percentages. A percentage without a multiplier needs 1. Video is a grayscale signal. Counts and scaled counts are separate quantities.
- Pixel sizes can use nm, µm, um, mm, cm or m. A bare number is treated as µm per pixel. Check both axes of the acquisition and any scale conversion before accepting a suggestion.

## Check the published example

The three [sample files](../sample_data) have 512 columns and 384 rows after removing the first five rows. Use copies for experiments. Confirm that the maps correspond to the same field of view. Filenames and equal array dimensions alone cannot establish this.

| Input | Suggested short name for this example | Multiplier | Declared calibration in nm per pixel |
|---|---|---:|---:|
| Chlorine 500x.csv | Cl | 0.01 | 487.387717 |
| Iron 500x.csv | Fe | 0.01 | 487.387717 |
| Gray 500x.csv | Grey | 1 | 487.387721 |

With numerical replacements and masks off, the ratio Cl / Fe has 124 undefined pixels. The formula `100*Cl/(Cl+Fe)` has 60. The grayscale map has 306 pixels equal to 40 and 31,029 at or below 40. These are checks on this example, independent of the display palette.

## Choose a map export

| Property | Generate map CSV | Display quick CSV |
|---|---|---|
| First row | First row of numbers | Image name |
| Header | None | Six records for name, width, height, calibration, type and data basis |
| Numeric precision | Nine significant digits | Twelve significant digits |
| Display masks | Keeps the underlying processed values | Writes missing values at hidden positions |
| File encoding | Numeric text | UTF-8 with a byte order mark |

A generated map uses the output name. A ratio of A to B uses the stem `A_over_B`. A project prefix is optional. Generation replaces unsuitable filename characters and reserves unique paths. If a filename is already in use it can add a suffix such as `_2`. A fresh destination makes it easier to spot a missing result.

Use the appropriate reader for each file.

```python
import numpy as np

generated = np.loadtxt("A.csv", delimiter=",", ndmin=2)
display = np.loadtxt("A_display.csv", delimiter=",", skiprows=6, ndmin=2,
                     encoding="utf-8-sig")
print(generated.shape, display.shape)
```

Here `A_display.csv` is the name chosen for a separate quick export. The example assumes both files are in the current folder. Check the shape, coordinate system, processing settings and masks before comparing values.

## Read the other outputs

| File or command | What it contains |
|---|---|
| Figure files | PNG, JPEG or TIFF according to the format and resolution. A scaled variant can use the suffix `_with_scale`. |
| `line_profile.csv` | Metadata followed by a row starting with `distance_pixels`. Look for this row because the number of metadata lines varies. Calibrated lines add a physical distance column. The x and y columns contain unrounded coordinates. Each output has a plotted column and normalised curves also have the original samples. |
| Line coordinates quick export | Background name, start and end coordinates in pixels and the available calibration. |
| `area_analysis.csv` | One row per region and output with displayed quantity, units, eligible counts, statistics, physical area and analysis settings. Use `display_kind` to distinguish a mean, normalised mean and ratio of means. |
| `area_analysis_regions.csv` | Region name, colour, shape, count, bounding box, calibration, full outline and view information. In the outline field, a space separates x from y and a semicolon separates points. |
| `detail_area_analysis.csv` and `detail_regions.csv` | Statistics for the selected complete regions and the outlines visible in the detail window. Review the names when using manual selection. |
| Excel quick export | Regional comparison, detailed statistics, settings and available figures. Inspect the workbook for paths and file identifiers before sharing. |
| `Detailed explanations.docx` | Run settings, methods, source history, results and figures for the selected analysis. Check the list of outputs after any error. |
| `Project.elementti.json` | A [record of settings and source identities](projects.md). Retain the original CSV files separately. |

Selecting CSV, figures or Word controls which files Generate writes. Excel is available from the area page. The two CSV conventions, calibration fallbacks and incomplete desktop exports are described under [known limitations](known-limitations.md).

Keep the project JSON private. To credit selected files and remove source folders from a copy of an area workbook, follow the [publication guide](publication.md). The separate tool leaves the original exports in place.
