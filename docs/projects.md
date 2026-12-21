# Project files and settings

[Overview](../README.md) · [File formats](files.md) · [Python guide](python.md) · [Calculations](methods.md)

## Save and reopen a run

Generate writes a UTF-8 JSON file with the extension `.elementti.json`. Store the project and the original maps together outside the installation folder. A project stores settings and source identities. It does not contain copies of the input matrices.

To reproduce an analysis, choose **Open project** on the Files page and **Reopen original analysis**. If the files have moved, locate them in their new folder. Check their names and verification status. Inspect the saved crop, calibration, display settings, line and region locations, then generate into a new folder.

To process a different acquisition, choose the option to apply settings to a new dataset. Match each new file to its intended role. Review every setting and redraw any outline whose physical position has changed. A template creates a new dataset identity. A matching filename, shape or pixel size cannot establish registration.

## Source verification

The project records an input fingerprint, including SHA-256 and byte count. The current reader also checks for changes in size or modification time during reading. Even a change in line endings can affect the digest. A successful match verifies file contents against the recorded baseline. It cannot verify the instrument calibration.

| Source status | How to proceed |
|---|---|
| Unchanged | The current bytes match the recorded identity. Check the analysis settings. |
| Changed | Locate the original or explicitly review and document the new contents in the wizard. |
| Unverified | No usable saved fingerprint is available. Review the file and establish a baseline in the wizard. |
| Missing | Locate the required file. |
| Unreadable | Resolve the reading problem and repeat the check. |

If a file changes while a review is open, repeat the review. The unattended interface accepts unchanged sources for complete format 4 projects. A project with incomplete settings can require review even when the file digests match. For example, restoring a missing region colour can change the stored area settings.

## Initial settings

The wizard keeps settings in the project. This version has no separate user-wide preferences file. To reuse settings outside the package, keep a reviewed project and use the new-dataset workflow. Record any laboratory-specific decisions with the experiment. No changes to the installed source are needed.

| Setting | Initial behaviour and checks |
|---|---|
| Preprocessing | New inputs start with rows `[1-5]` removed and no removed columns. The wizard initially suggests 1 for names recognised as grayscale and 0.01 for others. A new Python `FileReadSettings` has a scale factor of 0.01 and a blank calibration. Always check both. |
| Calibration | The wizard attempts to detect the pixel size. A blank field leaves calibration unavailable. A bare value means µm per pixel. A conflicting width and height needs manual review. |
| Masks and noise | The main switch and individual groups start off. A grayscale rule initially targets all outputs. Lower limits act before conditional replacements. |
| Display | New display settings use continuous colours, automatic limits and a colour bar on the right. The wizard can suggest a palette based on the name. For example, a slash suggests plasma, Fe suggests inferno and grayscale names suggest gray. These choices do not establish the quantity. |
| Scale bar | Initially off. A blank length requests automatic selection. The initial colour is white and the position is lower right. |
| Line profile | Initially off. The initial mode uses raw curve values from the processed arrays. The line uses the background calibration. |
| Area analysis | Initially off. New analyses use scaled inputs, exclude masked pixels and use common pixels. Relative composition, detail view and error bars start off. Inspect these choices explicitly when reusing an old project. |
| Generate | Figure, CSV and Word output start on. The initial figure format is PNG at 300 dpi. Choose a destination and check the options before generating. |

See the [settings classes](../src/elementti/settings.py) for the complete field list and the [known limitations](known-limitations.md) for circumstances where an earlier value can survive a failed edit.

## Read the JSON

The current software version is `1.1.1` and the project format is the integer `4`. They serve different purposes. The [project reader and writer](../src/elementti/projects.py) define how fields are restored.

| Fields | Meaning |
|---|---|
| `app`, `app_version`, `project_format`, `saved`, `developer`, `citation`, `demo` | Program, schema, UTC save time, attribution and demonstration flag. |
| `files` | Ordered entries with name, filename, absolute path, file settings and source identity. |
| `acquisition_reference_index` | Zero-based position of the reference in that list, or null. |
| `source_manifest`, `source_provenance` | Source records, verification status, dataset identifier, mode and review decisions. |
| `selected_maps`, `selected_ratios`, `selected_formulas` | Ordered direct names, numerator and denominator pairs, and named expressions. |
| `masking_and_noise_settings` | Group switches, per-input floors, ordered replacements and grayscale rules. |
| `display_settings`, `scale_bar_settings`, `data_min_max_by_output` | Per-output display fields, scale choices and saved ranges. Recalculate ranges after loading the current inputs. |
| `line_profile_settings` | Background, endpoints, selected curves, normalisation and labels. |
| `area_analysis_settings` | Background, selected outputs, grid signature, regions with identifiers and points, data basis, statistics and detail choices. |
| `output_options` | Project prefix, folder, export switches, figure format and resolution. |

## Earlier files

The v1.1.0 project format is 1. Old projects without fingerprints require source review. The reader can supply missing fields from defaults and ignore unknown settings. Project files from newer formats are rejected. A summary JSON produced by an early release is a different record and cannot be assumed to reopen as a project.

When outlines lack a verified grid or the image crop changes, inspect the map and original outlines before choosing **Use current grid**. Redraw if the physical registration cannot be established.

**Before sharing**, inspect project paths, filenames, region names, source hashes and free-text review decisions. Keep a complete private copy for reproducibility. Workbooks and Word reports can contain identifying information as well.
