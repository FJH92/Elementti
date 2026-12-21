# Test and develop Elementti

[Overview](../README.md) · [Examples](python.md) · [Calculations](methods.md)

## Run from the source directory

Use a separate environment for each Python version. Run these commands in the directory containing `pyproject.toml`, `src`, `tests` and `sample_data`.

```bash
python -m pip install -e ".[desktop]"
python -m unittest discover -s tests -v
python -m elementti --check-demo
```

The desktop tests use the Qt offscreen platform by default. They exercise the wizard with temporary files and intercept dialogs. The builder tests simulate signing and installation. To run without Qt, install `python -m pip install -e .` in a fresh environment. The desktop tests will be skipped. The published sample check reads the files in the source checkout. The wheel contains the library and its image resources.

Optional statement coverage can be measured with coverage.py.

```bash
python -m pip install coverage
python -m coverage run --source=src,tools -m unittest discover -s tests
python -m coverage report -m
```

A coverage percentage describes statements reached by the test process. It cannot establish that every branch was checked or that an experimental interpretation is valid. Separate Python processes started by the tests can also execute statements outside the measured process.

## Find a test

| Test file | Main checks |
|---|---|
| [Package](../tests/test_package.py) | Python and command line agreement, missing inputs, safe destinations, assets and isolation from Qt. |
| [Processing](../tests/test_processing.py) | Threshold boundaries, rule order, numerical exports, progress and filenames. |
| [Numeric rules](../tests/test_numeric_rules.py) | Permitted formula functions, rejected expressions, units, missing values and replacements. |
| [Regions and profiles](../tests/test_regions_profiles.py) | Pixel membership, outline simplification, ratios, SD, normalisation, data basis, masks, calibration, line sampling and distance. |
| [Inputs and projects](../tests/test_inputs_projects.py) | Grid positions, acquisition suggestions, fingerprint review, format 4 round trips, older format indicators, relocation and a separate command process. |
| [Exports](../tests/test_exports.py) | Colour intervals, clipping, PNG, JPEG, TIFF, map and line CSV values, Excel cells and embedded Word images. |
| [Publication copies](../tests/test_publication.py) | CSV bytes and companion files, image pixels and credits, workbook paths, Word content, project exclusion and failed selections. |
| [Desktop](../tests/test_desktop.py) | Wizard steps, file review, group formatting, lines, pointer events, region edits, undo, detail view and quick exports. |
| [Entry points](../tests/test_entry_points.py) | Launch commands, repeatable demonstration and numerical checks on the published sample. |
| [Build and resources](../tests/test_build_resources.py) | Simulated dependency and signing decisions, frozen resource paths and icon selection. |

The tests use small synthetic data created in temporary directories and the published sample. The older-format tests use constructed records. When checking a specific historical release, also save a synthetic project with that release and compare its restored arrays, masks and missing positions.

## Compare changes with a reference run

1. Record the source revision, Python version, dependency versions, plotting backend and installed fonts. Work with copies of the same inputs and a fresh destination for each run.
2. Keep the source hashes, settings, generated outputs and quick exports separate. Compare the output names and check that all requested files exist.
3. Compare CSV bytes, dimensions, values, missing positions, units and mask counts. Recompute simple cases directly from the input cells. Include pixels exactly equal to a threshold, zeros and missing values.
4. Compare image bytes in the same environment. If the bytes differ, inspect pixels, layout, fonts, labels, scale bars and embedded metadata. A different rendering environment can alter images.
5. Check every project field, worksheet, Word table and embedded image. Identify run-specific timestamps, dataset identifiers, paths and archive packaging separately. Review every other difference. Reopen each project and compare the arrays.
6. Retest known failure cases. Preserving an existing behaviour for compatibility does not establish that it is desirable. See [known limitations](known-limitations.md).

## Locate the implementation

- [Settings](../src/elementti/settings.py), [source verification](../src/elementti/sources.py), [reading](../src/elementti/readers.py) and [projects](../src/elementti/projects.py) handle inputs and saved state.
- The [engine](../src/elementti/engine.py) coordinates [maps](../src/elementti/calculations.py), [formulas](../src/elementti/formulas.py), [masks](../src/elementti/masking.py), [profiles](../src/elementti/profiles.py) and [areas](../src/elementti/areas.py).
- [Figures](../src/elementti/figures.py) and [report writers](../src/elementti/reports) turn those results into files.
- The [desktop wizard](../src/elementti/gui), [command line](../src/elementti/cli.py) and [Python workflow](../src/elementti/workflow.py) call the shared engine. Keep GUI imports out of the base package entry point.
