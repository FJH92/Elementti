# Prepare copies for publication

[File formats](files.md) · [Citation](../CITATION.md) · [Project format](projects.md)

Use the [publication tool](../tools/prepare_publication.py) with individual, unedited Elementti 1.1.1 exports that you have permission to share. It works locally. It leaves the wizard, the normal exports and the original files unchanged. Keep your project JSON and source data in your private analysis folder.

## Check the selection

Open a terminal in the source directory that contains `pyproject.toml` and `tools`. Use the Python environment in which you installed Elementti. The script is included in the source distribution provided here. The installed wheel alone does not include it.

Replace the example credits with the name and organisation responsible for the files. The tool takes the paper citation, including both paper authors, from Elementti. Give the path to each export individually. If you have only a CSV or an image, omit the other paths.

```bash
python tools/prepare_publication.py --check --author "File author" --organisation "Organisation" "results/Fe.csv" "results/Fe.png"
```

This checks the proposed copies in memory. Read the review messages. To include a workbook, add its path explicitly, for example `"results/area_analysis_report.xlsx"`. Check that every filename listed in the message can be shared. Omit the workbook if any name is sensitive.

## Make a new folder

Repeat the command with the same files and replace `--check` with `--output` and a new folder name. The parent folder must already exist.

```bash
python tools/prepare_publication.py --output review --author "File author" --organisation "Organisation" "results/Fe.csv" "results/Fe.png"
```

A folder, project JSON, duplicate filename or existing destination stops the operation. If any file fails a check, resolve the issue or leave that file out and check the selection again. No files are uploaded.

## Inspect the copies

| File | What to check |
|---|---|
| CSV | The copy has the same bytes, including delimiters, line endings and any byte order mark. Keep `Fe.csv.citation.txt` with `Fe.csv`. The companion records the filename, SHA-256 digest, software version, file credits and paper citation. Check headings, acquisition details and names in the CSV itself. |
| PNG, JPEG or TIFF | Credits and the DOI are stored in the image metadata. The tool compares the decoded pixels, dimensions, colour mode and resolution. JPEG image data is copied without recompression. Inspect visible text, labels and annotations. Use original single-frame exports. |
| Word report | File properties and the metadata of embedded figures carry the credits. The report body, equations and tables stay intact. Read the source history, notes, dates and figure labels. |
| Excel area workbook | The tool replaces each recognised source path in **Analysis settings** with the corresponding filename. It checks the remaining cell values and adds credits to file properties and embedded figures. Inspect all sheets, including source filenames, region names and source fingerprints. |
| Project JSON | The tool refuses project files. Reopening the original analysis can depend on its saved paths and source identities. |

The checks look for common local paths and email addresses in text and reject unfamiliar Office layouts. They cannot identify every private detail. Images can contain identifying text, and a source fingerprint can link two reports to the same input. Inspect the copies before sharing them. If a name or label is sensitive, leave the file out until you have a reviewed export.

If you edit a report or convert an image later, check the credits and properties again. Other software can change or discard metadata.
