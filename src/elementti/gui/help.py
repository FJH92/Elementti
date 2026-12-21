"""Display the workflow guide, terminology and method descriptions."""

from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPushButton, QTextBrowser, QVBoxLayout

HELP_OVERVIEW = (
    "## How Elementti works\n"
    "Elementti turns the CSV files exported from SEM-EDS elemental mapping into publication-ready figures, ratio "
    "maps, line profiles, area analyses and processed CSV files, in nine steps. The steps are listed on the left; click a finished "
    "step to go back to it, and Next brings you forward again.\n"
    "1. Files: choose the CSV files (one map per file), load the demo, or open a saved project.\n"
    "2. Names: give each file a short name such as Cl, Fe or Grey.\n"
    "3. Outputs: choose the maps, ratios and formulas to make.\n"
    "4. Preprocessing: remove header rows and columns, set the scale factor and the pixel size.\n"
    "5. Masking and noise removal (optional): hide background or pores, protect small values, replace values by a rule.\n"
    "6. Display: colour scales, colour bars and scale bars, with a live preview.\n"
    "7. Line profile (optional): values along a line drawn on a map.\n"
    "8. Area analysis (optional): mean values inside regions drawn on a map, to compare their composition.\n"
    "9. Generate: choose the folder and save everything.\n"
    "The calculations are done in this order: rows and columns are removed, the scale factor is applied, "
    "low-value protection and then conditional replacement change the values, and the ratios and formulas are "
    "calculated from the result. Greyscale masking only hides pixels in the figures; it never changes the values. "
    "In the area analysis, the masked pixels can be left out of the region values."
)


HELP_WORDS = (
    "## Words used\n"
    "Map: one CSV file, a table of numbers with one value per pixel.\n"
    "Pixel size: the width of one pixel in µm; needed only for scale bars, for distances along a line profile "
    "and for the area of a region.\n"
    "Scale factor: every value of a map is multiplied by it (for example 0.01 turns 250 into 2.5).\n"
    "Ratio: one map divided by another, pixel by pixel.\n"
    "Formula: a calculated map, such as (Cl + Fe) / O.\n"
    "NaN (not a number): an empty pixel, for example after a division by zero; it is left blank in figures.\n"
    "Mask: pixels hidden in the figures and drawn in one colour, chosen with a greyscale or reference image.\n"
    "Colormap: the colour scale used for continuous values (for example viridis).\n"
    "Colour bar (guide bar): the bar next to a map that shows which colour means which value.\n"
    "Bins: value intervals with one colour each, instead of a continuous colour scale.\n"
    "Line profile: the values of one or more outputs along a straight line drawn on a map.\n"
    "Area analysis: the mean values of one or more outputs inside regions drawn on a map (rectangle, square, "
    "ellipse, polygon or freehand)."
)


def _help_html(text: str) -> str:
    """'## Heading' lines become headings, lines starting with four spaces become formulas, others paragraphs."""
    import html as _html

    out = []
    for raw in str(text).split("\n"):
        block = raw.strip()
        if not block:
            continue
        if block.startswith("## "):
            out.append(
                f'<h3 style="color:#20334B; margin:14px 0 4px 0;">{_html.escape(block[3:])}</h3>'
            )
        elif raw.startswith("    "):
            out.append(
                f"<p style=\"margin:4px 0 4px 28px; font-family:Cambria, 'Times New Roman', serif; "
                f'font-size:15px; white-space:pre;">{_html.escape(block)}</p>'
            )
        else:
            out.append(f'<p style="margin:3px 0;">{_html.escape(block)}</p>')
    return "".join(out)


def show_help(parent, title: str, text: str, extras: bool = True):
    """Open the instructions for the selected topic."""
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(840, 680)
    v = QVBoxLayout(dlg)
    view = QTextBrowser()
    view.setOpenExternalLinks(False)
    view.setStyleSheet("font-size:14px;")
    view.setHtml(_help_html(text + ("\n" + HELP_OVERVIEW + "\n" + HELP_WORDS if extras else "")))
    v.addWidget(view, 1)
    buttons = QDialogButtonBox(QDialogButtonBox.Close)
    buttons.rejected.connect(dlg.reject)
    v.addWidget(buttons)
    dlg.help_view = view
    if getattr(show_help, "no_exec", False):  # tests
        return dlg
    dlg.exec()
    dlg.deleteLater()
    return dlg


METHOD_DETAILS = {
    "preprocessing": (
        "How preprocessing works",
        (
            "## Rows and columns to remove\n"
            "An exported CSV file often starts with a few lines of information (instrument, map name, pixel size) "
            "before the numbers. These rows, and any columns that are not part of the map, are removed first. Numbers "
            "start at 1 for the first row or column. A range is written in brackets, and ranges and single numbers can "
            "be combined:\n"
            "    [1-5], 17   removes rows 1, 2, 3, 4, 5 and 17\n"
            "Every remaining cell must be a number; an empty cell becomes an empty pixel (NaN).\n"
            "## Scale factor\n"
            "Every value is multiplied by the scale factor:\n"
            "    value used = value in the file × scale factor\n"
            "Example: element maps exported as atomic percent × 100 use 0.01, so 250 in the file becomes 2.5. A "
            "greyscale image normally uses 1.0. Every threshold on the later pages refers to the scaled values.\n"
            "## Pixel size\n"
            "The pixel size (µm per pixel) is read from the information rows of the file when it is there, and any unit "
            "(nm, µm, mm, cm or m per pixel) is converted to µm:\n"
            "    1874.568 nm/pixel = 1.874568 µm/pixel        0.001874568 mm/pixel = 1.874568 µm/pixel\n"
            "It is needed only for scale bars, for distances along a line profile and for the area of a region."
        ),
    ),
    "ratios_formulas": (
        "How ratios and formulas work",
        (
            "## Ratio maps\n"
            "A ratio is calculated pixel by pixel from the values after preprocessing, low-value protection and "
            "conditional replacement:\n"
            "    ratio = numerator / denominator\n"
            "A division by zero, or any other result that is not a finite number, becomes an empty pixel (NaN), left "
            "blank in the figure and written as nan in the CSV file.\n"
            "Example: Cl = 2.0, 0.5, 1.2 and Fe = 4.0, 0.0, 0.3 give Cl / Fe = 0.5, empty, 4.0.\n"
            "Very small denominators give very large ratios; low-value protection (step 5) prevents this.\n"
            "## Formulas\n"
            "A formula makes a new map from the input maps, pixel by pixel. It can use the map names, numbers, "
            "parentheses, + − * / and ** (power), and the functions sqrt, log (= ln), log10, log2, exp, abs, sin, cos, "
            "tan, min, max (two maps or values) and clip(x, low, high). Names with spaces or symbols are written in "
            "square brackets, for example [Fe 100X].\n"
            "Example: (Cl + Fe) / 2 with the values above gives 3.0, 0.25 and 0.75.\n"
            "As for ratios, results that are not finite numbers (for example log10 of 0) become empty pixels."
        ),
    ),
    "grayscale_mask": (
        "How greyscale masking works",
        (
            "## What it does\n"
            "A greyscale or reference image marks the pixels that should not be interpreted, for example background, "
            "pores or cracks. These pixels are hidden in the figures and drawn in the chosen mask colour. The values "
            "themselves are not changed: the processed CSV files, ratios and formulas keep every pixel. In the area "
            "analysis (step 8) the masked pixels can be left out of the region values, so that pores or resin inside a "
            "region do not pull its mean.\n"
            "## The conditions\n"
            "Each rule tests the scaled values of its source image (before low-value protection and conditional "
            "replacement). A pixel is masked when:\n"
            "    below A:        value ≤ A\n"
            "    above A:        value ≥ A\n"
            "    between A, B:   A ≤ value ≤ B\n"
            "    outside A, B:   value < A  or  value > B\n"
            "A rule can apply to all outputs or to one output. A pixel is masked when any of the rules for that output "
            "masks it.\n"
            "## Example\n"
            'Grey = 45, 120, 200 and the rule "Grey below 60": the first pixel is masked. For Fe = 1.8, 2.5, 3.1 '
            "the figure shows the first pixel in the mask colour, and the automatic colour range becomes 2.5 to 3.1 "
            "instead of 1.8 to 3.1, because masked pixels are left out of the data minimum and maximum."
        ),
    ),
    "low_value": (
        "How low-value protection works",
        (
            "## What it does\n"
            "Every value at or below the chosen minimum is set to that minimum, in the map chosen:\n"
            "    if value ≤ minimum:   value = minimum\n"
            "Empty pixels stay empty. This is done before conditional replacement, ratios and formulas, and it "
            "changes the values written to the processed CSV files.\n"
            "## Why\n"
            "A ratio with a very small denominator becomes very large or infinite, and a few such pixels can dominate "
            "the colour scale.\n"
            "## Example\n"
            "Fe = 0.0, 0.02, 0.3 and Cl = 2.0, 0.5, 1.2. Without protection Cl / Fe = empty, 25, 4. With a minimum "
            "of 0.05 for Fe, Fe becomes 0.05, 0.05, 0.3 and Cl / Fe = 40, 10, 4."
        ),
    ),
    "conditional": (
        "How conditional replacement works",
        (
            "## What it does\n"
            "Where the condition map meets the condition, the target map is set to the chosen value:\n"
            "    if condition map is above A (value ≥ A):     target = replacement value\n"
            "    if condition map is below A (value ≤ A):     target = replacement value\n"
            "    if condition map is between A and B (A ≤ value ≤ B):   target = replacement value\n"
            "Both maps must have the same size. The rules are applied one after the other, in the order of the "
            "table, after low-value protection and before ratios and formulas; a later rule sees the values changed by "
            "an earlier one. The changed values are written to the processed CSV files.\n"
            "## Example\n"
            'The rule "if Fe is above 70, set Cl to 0" with Fe = 65, 70, 82 and Cl = 1.5, 2.0, 2.4 gives Cl = 1.5, '
            "0, 0 (70 counts as above, because the test includes the limit).\n"
            "Use a rule only when it has a clear physical or analytical reason."
        ),
    ),
    "colour_scales": (
        "How the colour scales work",
        (
            "## Continuous colour scale\n"
            "Each value gets a colour from the colormap according to its place between the display minimum and "
            "maximum:\n"
            "    position = (value − Disp min) / (Disp max − Disp min)        0 = first colour, 1 = last colour\n"
            "When Disp min or Disp max is left blank, the data minimum or maximum of the visible pixels is used (masked "
            "and empty pixels are left out). Values beyond a chosen limit get the end colour, and the end of the colour "
            "bar is labelled with ≤ or ≥.\n"
            "Example: Fe from 1.8 to 3.4 with Disp max 3: 2.4 is in the middle of the scale, 3.4 gets the top colour, "
            "and the top of the colour bar reads ≥3.\n"
            "## Manual bins\n"
            "The boundaries divide the values into intervals, and each interval gets one colour, so one colour fewer "
            "than boundaries is needed. A value belongs to the interval that starts at or below it:\n"
            "    boundary(k) ≤ value < boundary(k + 1)   →   colour k\n"
            "Example: boundaries 0, 0.5, 1, 1.5, 3 with blue, green, orange, red. 0.2 is blue, 1.2 is orange, and 3.4 "
            "(above the last boundary) gets the last colour, red, with ≥3 on the colour bar. A value below the first "
            "boundary gets the first colour.\n"
            "## Empty and masked pixels\n"
            "Empty pixels (NaN) are left blank. Masked pixels are drawn in the mask colour on top of the map."
        ),
    ),
    "scale_bar": (
        "How the scale bar works",
        (
            "## Length\n"
            "The scale bar uses the pixel size of the output (step 4). A ratio or formula can have a scale bar only "
            "when all the maps it uses have the same pixel size.\n"
            "When the length is left blank, Elementti chooses a round length (1, 2, 5, 10, 15, 20, 30, 50 or 100 times "
            "a power of ten) close to 22.5 % of the map width, preferably between 18 % and 25 %, never shorter than "
            "10 pixels or 5 % of the width and never longer than half the width:\n"
            "    bar in pixels = length (µm) / pixel size (µm per pixel)\n"
            "Example: the demo maps are 512 pixels wide at 0.1 µm per pixel, so 51.2 µm wide; 22.5 % is 11.52 µm and "
            "the round length chosen is 10 µm, a bar of 100 pixels.\n"
            "A length you type must give a bar of at least 10 pixels and at most half the map width. The label is "
            "written in nm, µm or mm, whichever reads best."
        ),
    ),
    "line_profile": (
        "How the line profile works",
        (
            "## Sampling along the line\n"
            "The line from the start point to the end point is divided into equal steps of about one pixel:\n"
            "    L = √((x_end − x_start)² + (y_end − y_start)²) pixels        number of points = ⌈L⌉ + 1\n"
            "At each point the value of the nearest pixel is taken. The distance is converted with the pixel size "
            "when there is one (and shown in nm, µm or mm), otherwise it is given in pixels.\n"
            "Example: from (40, 50) to (470, 330) the line is 513.13 pixels long and is sampled at 515 points; at 0.1 "
            "µm per pixel it is 51.31 µm long.\n"
            "## Normalization\n"
            "    raw values:            unchanged\n"
            "    normalize 0-1:         (value − minimum) / (maximum − minimum)\n"
            "    normalize by maximum:  value / maximum\n"
            "minimum and maximum are those of the values along the line. Example: 2.0, 3.5, 5.0 become 0, 0.5, 1 "
            "(0-1) or 0.4, 0.7, 1 (by maximum).\n"
            "## Two y-axes\n"
            "When value maps and ratio-like outputs (ratios, and formulas that divide) are plotted together, the ratios "
            "use a second y-axis on the right, so both remain readable."
        ),
    ),
    "area_analysis": (
        "How the area analysis works",
        (
            "## Which pixels belong to a region\n"
            "A region is drawn on the map as a rectangle, a square, an ellipse, a polygon or a freehand outline. "
            "Positions are in pixels: pixel (x, y) is in column x and row y, counted from 0 at the top-left corner, and "
            "its centre is at the whole numbers x and y. A pixel belongs to a region when its centre lies inside the "
            "outline.\n"
            "Example: a rectangle from (10, 20) to (49, 39) holds 40 × 20 = 800 pixels.\n"
            "## Mean and spread\n"
            "For every output, the values of the n pixels used are averaged; the spread is the sample standard "
            "deviation:\n"
            "    mean = (sum of the values) / n        SD = √( sum of (value − mean)² / (n − 1) )\n"
            "Empty pixels (NaN) are always left out. Pixels hidden by greyscale masking (pores, resin, background) are "
            "left out when 'Leave out masked pixels' is on. The values are those after preprocessing, low-value "
            "protection and conditional replacement, as in the processed CSV files.\n"
            "Example: Fe = 60, 62, 58 and 20 in a region, where the last pixel is a masked pore. With masked pixels left "
            "out the mean is 60 and the SD is 2; with the pore included the mean is 50.\n"
            "The median, minimum and maximum are saved in the CSV file as well.\n"
            "## What the mean is, and what it is not\n"
            "Every pixel counts equally. When the maps hold quantified values (atomic or weight percent in every "
            "pixel), the region mean is the average of the pixel compositions. That is close to, but not the same as, "
            "an area analysis in the microscope software, which quantifies the summed spectrum of the area. When the "
            "maps hold counts, the mean is an intensity, not a composition.\n"
            "## Normalising to 100\n"
            "When this is on, the means of the selected element maps are rescaled so that they add up to 100:\n"
            "    normalised mean = 100 × mean / (sum of the means of the selected element maps)\n"
            "Example: Fe = 30, O = 15 and Cl = 5 become 60, 30 and 10. Ratios, formulas and greyscale images are not "
            "part of the sum.\n"
            "## Ratios\n"
            "For a ratio map two numbers are saved: the mean of the pixel ratios, and the ratio of the region means,\n"
            "    ratio of means = mean(numerator) / mean(denominator)\n"
            "taken over the pixels where both maps have a value. The chart and the results table show the ratio of "
            "means, because single pixels with a very small denominator can dominate the mean of the pixel ratios.\n"
            "Example: Cl = 2.0, 0.5, 1.2 and Fe = 4.0, 0.1, 0.3 give the pixel ratios 0.5, 5 and 4 (mean 3.17), but a "
            "ratio of means of 3.7 / 4.4 = 0.84.\n"
            "## Area\n"
            "    area = number of pixels in the region × (pixel size)²\n"
            "Example: 1200 pixels at 1.874568 µm per pixel are 4217 µm²."
        ),
    ),
}


def show_method(parent, key: str):
    """Show the method explanation for this page."""
    title, text = METHOD_DETAILS[key]
    return show_help(parent, title, text, extras=False)


def how_button(parent, key: str, text: str = "How it works") -> QPushButton:
    """Make a button that opens the corresponding explanation."""
    button = QPushButton(text)
    button.setToolTip(METHOD_DETAILS[key][0] + ": the method in full, with an example")
    button.clicked.connect(lambda _checked=False, p=parent, k=key: show_method(p, k))
    return button
