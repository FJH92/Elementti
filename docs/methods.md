# How Elementti 1.1.1 calculates results

[Start here](../README.md) · [File formats](files.md) · [Project settings](projects.md) · [Limitations](known-limitations.md)

## What is measured

Elementti starts with exported maps. A pixel can represent a concentration, a count or an image intensity. Confirm the quantity, units and scale factor in the original export. Averaging a map does not refit spectra or perform matrix corrections. For the upstream requirements of quantitative EDS mapping, see [Newbury and Ritchie, 2019](https://doi.org/10.1017/S143192761901482X).

The [Elementti article](https://doi.org/10.1016/j.softx.2026.102826) describes v1.0.0. The sections below document the implementation in 1.1.1. A program setting such as a minimum value, a mask limit or a choice of pixels needs an analytical justification for the sample in question. The references do not establish suitable thresholds for an individual specimen.

## From input to output

1. Remove selected rows and columns. Multiply each retained number by its input scale factor. Blank cells become `NaN`. In the Python interface, `load_raw_arrays()` returns these **cropped and scaled** arrays.
2. Apply enabled lower limits to copies of those arrays. For a finite value *x* and floor *f*, a match means *x* ≤ *f*. A value already equal to *f* is counted. Missing values stay missing at this step.
3. Apply conditional replacements in table order. Each rule reads the current source array, including earlier changes. It writes the replacement to matching positions in the target. A finite source can cause a missing target to be filled.
4. Calculate direct maps, ratios and formulas from the resulting arrays. For area analysis, the initial data basis is the scaled input. Selecting modified values includes steps 2 and 3.
5. Apply display masks separately. Their comparisons use the scaled source before floors and replacements. The visible range ignores masked and non-finite pixels. A fully hidden output has no visible minimum or maximum.

| Comparison | Matching finite values |
|---|---|
| Below | *x* ≤ *a* |
| Above | *x* ≥ *a* |
| Between | min(*a*, *b*) ≤ *x* ≤ max(*a*, *b*) |
| Outside, for grayscale masks | *x* < min(*a*, *b*) or *x* > max(*a*, *b*) |

**Example.** A grayscale rule called “below 40” includes pixels equal to 40. An outside rule with limits 40 and 80 excludes both endpoints from the mask. The Word report can count rule matches even where the target already had the replacement value. Record the original inputs and the rules if a study needs counts of values that actually changed.

A measured zero, a missing cell, a value below an instrument detection limit and a deliberately substituted value have different meanings. The program cannot infer which meaning applies. In particular, a positive floor on a denominator can turn an undefined ratio into a finite result and alter regional statistics.

## Ratios and formulas

For each pixel with a finite quotient, the direct ratio is *A/B*. Division by zero and other non-finite quotients give `NaN`. Both maps must have the same shape. Verify that the same coordinates refer to the same physical position.

Use input names in formulas. Enclose names containing spaces, symbols or reserved words in brackets, as in `[Map A] / [Map B]`. An expression can contain at most 500 characters and must refer to an input. Use `**` for powers. The supported syntax includes parentheses, unary signs and the operators `+`, `-`, `*` and `/`.

| Functions | Meaning |
|---|---|
| `sqrt`, `abs`, `exp` | Square root, absolute value and exponential |
| `log`, `ln`, `log10`, `log2` | Natural, natural, base 10 and base 2 logarithms |
| `sin`, `cos`, `tan` | Trigonometric functions with angles in radians |
| `min`, `minimum`, `max`, `maximum` | Elementwise comparison of two arguments |
| `clip(x, low, high)` | Restrict values to the supplied interval |

The constants are `pi`, `e` and `nan`. Non-finite array results become `NaN`. A scalar subexpression such as `1/0` in `A+(1/0)` can raise an error before the map operation. An expression returning a percentage of selected signals, such as `100*A/(A+B)`, is meaningful only if the inputs have compatible units and scales.

## Calibration and line profiles

A single calibration *p* in micrometres per pixel applies to both directions. Check the original pixel width and height, orientation, registration and any non-contiguous removals. A retained 3 by 3 array with its centre column removed has a gap in its original field of view. Line distances use indices in the retained array. Grid checks cannot prove physical registration.

The origin is the centre of the upper left pixel. The horizontal coordinate *x* increases to the right and *y* increases downwards. For length *L* in pixels, the engine samples **max(2, ceil(L) + 1)** uniformly spaced positions including both endpoints. It rejects a zero-length line. It rounds both coordinates to the nearest integer, with exact halves going to the even integer, and clips the lookup indices to the map. This is nearest-neighbour sampling. [Lehmann, Gönner and Spitzer, 1999](https://doi.org/10.1109/42.816070) review image interpolation methods. The sample count and rounding convention here are implementation choices.

Distance uses the unrounded positions. From (0, 0) to (1, 1) the three samples read (0, 0), (0, 0) and (1, 1). The total distance is √2 pixels. The plot uses the background calibration. Without a usable calibration it shows pixels. Positive total lengths below 1 µm use nm, lengths from 1 µm up to but excluding 1,000 µm use µm, and longer lines use mm.

- **Raw values** shows samples of the numerically processed output. The display mask does not remove samples from the line.
- **Normalize 0-1** subtracts the finite minimum and divides by the finite range. A constant finite curve becomes zero.
- **Normalize by maximum** divides by the finite maximum unless it is zero. Negative maxima retain their mathematical sign in the division.

A manual scale bar of length *s* µm covers *s/p* pixels. It must cover at least 10 pixels and no more than half the image width. Automatic selection aims for 22.5% of the width, with preference for candidates between 18% and 25%. A very narrow image can use a quarter of its width. Check every exported bar.

## Shapes and detail views

Area calculations use pixel centres, including the boundary. Rectangles and squares use opposite corners. Ellipses and circles use the corresponding bounding box and the ellipse equation. Polygons use a non-zero winding test with a boundary check. [Hormann and Agathos, 2001](https://doi.org/10.1016/S0925-7721%2801%2900012-8) explain the distinction between winding and even–odd rules. Inspect crossing outlines carefully.

Freehand paths use the Ramer–Douglas–Peucker method described by [Ramer, 1972](https://doi.org/10.1016/S0146-664X%2872%2980017-0) and [Douglas and Peucker, 1973](https://doi.org/10.3138/FM57-6770-U75U-7727). Elementti removes consecutive duplicate points, simplifies by point-to-segment distance and rounds retained coordinates to two decimals. The initial tolerance is 0.35 pixels. It increases by a factor of 1.5 until at most 1,500 points remain.

**Worked example.** On a 5 by 5 map, draw a path through (0, 0), (2, 0.2), (4, 0), (4, 4) and (0, 4). With a tolerance of 0.1 pixels, 22 centres lie inside or on the outline. The default simplification removes the shallow indentation and includes 25. Check the exported outline and count when a boundary passes near pixel centres.

A detail window has a minimum span of two pixels where the map permits. A visible region must contain a pixel centre in the window. Manual selection uses region identifiers. Statistics always refer to complete selected regions. Exported detail outlines follow visibility, so review their names alongside a manually selected chart.

## Regional statistics

The region area is the number of enclosed centres times *p*² in µm² when calibrated. The table distinguishes total, masked, empty, undefined and used pixels. With mask exclusion enabled, the engine combines masks for each output and its input maps. Common-pixel mode excludes the union of those masks and requires finite inputs for all selected quantities. A ratio uses the finite numerator and denominator for this check. A zero denominator can still give an undefined pixel ratio.

For the retained finite values, the table gives the arithmetic mean, median, minimum, maximum and sample standard deviation. The variance divisor is *n* − 1. With one value there is no sample deviation. With zero values there is no mean. Spatial variation alone does not quantify measurement uncertainty.

| Statistic for A divided by B | Definition | Example with A = (1, 2, 3) and B = (0, 1, 2) |
|---|---|---|
| Mean of pixel ratios | Average the finite quotients. | The two finite values 2 and 1.5 give **1.75**. |
| Ratio of means, shown in the region chart | Divide the two input means on the same eligible pairs. | All three pairs contribute. The means 2 and 1 give **2**. |

A zero denominator mean leaves the regional ratio undefined. The displayed ratio has no SD bar. The distinction between the two estimators is mathematical. See [Egghe, 2012](https://doi.org/10.1016/j.joi.2011.12.007). The choice of eligible pairs is specific to Elementti.

Relative composition requires at least two selected non-grayscale input maps with compatible at.% or wt.% declarations and scales. It forces common pixels. If *T* is the positive sum of the selected non-negative regional means, the displayed percentage is 100 × mean / *T*. The plotted deviation is 100 × SD / *T* using the same fixed total. Only the selected elemental means enter that total. The result is a relative share of the selected set.

## Reading colours

Manual intervals use their lower boundary and exclude the next boundary. An internal boundary belongs to the higher interval. Values beyond the limits take the end colours. The figure can therefore hide numerical differences. Compare values in the appropriate [CSV export](files.md), confirm which colours represent missing and masked pixels and inspect the labels at the limits. For guidance on perceptual uniformity and accessibility, see [Crameri, Shephard and Heron, 2020](https://doi.org/10.1038/s41467-020-19160-7).
