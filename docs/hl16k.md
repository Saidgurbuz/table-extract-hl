# What fits in 15,904 bytes?

[Run the example](../README.md#try-it) · [Readable Python](readable_hl16k.py) · [Counted source](../table_extract_hl/hl16k.py) · [Measurements](follow-up.md)

HL 16 KB predicts a **partition**. It must find two ordered lists of cuts and decide which neighboring slots share a cell. The first decision affects every row or column. The second can be local. For example, a line through the middle of a spanning label can still be an excellent row boundary in the other columns.

The design puts those two decisions in small learned models. The rest is geometry. All fitting happened offline. There is no neural network, OCR, OpenCV or model download at inference.

## The byte budget

| Contents of [hl16k.py](../table_extract_hl/hl16k.py) | Decimal bytes |
| --- | ---: |
| Code, imports, constants, two learned corrections and parameter reader | 11,761 |
| Encoded numerical arrays for both tree ensembles | 4,143 |
| **Total** | **15,904** |

The budget starts with a decoded grayscale array and ends with a rotation, two arrays of cut positions and a list of spans. Python, NumPy, file decoding, training and the CLI are separate. Run `wc -c table_extract_hl/hl16k.py` to check the count. The expanded version is for reading and tracing. Both versions include their own parameters.

A depth-four symmetric tree asks the same question at every node of a given level. Store four pairs of feature IDs and thresholds plus 16 signed one-byte leaf votes. That is 24 bytes per tree, or 6,120 bytes for all 255 trees before packing. The tree scores add, so their order is free. The four tests inside a tree can also be reordered if the 16 leaf addresses are permuted accordingly. The packer explores those 24 equivalent orderings, groups similar bytes, compresses with LZMA and encodes the result as Base85 text. Only numbers are compressed. The program never executes decoded code.

## 1. Turn the crop into measurements

Start at `predict` in the [readable implementation](readable_hl16k.py). The following function names refer to that file.

- **Straighten and restore.** `deskew` compares the alignment of intensity changes across 24 strips in both directions. Only a sufficiently strong improvement triggers resampling. `restore` uses first and second differences to choose between smoothing, sharpening or leaving pixels alone.
- **Find ink.** `prepare` uses an Otsu threshold and labels overlapping foreground runs on adjacent rows. Their dimensions, elongation and directional contrast help choose between upright and a clockwise quarter turn. A quantile of component heights supplies a ruler for thresholds. Filtering removes long strokes and isolated specks. A second pass looks for contrast against a dark background.
- **Find rules.** `edges` checks adjacent scanlines for changes greater than seven gray levels and requires a run of at least six pixels, usually about a glyph height. Transposing the image lets the same operation find vertical edges.
- **Sum regions cheaply.** `integral` stores cumulative ink counts. Subtracting the four corners recovers the ink inside a rectangle without scanning all its pixels again.

If strong continuous rules surround the contents on both axes, `ruled` can infer the grid and missing segments directly. Otherwise the algorithm keeps views at 1×, 0.6× and 1.3× that agree on orientation. Scaling changes the survival of narrow gaps and weak strokes.

## 2. Find separators with 117 trees

`cuts` proposes boundaries from gaps in print and peaks in straight edges. `proposals` looks along each possible cut and across strips on the other axis. A wrapped line in one column can look like an extra row. Several columns ending and restarting together are stronger evidence. Each candidate gets **153 measurements** including spacing, line support, alignment and occupancy.

The scorer compresses each measurement into an unsigned byte with `round(27 × log(1 + 15 × max(0, x)))`, clipped to 0–255. Four comparisons in each tree form a four-bit address. Here is the vote for one tree and one candidate, given its quantized measurements `q`.

```python
index = 0
for bit in range(4):
    feature, threshold = tree[2 * bit : 2 * bit + 2]
    index += int(q[feature] > threshold) << bit
vote = tree[8:].view("int8")[index]
```

`logits` does this for every candidate at once. `consensus_grid` multiplies the sum by 4/3 and adds 1 for rows or 3 for columns. A column missed by the simple grid loses 3 points on the native view. The scores are in decision units. They do not represent probabilities.

Each auxiliary view maps cuts back into native coordinates. A match must be mutual nearest neighbors within one estimated print height. An unmatched cut gets −15 when that view has candidates. Auxiliary scores are capped at ±30 and averaged before adding to the native score. A bounded correction can still move a close decision. Positive final scores become cuts.

## 3. Find spans with 138 trees

`consensus_spans` projects the **same chosen grid** into every scale. The coordinates now refer to the same logical slots, even if different views initially preferred different cuts.

`intervals` considers consecutive slots within one strip, up to 35 slots at a time. Early checks prune unlikely groups. **135 measurements** describe surviving candidates. Does ink cross the internal cut? Does a label sit in the middle of the proposed region? Does a heading have several populated child cells below it? How do the ends compare with ordinary entries in other strips?

A second set of trees scores each interval. Multiply the sum by 1.6, then subtract 9 for rowspans or 7 for colspans. Native column spans have additional geometric adjustments for headings. Identical intervals receive supporting scores from the other views, limited to ±40 per view. The averaged auxiliary support is added to the native score.

## 4. Reconsider close calls

Two short fitted formulas target candidates whose combined score has **absolute value below 23**. Each uses 12 quantized geometric measurements and four context terms. The cut correction uses native strength, the weakest auxiliary vote, the best score on the axis and the count above zero. The span correction uses the combined score, support at the same start, support in the same strip and the auxiliary mean. Either count can include the candidate itself.

| Decision | Maximum change | Acceptance after correction |
| --- | ---: | --- |
| Separator | ±13 | Score above zero |
| Span | ±15 | Nonnegative score, subject to conflicts |

Stronger decisions keep their scores. Training used separate documents for the cut correction and out-of-fold interval scores for the span correction. The final coefficients were selected by forward ridge regression and rounded. The trees themselves came from larger CatBoost ensembles, reduced and refitted with integer votes.

### One boundary, end to end

On the [observatory drawing](../examples/observations.png), HL 16 KB examines ten row cuts and fifteen column cuts. The last horizontal candidate lies 473 pixels below the top. The 117 native tree votes sum to −2, so the native score is 4/3 × (−2) + 1 ≈ −1.67. The two matched views score −0.33 and −1.67. Their mean adds another −1.00. The cut correction adds 2.91, moving the combined score from −2.67 to **+0.24**. This cut separates the last blue and red observations. All displayed values are rounded.

<p align="center">
  <a href="../demo/hl16k-cut.png"><img src="../demo/hl16k-cut.png" width="540" alt="An illustrated seventh row with the signed scores at each scale and the learned correction."></a>
</p>

Given that grid, 61 vertical and 70 horizontal candidate intervals survive the first filters at native resolution. For the label “North”, the native score of 13.4 and auxiliary support of 17.4 give 30.8. This is outside the correction band. The program accepts it as a two-row span. The drawing was selected to illustrate a successful close decision. It is separate from the evaluation sets.

## 5. Return a partition

Each strip accepts nonoverlapping intervals in descending score order. `rectangles` reconciles both directions. Imagine slots as dots and accepted links as short paths joining adjacent dots. A full rectangle of height *h* and width *w* has *hw* dots and *2hw − h − w* links. The component check tolerates two missing links but rejects an L shape with a missing corner. Remaining slots stand alone.

The output cannot recover unobservable intent. A left-aligned heading over empty slots can have the same pixels as a single entry followed by blank cells. Perspective distortion, dense wrapped print and historical scans also remain difficult. [See the sampled study and its limits.](follow-up.md)
