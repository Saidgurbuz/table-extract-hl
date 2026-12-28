# How TableBytes finds cells

[The 997-byte program](../tablebytes/small.py) and [the expanded version](readable.py) implement the same decisions. The drawing illustrates the ruled path. Remove the lines and the small program has to rely on whitespace.

## Four shifts test eleven pixels

Suppose a pixel gets a vote whenever its brightness differs from the pixel above by more than eight levels. Text produces plenty of these votes. A long horizontal border produces **consecutive** votes.

```python
def eleven(mask, axis):
    for shift in (1, -2, 4, -3):
        mask = mask & np.roll(mask, shift, axis)
    return mask
```

Each pass compares the current result with a shifted copy of itself. The positions required at the center expand from one to eleven. In the table below, offsets count backwards from the output position.

| Shift | Required offsets | Length |
| ---: | --- | ---: |
| Start | 0 | 1 |
| +1 | 0 to 1 | 2 |
| −2 | −2 to 1 | 4 |
| +4 | −2 to 5 | 8 |
| −3 | −5 to 5 | 11 |

The final test is centered. A broken run fails. Because `roll` wraps, opposite margins can accidentally join.

## From votes to a partition

1. **Choose an axis.** Compare variation in sums of 21-pixel strips of inverted grayscale in both directions. The predictor can rotate a sideways table clockwise. It cannot reliably tell which way is up.
2. **Estimate text height.** Apply the eleven-pixel test to dark ink, then again to its complement to suppress long strokes. Estimate print scale from the upper quartile of active band heights.
3. **Propose cuts.** A scanline with over 29% coherent edge support is a candidate. Suppress duplicates and margins. If there are too few candidates, use gaps in the text profile instead. For column gaps, skip the top quarter where a wide heading might obscure the gutters.
4. **Test each shared boundary.** Combine three nearby scanlines. If less than 8% of a slot boundary has support, join its neighboring labels. This step needs actual rule evidence on that axis.
5. **Keep rectangles.** A connected component containing as many slots as its bounding rectangle fills that rectangle. Report it as one span. Leave irregular components as unit cells.

On the [ferry crop](../examples/ferry.png) the missing horizontal boundary under “Route” gives a rowspan. Two missing vertical boundaries give the colspans for “Weekdays” and “Weekends”. That leaves 27 cells in 30 grid slots.

## Where the extra bytes go

[The larger program](../tablebytes/table.py) estimates small skew from strip projections, labels connected ink components and measures gaps and alignments. Strong frames and regular lattices can yield a direct geometric solution. On the general path it combines candidate separators at scales 1, 0.76 and 1.3. Integral images make it cheap to measure how much ink lies in any rectangle. The [readable version](readable_16k.py) includes the same parameters. Start at `predict` to see how the pieces fit together.

A learned scorer weighs separator evidence. A second scorer evaluates span intervals up to 35 slots long on the general path. The algorithm reconciles nonoverlapping intervals across axes using connectivity and rectangularity checks.

The last data block stores compressed numerical parameters for 90 separator trees and 125 span trees. Each depth-four tree uses four comparisons to pick one of 16 signed votes. The trees were fitted offline with CatBoost. Inference needs only NumPy and the standard library. The smaller program also reflects development experiments through its constants and design choices, even though it has no fitted weights.
