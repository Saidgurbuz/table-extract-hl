# Table extraction with heuristic learning

**15,904 bytes of Python turn a cropped image into rows, columns and merged cells.** The [Refined predictor](tablebytes/refined.py) combines image geometry with 255 small decision trees. The byte count includes their learned parameters. Inference runs offline with NumPy and the Python standard library.

<p align="center">
  <a href="demo/refined.mp4"><img width="600" src="demo/refined.gif" alt="Refined tests a possible row boundary in an observatory log. A learned correction keeps the seventh row. Three site labels each span two rows."></a>
</p>

[Watch the 32-second MP4](demo/refined.mp4) · [Decision diagram](demo/refined-cut.png) · [Readable Python](docs/readable_refined.py) · [How it works](docs/refined.md) · [Model comparisons](docs/comparison.md)

Each predictor takes **one cropped grayscale table**. It estimates orientation and cell boundaries and returns a logical grid. It leaves the text empty. Page detection, OCR and header classification are outside this task.

## Try it

With [uv](https://docs.astral.sh/uv/) and Git, run

```bash
git clone https://github.com/Saidgurbuz/table-extract-hl.git
cd table-extract-hl
uv run --extra images tablebytes examples/observations.png --model refined --overlay observations.svg
uv run --extra images tablebytes examples/observations.png --model refined --format html
```

Open `observations.svg` to see the predicted cells over the input. The first command also prints JSON. The CLI and Python package keep the name `tablebytes`. Select `refined` explicitly because the original `table` model remains the default.

For an existing Python 3.10+ virtual environment, install with `uv pip install '.[images]'`. Pillow is optional when you pass an array directly or read a grayscale `.npy` file.

```python
from tablebytes import extract_with_frame, load

gray = load("examples/observations.png")
layout, frame = extract_with_frame(gray, model="refined")
print(layout.structure)
# (7, 5, ((1, 0, 2, 1), (3, 0, 2, 1), (5, 0, 2, 1)))

for row, col, height, width in layout.cells():
    crop = frame[layout.y[row]:layout.y[row + height],
                 layout.x[col]:layout.x[col + width]]
```

The tuple contains row count, column count and the non-unit cells as zero-based `(row, column, height, width)`. Edges are half-open pixel coordinates in the returned frame, which can be rotated or deskewed. Use `layout.html()` to get an empty HTML table with span attributes.

To use a single source file, call `turn, y, x, spans = predict(gray)` from any predictor module. The input must be a nonempty 2D NumPy `uint8` array with 0 black and 255 white. The turn counts counterclockwise quarter turns. The CLI reports degrees.

## How Refined finds the seventh row

The [observatory drawing](examples/observations.png) has just one horizontal rule and no vertical borders. Each site has a blue and a red observation. Should the gap between those observations split the row even though they share a site label?

1. **Find possible cuts.** Measure ink, spacing and straight edges. The drawing suggests ten internal row boundaries and fifteen internal column boundaries.
2. **Score the cuts.** For each candidate, 117 trees weigh 153 geometric measurements. Compare matching cuts at three scales. The boundary at pixel 473 initially scores **−2.67**.
3. **Revisit close decisions.** A learned correction uses geometry and the scores of other candidates. It adds **2.91** here. The result crosses zero, so the last two observations get separate rows.
4. **Recover shared labels.** Another 138 trees and a second correction score possible spans. Keep nonoverlapping intervals and check the resulting rectangles. The output has seven rows, five columns and three rowspans, or 32 cells.

[Follow the actual scores](demo/refined-cut.png) · [Read the full walkthrough, including the packing scheme](docs/refined.md)

## Four standalone predictors

| Predictor | Source bytes | What fits |
| --- | ---: | --- |
| [refined.py](tablebytes/refined.py) | 15,904 | Geometric evidence, 255 fitted trees and two short corrections for uncertain decisions. [Readable version](docs/readable_refined.py) |
| [gap.py](tablebytes/gap.py) | 996 | Adapts the row spacing threshold to the current image. No fitted weights. [Readable version](docs/readable_gap.py) |
| [small.py](tablebytes/small.py) | 997 | Deterministic rules for strokes, gaps and connectivity. No fitted weights. [Readable version](docs/readable.py) |
| [table.py](tablebytes/table.py) | 15,898 | Deskewing, connected components, multiple resolutions and 215 fitted decision trees. [Readable version](docs/readable_16k.py) |

Each count includes the entire predictor, imports, constants and any learned parameters. Python, NumPy, file decoding, format adapters and visualization are separate. Check with `wc -c tablebytes/{gap,refined,small,table}.py` in Bash.

## How often is the whole grid right?

We tested all four programs on the same fresh crops after freezing the two new ones. **Both dimensions and every merged rectangle** must match. One wrong merge fails the image.

| Sample | Images | Gap · 996 B | Refined · 15,904 B | Small · 997 B | Table · 15,898 B |
| --- | ---: | ---: | ---: | ---: | ---: |
| Docling validation | 1,215 | 33.50% | 53.66% | 33.33% | 53.09% |
| SynthTabNet test | 731 | 15.60% | 25.72% | 15.18% | 26.54% |
| PubTabNet validation | 768 | 36.07% | 40.89% | 22.79% | 32.03% |

Most of the improvement came from scientific tables without merges. The new experiment used separate PubTabNet training papers. The illustrated examples are favorable cases. Scans, broken rules and borderless spans remain hard. A heading beside a blank cell can look identical to a merged heading.

**How fast?** On 64 earlier crops, Refined processed 16.43 tables per second on one Xeon Platinum 8468 core. SLANet Plus ONNX processed 11.42 on that same core. English mobile SLANet was slower and recovered 78.91% of PubTabNet grids. The relative results change with document style and hardware.

[Compare with TinyLens, SLANet, TATR and TableFormer on five samples](docs/comparison.md) · [TableFormer and timing protocol](docs/follow-up.md) · [Original study on 2,798 separate crops](docs/results.md)

Run the checks with `uv run --extra images python -m unittest discover -s tests -v`. [Rebuild the demo](demo/README.md) separately.

## Explore the trade-offs

Open [demo/inspect.html](demo/inspect.html) locally in your browser after cloning. Choose one of twelve original drawings, including a borderless table, a two-axis span and a noisy scan. Switch between four programs and three TableFormer checkpoints. The viewer contains precomputed predictions and works offline. The drawings illustrate behavior and are separate from the benchmark.

## Earlier experiment · 997 bytes

The first [small predictor](tablebytes/small.py) uses four shifts to test 11 adjacent pixels. Each pass combines a mask with a shifted copy of itself. The number of positions that must agree grows from 1 to 2, 4, 8 and finally 11. This removes many short letter strokes and keeps long borders.

<details>
<summary>See the 997-byte detector on a ruled ferry timetable</summary>

[![Four shifts of +1, −2, +4 and −3 test 11 contiguous pixels. The small predictor finds 27 cells in a ferry timetable.](demo/tablebytes-997.png)](demo/tablebytes-997.png)

[Original animation](demo/tablebytes.mp4) · [Looping GIF](demo/walkthrough.gif) · [Full source image](demo/small-source.png) · [Method](docs/method.md)

</details>

The project was inspired by [Jiayi Weng's experiments with small programs](https://trinkle23897.github.io/beating-neural-nets/), [Miles Cranmer's digit classifier](https://x.com/MilesCranmer/status/2137236204248764563), [the Revo3 controller](https://github.com/DavidLXu/revo3-heuristic-learning) and [life.zip](https://github.com/Open-SSI/life.zip).
