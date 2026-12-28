# TableBytes

**How much Python does it take to recover a table from pixels?** On the ferry timetable below, 997 bytes find all 27 cells, including a route label spanning two rows and two headings spanning two columns each.

<p align="center">
  <a href="demo/tablebytes.mp4"><img width="540" src="demo/walkthrough.gif" alt="A grayscale timetable becomes a six-row, five-column grid. The animation shows how four shifts isolate long edges and how missing borders reveal three merged cells."></a>
</p>

[Watch the 24-second MP4](demo/tablebytes.mp4) · [Still image](demo/poster.png) · [How it works](docs/method.md) · [Measurements](docs/results.md)

Both predictors take **one cropped grayscale table** and return its orientation, row and column edges, and merged cells. They run offline with Python and NumPy. They leave the text empty and do no page detection, OCR or header classification.

| Standalone predictor | Source bytes | What fits |
| --- | ---: | --- |
| [small.py](tablebytes/small.py) | 997 | Deterministic rules for strokes, gaps and connectivity. No fitted weights. [Readable version](docs/readable.py) |
| [table.py](tablebytes/table.py) | 15,898 | Deskewing, connected components, multiple resolutions and 215 fitted decision trees. [Readable version](docs/readable_16k.py) |

Each count includes the entire predictor, imports, constants and any learned parameters. Python, NumPy, file decoding, format adapters and visualization are separate. Check with `wc -c tablebytes/{small,table}.py` in Bash.

## Try it

With [uv](https://docs.astral.sh/uv/) and Git, run

```bash
git clone https://github.com/Saidgurbuz/tablebytes.git
cd tablebytes
uv run --extra images tablebytes examples/ferry.png --model small --overlay ferry.svg
uv run --extra images tablebytes examples/ferry.png --model table --format html
```

Open `ferry.svg` to see the predicted cells over the input. The first command also prints JSON. Both predictors find the same three spans on this original drawing.

For an existing Python 3.10+ virtual environment, install with `uv pip install '.[images]'`. Pillow is optional when you pass an array directly or read a grayscale `.npy` file.

```python
from tablebytes import extract_with_frame, load

gray = load("examples/ferry.png")
layout, frame = extract_with_frame(gray, model="small")
print(layout.structure)
# (6, 5, ((0, 0, 2, 1), (0, 1, 1, 2), (0, 3, 1, 2)))

for row, col, height, width in layout.cells():
    crop = frame[layout.y[row]:layout.y[row + height],
                 layout.x[col]:layout.x[col + width]]
```

The tuple contains row count, column count and the non-unit cells as zero-based `(row, column, height, width)`. Edges are half-open pixel coordinates in the returned frame, which can be rotated or deskewed. Use `layout.html()` to get an empty HTML table with span attributes.

To use a single source file, call `turn, y, x, spans = predict(gray)` from either module. The input must be a nonempty 2D NumPy `uint8` array with 0 black and 255 white. The turn counts counterclockwise quarter turns. The CLI reports degrees.

## How do four shifts test 11 pixels?

The small predictor looks for long, straight changes in brightness. Each pass combines a mask with a shifted copy of itself. The number of adjacent pixels that must agree grows from 1 to 2, 4, 8 and finally 11. That filters out many short letter strokes while keeping long table borders.

[![The 997-byte predictor finds 27 cells in a ferry timetable. Four shifts of +1, −2, +4 and −3 expand the edge test to 11 contiguous pixels.](demo/tablebytes-997.png)](demo/tablebytes-997.png)

[Full predictor as an image](demo/small-source.png) · [Python source](tablebytes/small.py) · [From edges to merged cells](docs/method.md)

## How often is the whole grid right?

In a local study we required **both dimensions and every merged rectangle** to match. One wrong merge fails the image.

| Sample | Images | 997 bytes | 15,898 bytes |
| --- | ---: | ---: | ---: |
| Docling validation | 1,310 | 32.06% | 54.43% |
| SynthTabNet test | 720 | 15.00% | 26.81% |
| PubTabNet validation | 768 | 23.96% | 33.46% |

A neat timetable is a favorable case. Dense scientific print, broken rules and borderless spans remain hard. A single heading beside a blank cell can look identical to a merged heading. [See the protocol, TableFormer comparisons and limitations.](docs/results.md)

Run the checks with `uv run --extra images python -m unittest discover -s tests -v`. [Rebuild the demo](demo/README.md) separately.

## Explore the trade-offs

Open [demo/inspect.html](demo/inspect.html) locally in your browser after cloning. Choose one of twelve original drawings, including a borderless table, a two-axis span and a noisy scan. Switch between the two programs and three TableFormer checkpoints. The viewer contains precomputed predictions and works offline. The drawings illustrate behavior and are separate from the benchmark.

The project was inspired by [Jiayi Weng's experiments with small programs](https://trinkle23897.github.io/beating-neural-nets/), [Miles Cranmer's digit classifier](https://x.com/MilesCranmer/status/2137236204248764563), [the Revo3 controller](https://github.com/DavidLXu/revo3-heuristic-learning) and [life.zip](https://github.com/Open-SSI/life.zip).
