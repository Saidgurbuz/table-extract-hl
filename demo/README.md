# Rebuild the animations

## Refined · 15,904 bytes

[MP4](refined.mp4) · [Looping GIF](refined.gif) · [Poster](refined.png) · [Decision diagram](refined-cut.png)

The silent 32-second video shows the actual prediction on the included [observatory drawing](../examples/observations.png). From the repository root on Linux with Fontconfig, Cantarell, Source Code Pro and DejaVu Sans installed, run

```bash
uv run --extra demo python -m demo.refined
```

Use `uv run --extra demo python -m demo.refined preview` for a contact sheet. The optional command `uv run --extra demo python -m demo.observations` redraws the example. Font substitutions or different rasterizers may change the pixels and the resulting scores. Use the included PNG for the recorded example.

[Evidence collection](evidence.py) traces the readable implementation and checks its complete result against the standalone file. It records ink masks, cut proposals and scores at successive stages. Individual tree votes are recomputed from the selected leaves and checked against the scorer. The charts use native votes, with positive bars in green and negative bars in orange. The masks are enlarged for visibility. The score movement illustrates a single correction. Timing is for explanation and does not represent latency.

The MP4 is 1440 × 1440 at 24 fps and the GIF is 720 × 720 at 8 fps. Both are generated from the same frames using the tools below.

## First edition · 997 bytes

[MP4](tablebytes.mp4) · [Looping GIF](walkthrough.gif) · [Poster](poster.png)

From the repository root on Linux, with Fontconfig (`fc-match`) and the fonts below installed, run

```bash
uv run --extra demo python demo/draw.py
uv run --extra demo python -m demo.render
```

The first command redraws the fictitious ferry timetable. You can skip it and use the checked-in PNG. The second command runs both predictors and checks their partitions before rendering the small predictor's walkthrough. The previews of brightness changes, long edges and projection peaks come from the same array operations as the compact source. The four-shift diagram illustrates the offsets required at one position. Orange segments mark missing borders inferred from the predicted spans. The last scene uses the first row of the emitted HTML. The animation slows down individual stages for explanation.

The reference render used Python 3.12, NumPy 2.5.5, Pillow 13.0.0 and imageio-ffmpeg 0.8.2 with libx264. The drawing uses DejaVu Sans regular and bold. The animation uses Cantarell regular and extra bold plus Source Code Pro semibold. Fontconfig can substitute fonts, which may change the pixels and line lengths. Fonts are not bundled.

The silent MP4 is 1200 × 1200 at 24 fps for 24 seconds. The GIF uses a shared palette at 640 × 640 and 8 fps. Use `uv run --extra demo python -m demo.render preview` for a nine-frame contact sheet in `demo/preview.png`.

## Shareable graphics

Run `uv run --extra demo python -m demo.graphic` from the same environment to rebuild the [illustrated explanation](tablebytes-997.png) and [full predictor](small-source.png). The script reads the source of the 997-byte program, extracts the shift sequence and renders the partition returned for the ferry drawing. The full-source image uses syntax highlighting and preserves the original indentation.
