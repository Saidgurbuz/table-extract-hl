"""Turn a grayscale crop into JSON, HTML, OTSL or a Docling TableData dictionary.

Pass a uint8 matrix to extract, or .npy files to the CLI, with only NumPy
installed. Other image files use Pillow for decoding. The complete,
byte-budgeted algorithms are standalone modules. This wrapper handles I/O.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
import json
from pathlib import Path

import numpy as np

if __package__:
    from .layout import Layout
else:
    from layout import Layout

MODELS = ("table", "small", "refined", "gap")
FORMATS = ("json", "html", "otsl", "docling")


def load(path):
    """Read a single crop without inferring its orientation from metadata."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    try:
        from PIL import Image
    except ImportError as exc:
        raise ValueError(
            "Use a .npy grayscale array or install Pillow to decode image files."
        ) from exc
    with Image.open(path) as im:
        if "A" in im.getbands() or "transparency" in im.info:
            layer = im.convert("RGBA")
            im = Image.alpha_composite(Image.new("RGBA", layer.size, "white"), layer)
        return np.asarray(im.convert("L"))


def _run(gray, model, capture):
    if (
        not isinstance(gray, np.ndarray)
        or gray.dtype != np.uint8
        or gray.ndim != 2
        or not gray.size
    ):
        raise ValueError("Pass one nonempty two-dimensional uint8 grayscale image.")
    if model not in MODELS:
        raise ValueError(f"Expected a predictor named {MODELS}.")
    predict = (
        import_module("." + model, __package__).predict
        if __package__
        else import_module(model).predict
    )
    if capture is not None and model in ("table", "refined"):
        value = predict(gray, capture)
    else:
        value = predict(gray)
    out = Layout.parse(value, gray.shape)
    if capture is not None and model in ("small", "gap"):
        capture(np.rot90(gray, out.k))
    return out


def extract(gray, model="table"):
    """Predict the logical layout of one crop. No metadata enters inference."""
    return _run(gray, model, None)


def extract_with_frame(gray, model="table"):
    """Return (layout, upright_pixels) in a shared coordinate system."""
    frames = []
    layout = _run(gray, model, frames.append)
    (frame,) = frames
    return layout, frame


def extract_batch(images, model="table", workers=1):
    """Preserve input order. More than one worker uses CPU processes."""
    if workers < 1:
        raise ValueError("At least one worker is required.")
    run = partial(extract, model=model)
    if workers == 1:
        return list(map(run, images))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(run, images))


def format_layout(layout, fmt):
    if fmt == "html":
        return layout.html()
    if fmt == "otsl":
        return layout.otsl()
    if fmt not in ("json", "docling"):
        raise ValueError("Unknown serialization format.")
    obj = layout.table_data() if fmt == "docling" else layout.as_dict()
    return json.dumps(obj, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="One image containing one table")
    p.add_argument("--model", choices=MODELS, default="table")
    p.add_argument("--format", choices=FORMATS, default="json")
    p.add_argument("-o", "--output", type=Path, help="Write layout here. The default is stdout.")
    p.add_argument(
        "--overlay", type=Path, help="Optional .svg with cut positions and highlighted spans"
    )
    args = p.parse_args()
    try:
        files = [f.resolve() for f in (args.input, args.output, args.overlay) if f]
        if len(set(files)) != len(files):
            p.error("Use separate paths for the input, layout and overlay.")
        if args.overlay and args.overlay.suffix.lower() != ".svg":
            p.error("An overlay needs a .svg filename.")
        gray = load(args.input)
        if args.overlay:
            if __package__:
                from .overlay import svg
            else:
                from overlay import svg
            layout, frame = extract_with_frame(gray, args.model)
            args.overlay.write_text(svg(frame, layout), encoding="utf-8")
        else:
            layout = extract(gray, args.model)
        result = format_layout(layout, args.format)
        if args.output:
            args.output.write_text(result + "\n", encoding="utf-8")
        else:
            print(result)
    except (ValueError, OSError, EOFError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
