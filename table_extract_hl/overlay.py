"""Standalone SVG ink and logical-cell overlay. Requires NumPy and the standard library."""

from base64 import b64encode
import struct
import zlib
import numpy as np


def image_uri(gray):
    """Encode lossless, eight-bit grayscale pixels as a self-contained PNG."""

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))

    h, w = gray.shape
    header = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    rows = np.pad(gray, ((0, 0), (1, 0))).tobytes()
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + b64encode(png).decode("ascii")


def svg(frame, layout):
    """Coordinates refer to the image returned by extract_with_frame."""
    h, w = frame.shape
    desc = (
        f"{len(layout.y) - 1} rows, {len(layout.x) - 1} columns, {len(layout.spans)} merged cells"
    )
    result = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img">',
        f"<title>{desc}</title>",
        f'<image width="{w}" height="{h}" href="{image_uri(frame)}"/>',
    ]
    merged = []
    for i, j, r, c in layout.cells():
        x, y = layout.x[j], layout.y[i]
        dx, dy = layout.x[j + c] - x, layout.y[i + r] - y
        title = f"Row {i + 1}, column {j + 1}, {r} by {c}"
        style = 'fill="none" stroke="#007568" stroke-opacity=".72" stroke-width="1"'
        if r * c > 1:
            style = 'fill="#ff7f46" fill-opacity=".23" stroke="#d5450e" stroke-width="2"'
        box = f'<rect x="{x}" y="{y}" width="{dx}" height="{dy}" {style} vector-effect="non-scaling-stroke"><title>{title}</title></rect>'
        (merged if r * c > 1 else result).append(box)
    return "\n".join([*result, *merged, "</svg>", ""])
