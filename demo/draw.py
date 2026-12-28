"""Draw an imaginary ferry timetable. No example data is downloaded."""

from pathlib import Path
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(family, size):
    path = subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
    return ImageFont.truetype(path, size)


def timetable():
    sheet = Image.new("L", (960, 468), 255)
    draw = ImageDraw.Draw(sheet)
    cells = [
        ["Route", "Weekdays", None, "Weekends", None],
        [None, "First", "Last", "First", "Last"],
        ["Harbor", "06:15", "21:45", "07:00", "20:30"],
        ["North Pier", "06:30", "22:15", "08:00", "21:00"],
        ["Lighthouse", "07:15", "19:00", "09:15", "18:45"],
        ["West Bay", "07:45", "20:30", "08:30", "20:15"],
    ]
    edges = [0, 248, 426, 604, 782, 960]
    for i, row in enumerate(cells):
        for j, value in enumerate(row):
            if value is None:
                continue
            left, top = edges[j], i * 78
            right = edges[j + (2 if not i and j else 1)]
            bottom = top + (156 if not i and not j else 78)
            draw.rectangle((left, top, right - 1, bottom - 1), outline=130)
            style = "DejaVu Sans:style=Bold" if i < 2 else "DejaVu Sans"
            draw.text(
                ((left + right) / 2, (top + bottom) / 2 - 2),
                value,
                25,
                font(style, 31),
                anchor="mm",
            )
    return np.asarray(sheet)


if __name__ == "__main__":
    Image.fromarray(timetable()).save(Path("examples/ferry.png"))
