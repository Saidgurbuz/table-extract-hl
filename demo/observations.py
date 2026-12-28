"""An invented observatory log, drawn from scratch with DejaVu Sans."""

from functools import cache

from PIL import Image, ImageDraw

from demo.draw import font

font = cache(font)


def draw(step=76, size=36):
    rows = [
        ("Site", "Filter", "Stars", "Flux", "Noise"),
        ("North", "Blue", "148", "2.61", "0.08"),
        ("", "Red", "296", "4.18", "0.13"),
        ("South", "Blue", "157", "2.95", "0.07"),
        ("", "Red", "312", "5.32", "0.11"),
        ("East", "Blue", "225", "3.92", "0.09"),
        ("", "Red", "261", "4.54", "0.12"),
    ]
    im = Image.new("L", (1000, step * len(rows)), 255)
    d = ImageDraw.Draw(im)
    for i, row in enumerate(rows):
        for j, word in enumerate(row):
            if not word:
                continue
            x = 100 + 200 * j
            y = (i + 0.5) * step - 2
            if j == 0 and i:
                y += step / 2
            d.text(
                (x, y),
                word,
                fill=28,
                font=font("DejaVu Sans" + (":style=Bold" if not i or not j else ""), size),
                anchor="mm",
            )
        if i == 0:
            d.line((12, (i + 1) * step, 988, (i + 1) * step), fill=120, width=2)
    return im


if __name__ == "__main__":
    draw().save("examples/observations.png")
