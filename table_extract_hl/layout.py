"""Format adapters. Each predictor itself returns the complete topology."""

from dataclasses import dataclass
from operator import index
from typing import Iterable


@dataclass(frozen=True)
class Layout:
    """Half-open cuts in a rectified image and zero-based rectangular cell spans."""

    k: int
    y: tuple[int, ...]
    x: tuple[int, ...]
    spans: tuple[tuple[int, int, int, int], ...]

    @classmethod
    def parse(cls, prediction, shape=None):
        k, y, x, spans = prediction
        k = index(k)
        y = tuple(map(index, y))
        x = tuple(map(index, x))
        spans = tuple(sorted(tuple(map(index, span)) for span in spans))
        if shape is not None:
            height, width = shape[:2]
            if k % 2:
                height, width = width, height
            if not y or not x or y[-1] > height or x[-1] > width:
                raise ValueError("Cuts outside the image")
        for cuts in [y, x]:
            if len(cuts) < 2 or cuts[0] < 0 or any(a >= b for a, b in zip(cuts, cuts[1:])):
                raise ValueError("Cuts must be strictly increasing nonnegative pixel edges")
        occupied = set()
        for row, col, h, w in spans:
            if (
                min(h, w) < 1
                or h * w < 2
                or min(row, col) < 0
                or row + h >= len(y)
                or col + w >= len(x)
            ):
                raise ValueError("Invalid span")
            for i in range(row, row + h):
                for j in range(col, col + w):
                    if (i, j) in occupied:
                        raise ValueError("Overlapping spans")
                    occupied.add((i, j))
        return cls(k, y, x, spans)

    @classmethod
    def from_dict(cls, record, shape=None):
        """Consume the JSON representation. Its rotation is expressed in degrees."""
        degrees = index(record["rotate_ccw"])
        if degrees % 90:
            raise ValueError("Rotation must be a whole number of quarter turns")
        layout = cls.parse(
            (degrees // 90, record["y_edges"], record["x_edges"], record["spans"]), shape
        )
        if (index(record["rows"]), index(record["cols"])) != layout.structure[:2]:
            raise ValueError("Grid size and cut counts disagree")
        return layout

    @property
    def structure(self):
        return len(self.y) - 1, len(self.x) - 1, self.spans

    def cells(self) -> Iterable[tuple[int, int, int, int]]:
        """Include the implicit unit cells, omitting continuations."""
        n, m, _ = self.structure
        covered = set()
        sizes = {}
        for r, c, h, w in self.spans:
            covered.update(
                (i, j) for i in range(r, r + h) for j in range(c, c + w) if (i, j) != (r, c)
            )
            sizes[r, c] = (h, w)
        for i in range(n):
            for j in range(m):
                if (i, j) not in covered:
                    yield i, j, *sizes.get((i, j), (1, 1))

    def html(self) -> str:
        n = len(self.y) - 1
        rows = [[] for _ in range(n)]
        for i, j, h, w in self.cells():
            attrs = (f' rowspan="{h}"' if h > 1 else "") + (f' colspan="{w}"' if w > 1 else "")
            rows[i].append("<td" + attrs + "></td>")
        return "<table>" + "".join("<tr>" + "".join(row) + "</tr>" for row in rows) + "</table>"

    def otsl(self) -> str:
        """Use empty placeholders for all anchors, following Docling's 2D span convention."""
        n, m, _ = self.structure
        grid = [["<ecel>"] * m for _ in range(n)]
        for r, c, h, w in self.spans:
            token = "<xcel>" if min(h, w) > 1 else "<ucel>" if h > 1 else "<lcel>"
            for i in range(r, r + h):
                for j in range(c, c + w):
                    if (i, j) != (r, c):
                        grid[i][j] = token
        return "".join("".join(row) + "<nl>" for row in grid)

    def table_data(self):
        """Dict for docling_core.types.doc.TableData.model_validate, with no text or roles."""
        n, m, _ = self.structure
        return dict(
            num_rows=n,
            num_cols=m,
            table_cells=[
                dict(
                    start_row_offset_idx=i,
                    end_row_offset_idx=i + h,
                    start_col_offset_idx=j,
                    end_col_offset_idx=j + w,
                    row_span=h,
                    col_span=w,
                    text="",
                )
                for i, j, h, w in self.cells()
            ],
        )

    def as_dict(self):
        rows, cols, spans = self.structure
        return dict(
            rows=rows,
            cols=cols,
            rotate_ccw=90 * self.k,
            y_edges=self.y,
            x_edges=self.x,
            spans=spans,
        )
