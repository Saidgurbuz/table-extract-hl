"""Expanded version of hl1k.py. Pixel edges as well as spans are tested."""

import numpy as np


def predict(gray):
    # A block sum along a line of text varies more than a sum through lines.
    # Invert the intensities first so a short trailing block of white margin
    # cannot give a large spurious vote.
    darkness = 255 - np.int16(gray)

    def projection_variation(a):
        return np.std(np.add.reduceat(a, np.arange(0, len(a), 21)))

    turn = -int(projection_variation(darkness) > projection_variation(darkness.T))
    image = np.rot90(darkness, turn)
    ink = image > 75

    def eleven(mask, axis):
        """All eleven neighbors at offsets from -5 to +5 must be active.

        Shift-and-intersect grows the support by 1, then 2, 4 and 3 pixels.
        The signs bring its center back to zero. At boundaries roll wraps.
        """
        for shift in (1, -2, 4, -3):
            mask = mask & np.roll(mask, shift, axis)
        return mask

    def short(axis):
        # Complement of a binary opening. Suppress straight runs across this
        # pixel to keep a table border from looking like text.
        return eleven(~eleven(ink, axis), axis)

    text = ink & short(0) & short(1)

    def cuts(body, a, amount, column_scale):
        active = np.where(body.mean(1) > amount)[0]
        lengths = np.diff(active)
        # Active scanlines divided by their number of contiguous runs.
        # Reuse this height when searching for vertical whitespace.
        scale = column_scale or np.clip(len(active) / (1 + np.sum(lengths > 1)), 5, 17)
        if column_scale:
            threshold = scale * 0.8 + 2
        else:
            # The distribution of gaps in this table sets the row threshold.
            # A six-pixel pseudo-observation covers the no-gap case.
            threshold = np.percentile(np.r_[6, lengths[lengths > 1]], 74) * 0.67
        whitespace = (active[1:] - lengths // 2)[lengths > threshold]
        edge = eleven(abs(a - np.roll(a, 1, 0)) > (column_scale or 9), 1)
        line = np.where(edge.mean(1) > 0.31)[0]
        line = line[np.diff(np.r_[-scale, line]) > scale * 0.8]
        extent = np.r_[active, line]
        if len(line):
            line = line[(line > extent.min() + scale) & (line < extent.max() - scale)]
        if len(line) * 4 > len(whitespace) + 2:
            # Check three scanlines to tolerate borders interrupted at junctions.
            return scale, (
                np.r_[0, line, len(a)],
                edge[line] | edge[line + 1] | edge[line + 2],
            )
        return scale, (np.r_[0, whitespace, len(a)], edge[:0])

    scale, (y, horizontal) = cuts(text, image, text.mean() * 0.3, 0)
    _, (x, vertical) = cuts(text[len(text) // 4 :].T, image.T, 0.002, scale)
    # The extra last row and column stay singletons. Each other index
    # represents a grid slot, and a missing border unites two labels.
    labels = np.arange(len(y) * len(x)).reshape(len(y), -1)
    for view, lines, cross in ((labels, horizontal, x), (labels.T, vertical, y)):
        lengths = np.add.reduceat(lines, cross[:-1], 1)
        for i, j in zip(*np.where(lengths < np.diff(cross) * 0.1)):
            view[view == view[i + 1, j]] = view[i, j]

    spans = []
    for label, count in zip(*np.unique(labels, return_counts=True)):
        if count > 1:
            i, j = np.where(labels == label)
            h, w = np.ptp(i) + 1, np.ptp(j) + 1
            # Equality is possible precisely when every point of the bounding
            # rectangle belongs to this component. Leave any L-shape as units.
            if h * w == count:
                spans.append((i[0], j[0], h, w))
    return turn, y, x, spans
