"""Readable form of the 15,898-byte recognizer, with identical integer parameters.

Read predict() for the overall control flow. The runnable file in table_extract_hl/
stands alone. This annotated version also runs with only NumPy and Python.
"""

from base64 import b85decode
from lzma import decompress
import numpy as np


def runs(mask, diag=1):
    """Label foreground intervals, returning bounding rectangles and foreground IDs.

    With a blank column appended, an integer address encodes row and column.
    A pair of overlapping runs contains at least one of their two left ends.
    Probe the row above and below. Merge the labels towards the smaller root,
    then shortcut paths. No dense array of per-pixel integer labels is needed.
    """
    w = mask.shape[1] + 1
    ends = np.flatnonzero(np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1))
    a, b = ends[::2], ends[1::2]
    z = a + np.array([[-w], [w]])
    prev = np.searchsorted(a, z + 1) - 1
    j, i = np.where((prev >= 0) & (z < b[prev] + diag))
    t = prev[j, i]
    root = np.arange(len(a))
    while (root[i] != root[t]).any():
        np.minimum.at(root, np.maximum(root[i], root[t]), np.minimum(root[i], root[t]))
        root = root[root]
    first, labels = np.unique(root, return_inverse=True)
    y, x = divmod(a, w)
    boxes = np.zeros((len(first), 3), int)
    np.maximum.at(boxes, labels, np.c_[w - x, b % w, y + 1])
    left, right, bottom = boxes.T
    left = w - left
    top = y[first]
    size = np.bincount(labels, b - a)
    return (left, top, right - left, bottom - top, size), np.repeat(labels, b - a)


def integral(x):
    return np.pad(x.cumsum(1, dtype="i").cumsum(0, dtype="i"), ((1, 0), (1, 0)))


def mean(x, r):
    p = np.pad(x, ((0, 0), (r + 1, r)), "edge").cumsum(1, dtype="f")
    return (p[:, 2 * r + 1 :] - p[:, : -2 * r - 1]) / (2 * r + 1)


def box(a, r):
    return mean(mean(a, r).T, r).T


def warp(x, scale=1, slope=0):
    """One-dimensional linear interpolation, for rescaling and the two shears."""
    for t in (slope, -slope):
        h, w = x.shape
        n = max(1, round(scale * h))
        p = (np.arange(n, dtype="f") + 0.5) * (h / n) - 0.5
        if t == 0:
            p = p.clip(0, h - 1)
            i = p.astype("i")
            a = x[i].astype("f")
            x = (a + (x[(i + 1).clip(max=h - 1)] - a) * (p - i.astype("f"))[:, None]).T
        else:
            u = np.arange(w)
            p = p[:, None] - t * (u - w / 2)
            i = p.clip(0, h - 1).astype("i")
            a = x[i, u].astype("f")
            x = np.where(
                (p < 0) | (p >= h), 255, a + (x[(i + 1).clip(max=h - 1), u] - a) * (p - i)
            ).T
    return x.astype("B")


def deskew(a):
    if min(a.shape) < 24:
        return a
    # A directional difference of a sum over a strip is a compressed edge map.
    strips = []
    for x, k in ((a, 1), (a.T, -1)):
        w = len(x.T)
        d = np.diff(np.add.reduceat(x, np.arange(24) * w // 24, 1, dtype="f"), axis=0)
        strips.append((d, (np.arange(24) - 11.5) * w * k / 1375, (d * d).sum() + 1))

    def score(t):
        value = 0
        for d, r, power in strips:
            i = np.arange(len(d))[:, None] - np.rint(t * r).astype("i")
            q = d[i.clip(0, len(d) - 1), np.arange(24)].sum(1)
            value += (q * q).sum() / power
        return value

    angle = max(np.linspace(-4, 4, 17), key=score)
    if not angle or score(angle) < 1.23 * score(0):
        return a
    return warp(a, 1, max(angle + np.linspace(-0.35, 0.35, 11), key=score) / 57.3)


def prepare(a):
    # Otsu split by maximizing between-class variance.
    p = np.bincount(a.ravel(), minlength=256) / a.size
    mass = p.cumsum()
    u = (p * np.arange(256)).cumsum()
    b = a <= ((u - u[-1] * mass) ** 2 / (mass * (1 - mass) + 1e-9)).argmax()
    (x, y, w, h, area), idx = runs(b)
    keep = (area >= 5) & (w >= 2) & (h >= 2) & (np.maximum(w, h) < 80)

    def vote(g, r):
        def energy(z):
            return mean(z[:: len(z) // 128 + 1], r).std()

        v, z = energy(g), energy(g.T)
        return (v - z) / (v + z + 0.01)

    # A majority of tall components supports horizontal text. The signed
    # total extent supplies the opposite cue when several letters have
    # fused into long components. A 21-pixel average measures line contrast.
    dx = h[keep] - w[keep]
    skew = np.sign(dx).sum() / (1 + (dx != 0).sum())
    size = dx.sum() / (1 + (h[keep] + w[keep]).sum())
    k = -int(vote(a, 10) + 1.2 * skew - 2.65 * size < -0.01)
    if k:
        w, h = h, w
    s = max(4, int(np.quantile(np.r_[h[keep], 10], 0.6)))
    b[b] = ((w < 5 * s) & (h < 2.4 * s) & (area > 0.018 * s * s))[idx]
    a = np.rot90(a, k).copy()
    local = box(a, s)
    extra = (abs(a - local) > 40) & (local < 176)
    if extra.any():
        (_, _, w, h, area), idx = runs(extra)
        extra[extra] = ((w < 5 * s) & (h < 2.4 * s) & (area > max(3, 0.028 * s * s)))[idx]
    return k, a, np.rot90(b, k) | extra, s


def erode(x, n):
    """A binary minimum over the last n samples by doubling the interval."""
    a = np.pad(x, ((0, 0), (n // 2, (n - 1) // 2)), "edge")
    i = 1
    while n > 1:
        q = min(i, n - 1)
        a = a[:, q:] & a[:, :-q]
        i += q
        n -= q
    return a


def edges(a, s):
    e = abs(np.diff(a.astype("h"), axis=0, prepend=a[:1])) > 7
    return erode(e, max(6, int(s * 1.1)))


def band(a, p, n):
    return a[(p[:, None] + np.arange(n) - n // 2).clip(0, len(a) - 1)]


def areas(t, y, x):
    return np.diff(np.diff(t[np.ix_(y, x)], axis=1), axis=0)


def rectangles(row, col):
    R, C = len(col), len(row.T)
    mask = np.zeros((2 * R - 1, 2 * C - 1), "B")
    mask[::2, ::2] = 1
    mask[1::2, ::2] = row > 0
    mask[::2, 1::2] = col > 0
    out = []
    for x, y, w, h, n in zip(*runs(mask, 0)[0]):
        if 4 < 4 * n >= 3 * w * h + w + h - 9:
            out.append((y // 2, x // 2, h // 2 + 1, w // 2 + 1))
    return out


def ruled(edges, s, b):
    yx = []
    for e in edges:
        votes = (e + 2 * erode(e, s * 4)).sum(1) / max(1, e.any(0).sum())
        p = np.where(votes > 0.5)[0]
        p = p[np.diff(np.r_[-s, p]) > s * 0.7]
        if (
            len(p) < 2
            or np.diff(p).max() > (6 * s if len(p) == 2 else 3 * np.median(np.diff(p)))
            or b[p[-1], -1] - b[p[0], -1] < 0.99 * b[-1, -1]
        ):
            return
        yx.append(p)
        b = b.T
    links = []
    for e, a, y in zip(edges, yx, yx[::-1]):
        q = ~erode(~band(e, a, max(3, s // 2)).any(1), s)
        if q[[0, -1], y[0] : y[-1]].mean(1).min() < 0.78:
            return
        links.append(np.add.reduceat(q, y, axis=1)[1:-1, :-1] < np.diff(y) * 0.73)
    if all(not len(l) or l.mean(1).max() < 0.88 for l in links):
        return yx, links


def cuts(b, e, s, col):
    L, W = len(b) - 1, len(b.T) - 1
    rule = e.sum(1) / W
    full = np.diff(b[:, -1]) / W
    body = np.diff(b[:, -1] - b[:, W // 6]) / (W - W // 6) if col else full
    # A header can be the only witness to a column in a sparse table.
    if col and body.mean() < 0.024:
        body = full

    def avg(v, half):
        radius = min(int(half * s), (L - 1) // 2)
        return np.convolve(v, np.ones(2 * radius + 1) / (2 * radius + 1), "same")

    # Locate ridges in the rule map and valleys in the text, including gaps
    # partially crossed by a title. Collapse plateaux to their centers.
    # A faint edge near a text block must not split one continuous gutter.
    # Give a single vote to the midpoint of each whitespace run.
    threshold = 0.002 if col else 0.011
    ink = np.flatnonzero(body > threshold)
    gap = np.zeros(L)
    gap[(ink[:-1] + ink[1:] + 1) // 2] = np.diff(ink) / s
    score = 2.5 * np.maximum(0, rule - 0.16) - avg(np.minimum(body * 20, 1), 0.42 if col else 0.13)
    score += np.minimum(gap, 1) * 0.55
    ii = np.flatnonzero(np.diff(score))
    up = score[ii] < score[ii + 1]
    ii = ((ii[1:] + ii[:-1] + 2) // 2)[up[:-1] & ~up[1:]]
    ok = np.ones(L, "B")
    ps = []
    for p in ii[np.argsort(-score[ii])]:
        if ok[p] and min(p, L - p) > 0.45 * s:
            ps.append(p)
            rad = int(0.87 * s)
            ok[max(0, p - rad) : p + rad + 1] = 0
    p = np.sort(np.array(ps, dtype=int))
    # Summarize the bands on both sides. Descriptors stay in character units.
    grid = np.r_[0, p, L]
    heights = np.diff(grid) / s
    mass = np.diff(b[grid, -1]) / s**2
    line = rule[p]
    flags = line > 0.36
    seq = np.arange(len(p))
    h, l = heights[:-1], heights[1:]
    f = [
        p * 0 + col,
        p / s,
        (L - p) / s,
        p / L,
        seq,
        len(p) - seq,
        seq * 0 + s,
        line,
        seq * 0 + flags.sum(),
        seq * 0 + flags.sum() / (len(p) + 0.1),
        np.cumsum(flags),
        flags.sum() - np.cumsum(flags),
        rule[grid[:-2]],
        rule[grid[2:] % L],
        np.minimum(h, l),
        np.maximum(h, l),
        h,
        l,
        mass[:-1],
        mass[1:],
        np.minimum(mass[:-1], mass[1:]),
        mass[:-1] / h,
        mass[1:] / l,
    ]
    for profile, t in ((body, 0.003), (full, 0.015), (body, 0.04)):
        ix = np.flatnonzero(profile > t)
        m = np.searchsorted(ix, p)
        a = np.r_[-1, ix, L]
        left = (p - a[m]) / s
        right = (a[m + 1] - p) / s
        span = left + right
        f.extend(
            [
                span,
                np.minimum(left, right),
                span / (np.median(span) + 0.1) if len(span) else span,
                m / s,
                (len(ix) - m) / s,
                avg(profile, 0.25)[p] * 100,
            ]
        )
    base = gap[p] > (1.1 if col else 0.5)
    has_rules = flags.sum() > base.sum() * (0.23 if col else 0.52)
    f.extend(
        [
            gap[p],
            flags.sum() / (base.sum() + 0.5) + seq * 0,
            seq * 0 + base.sum(),
            np.where(has_rules, flags, base),
        ]
    )
    if len(p):
        distance = abs(p[:, None] - p) / s
        for a in (line > 0.4, base):
            f.append(np.min(np.where((distance > 0) & a, distance, 500), 1))
        for v in (gap[p], line, span):
            f.append(np.max(np.where((distance > 0) & (distance < 2.2), v, 0), 1))
        for v in (heights[:-1], heights[1:]):
            f.extend([np.mean(abs(heights[:, None] - v) < 0.23, 0), abs(v - np.median(heights))])
    else:
        f.extend([p] * 9)
    f.extend([seq * 0 + body.mean() * 100, seq * 0 + full.mean() * 100])
    return p, np.array(f, dtype="f").T


def logits(features, trees):
    # Symmetric depth-four trees. Each comparison contributes a bit of the leaf index.
    q = np.clip(np.rint(27 * np.log1p(features.clip(0) * 15)), 0, 255).astype("B")
    model = trees
    a = np.zeros((len(model), len(q)), dtype="B")
    for j in (6, 4, 2, 0):
        a = 2 * a + (q[:, model[:, j]].T > model[:, j + 1, None])
    return model[:, 8:].view("b")[np.arange(len(model))[:, None], a].sum(0)


def proposals(b, edges_list, s):
    # Compare the bands on either side in the coordinate system defined by
    # the perpendicular separators. One wrapped line seldom fills many cells.
    views = [cuts(b, edges_list[0], s, 0), cuts(b.T, edges_list[1], s, 1)]
    for k, (p, f) in enumerate(views):
        other, of = views[1 - k]
        opp = np.r_[0, other[of[:, 44] > 0]]
        g = np.r_[0, p]
        mass = areas(b, np.r_[g, len(b) - 1], np.r_[opp, len(b.T) - 1]) / s**2
        filled = mass > 0.1
        a, c = filled[:-1], filled[1:]
        pair = (a & c).sum(1)
        count = filled.sum(1)
        new = [
            pair,
            pair / (1 + (a | c).sum(1)),
            mass[:-1, 0],
            mass[1:, 0],
            mass[:-1, -1],
            mass[1:, -1],
            count[:-1],
            count[1:],
            count[:-1] / len(opp),
            count[1:] / len(opp),
            0 * p + filled.mean(),
            0 * p + filled[:, 0].mean(),
            0 * p + len(opp),
            0 * p + np.median(count),
            0 * p + mass[:, 0].mean(),
        ]
        # How close is the nearest text on each side within a perpendicular band?
        L = len(b) - 1
        fg = np.diff(np.diff(b[:, np.r_[opp, len(b.T) - 1]], axis=1), axis=0) > 0
        step = np.arange(L)[:, None]
        left = (p[:, None] - 1 - np.maximum.accumulate(np.where(fg, step, -L))[p - 1]) / s
        right = (np.minimum.accumulate(np.where(fg, step, 2 * L)[::-1])[::-1][p] - p[:, None]) / s
        space = left + right
        for t in (0.22, 0.5, 0.85, 1.2, 2.2, 4.0):
            new.append((space < t).sum(1) / (pair + 1))
        for v in (left, right, space):
            new.extend(
                [
                    np.min(v, 1),
                    np.sort(v, 1)[:, min(1, len(opp) - 1)],
                    np.mean(v.clip(0, 3), 1),
                    v[:, 0],
                    v[:, -1],
                ]
            )
        if len(p):
            d = abs(p[:, None] - p)
            for v in (pair, f[:, 23], count[1:]):
                new.extend(
                    [
                        np.max(np.where((d > 0) & (d < s * 3.5), v, 0), 1),
                        np.mean(abs(v[:, None] - v) < 0.24, 1),
                    ]
                )
        else:
            new.extend([p] * 6)
        # Is there evidence of a perpendicular rule ending at this gap?
        curve = edges_list[1 - k].sum(0).astype("f")[:, None]
        center = curve[p, 0]
        new.extend([center, p * 0 + curve.mean(), p * 0 + curve.max()])
        for radius in (0.38, 2.5):
            a = band(curve, p, int(radius * s) * 2 + 1)
            low, high = a.min(1).ravel(), a.max(1).ravel()
            new.extend([low, high, high - low, high - center, center - low])
        # A lone narrow symbol followed by a right-aligned amount is a frequent
        # false column. Compare its mass and occupancy with both neighboring strips.
        for v in (mass.max(1), mass.sum(1) / (count + 0.2), mass[:, 0] / (0.02 + mass.sum(1))):
            u, w = v[:-1], v[1:]
            new.extend([u, w, np.minimum(u, w)])
        for v in (left, right):
            near = v - v.min(1)[:, None] < 0.26
            new.extend([near.sum(1), near.mean(1), near.sum(1) / ((v < 8).sum(1) + 0.01)])
        # Is the union of both proposed strips a more usual width?
        h, l = f[:, 16], f[:, 17]
        sizes = np.r_[h, l[-1:]]
        for v in [h, l, h + l]:
            new.extend(
                [
                    np.sum(abs(sizes[:, None] - v) < 0.42, 0),
                    abs(v - np.median(sizes)) if len(v) else v,
                ]
            )
        # Does a cut interrupt several adjacent rows at the same text position?
        close = space < 0.36
        new.extend(
            [
                close[:, 0],
                close[:, -1],
                (close[:, 1:] & close[:, :-1]).sum(1),
                (left < 0.22).sum(1),
                (right < 0.22).sum(1),
            ]
        )
        yield p, np.column_stack((f, *new)).astype("f")
        b = b.T


def intervals(b, e, u, z, s, col, orth):
    """Score a whole possible rowspan or colspan rather than independent edges."""
    L = len(b) - 1
    R, C = len(u) - 1, len(z) - 1
    q = np.diff(np.diff(b[:, z], axis=1), axis=0)

    def reduce(a, how=np.add):
        return how.reduceat(a, u[:-1], axis=0)

    def prefix(a):
        return np.vstack((np.zeros((1, C)), np.cumsum(a, axis=0)))

    def dil(a, p):
        return band(a, p, max(3, s // 2)).max(1)

    mass = reduce(q) / s**2
    filled = mass > 0.07
    y = np.arange(L)[:, None]
    lo = reduce(np.where(q > 0, y, L), np.minimum)
    hi = reduce(np.where(q > 0, y, -1), np.maximum) + 1
    start = np.minimum.accumulate(np.where(filled, lo, 2 * L)[::-1], axis=0)[::-1]
    end = np.maximum.accumulate(np.where(filled, hi, -L), axis=0)
    # Measure support exactly where a line would pass through this slot.
    width = np.diff(z)
    line = dil(np.add.reduceat(e, z[:-1], 1), u[1:-1]) / width
    support = line.mean(1)
    # Evidence of text crossing an internal cut, or repeated at the same offset.
    gap = (start[1:] - end[:-1]) / s
    cross = dil(q, u[1:-1]) / s
    i, j = np.triu_indices(R + 1, 2)
    content = prefix(filled)
    bars = prefix(line > 0.7)
    splits = prefix((gap > 1.25) & filled[:-1] & filled[1:])
    # Cap the run length before expanding the candidates over all slots.
    short = j - i <= 35
    i, j = i[short], j[short]
    count = content[j] - content[i]
    # Keep candidates spanning a plausible block. Reject runs of clearly separate entries.
    sel, k = np.where(
        ((bars[j - 1] == bars[i]) | ((j - i)[:, None] <= 3))
        & ((count <= 3) | (splits[j - 1] == splits[i]) | (col & (count < 6)))
        & ((count > 0) | ((j - i)[:, None] <= 3))
    )
    i, j = i[sel], j[sel]
    size = j - i
    n = count[sel, k]
    # Distances are expressed in character heights, not pixels.
    h = (u[j] - u[i]) / s
    left = (start[i, k] - u[i]) / s
    right = (u[j] - end[j - 1, k]) / s
    f = [
        col + 0 * i,
        i,
        k,
        j,
        R - j,
        C - k,
        i / R,
        k / C,
        size,
        size / R,
        0 * i + R,
        0 * i + C,
        h,
        width[k] / s,
        left,
        right,
        abs(left - right),
        abs(left - right) / h,
        np.minimum(left, right),
        n,
        n / size,
        content[-1, k] / R,
        mass[i, k],
        mass[j - 1, k],
    ]

    def total(a):
        t = prefix(a)
        return t[j, k] - t[i, k]

    def internal(a):
        t = prefix(a)
        return t[j - 1, k] - t[i, k]

    def ends(a):
        t = np.pad(a, ((1, 1), (0, 0)))
        f.extend([t[i, k], t[j, k], np.minimum(t[i, k], t[j, k])])

    aggregate = total(mass)
    f.append(total(mass**2) / (aggregate**2 + 0.001))
    for v in (line, gap):
        ends(v)
    for v in (line, cross, gap < 0.5, gap > 2, gap.clip(0, 4)):
        f.append(internal(v) / (size - 1))
    long = np.broadcast_to(support[:, None], line.shape)
    ends(long)
    f.extend(
        [
            internal(long - line) / (size - 1) + 1,
            line.max(0, initial=0)[k],
            line.sum(0)[k],
            line.sum(1)[i],
            line.sum(1)[j - 2],
            internal(line),
        ]
    )
    side = dil(orth, z[1:-1]).T
    side = np.column_stack((np.zeros(L), side, np.zeros(L)))
    x = reduce(side) / np.diff(u)[:, None]
    for t in (x[:, :-1], x[:, 1:]):
        f.extend([total(t) / size, t[i, k], t[j - 1, k]])
    # Compare a spanning label with the midpoint or tab stop of an
    # ordinary entry in this band. Estimate the midpoint without the label.
    occ = filled.sum(1)
    cent = np.where(filled, (hi + lo - u[:-1, None] - u[1:, None]) / s, 0)
    hits = filled.sum(0)
    outer = np.pad(filled, ((1, 1), (0, 0)))
    f.extend([(h - left - right).clip(0), outer[i, k], outer[j + 1, k]])
    centers = (u[:-1] + u[1:]) / 2
    mid = (start[i, k] + end[j - 1, k]) / 2
    other = cent.sum(1)[:, None] - cent
    usual = (other / (occ[:, None] - filled + 0.01)) * s / 2 + centers[:, None]
    first = abs(mid - usual[i, k]) / s
    last = abs(mid - usual[j - 1, k]) / s
    f.extend(
        [
            first,
            last,
            np.minimum(first, last),
            abs(first - last),
            np.minimum(first, last) / h,
            i * 0 + filled.mean(),
            i * 0 + mass.mean(),
            hits[k] / (hits.max() + 0.1),
            h / size,
            left / (1 + h / size),
            right / (1 + h / size),
            i * 0 + s,
        ]
    )
    for p, case, margin in [(lo - u[:-1, None], i, left), (u[1:, None] - hi, j - 1, right)]:
        p = p / s
        med = np.sort(np.where(filled, p, L), axis=1)[np.arange(R), np.maximum(0, occ - 1) // 2]
        close = (abs(p - med[:, None]) < 0.35) & filled
        f.extend(
            [
                med[case],
                abs(margin - med[case]),
                close.mean(1)[case],
                close.mean(0)[k],
                total(close) / size,
                (close.sum(1) / (occ + 0.1))[case],
                i * 0 + close.sum() / (filled.sum() + 0.1),
            ]
        )
    # Repeated labels in the first column can mark new sections. A staggered
    # header instead leaves blanks on the opposite sides in the rows around it.
    single = (hits == 1) & filled[0]
    chain = np.r_[False, filled[0], False]
    alt = ~chain[:-2] & ~chain[2:]
    f.extend(
        [
            chain[k],
            chain[k + 2],
            single[k],
            0 * i + single.mean(),
            0 * i + (single & alt).sum(),
            alt[k],
        ]
    )
    zsup = x.mean(0)
    f.extend(
        [
            zsup[k],
            zsup[k + 1],
            np.maximum.accumulate(zsup)[k],
            k < zsup.argmax(),
            zsup.mean() + 0 * i,
        ]
    )
    # A line across most of the table may separate the header from the body.
    # Under transposition the relevant line is the orthogonal one.
    bars = zsup[1:-1] if col else support
    head = np.r_[bars > 0.55, True].argmax() + 1
    start, end = (k, k + 1) if col else (i, j)
    top = (filled.T if col else filled)[:head]
    f.extend(
        [
            i * 0 + head,
            end <= head,
            start < head,
            end == head,
            i * 0 + np.sum(bars > 0.55),
            i * 0 + top.mean(),
            i * 0 + top.size - top.sum(),
            i * 0 + (top.sum(0) == 0).sum(),
            hits[k] + size - n,
            hits[k] - n,
            R - hits[k] + i * 0,
            R - hits[k] - size + n,
        ]
    )
    # How plausible is the center of a group compared with either endpoint?
    symmetry = abs(2 * mid - usual[i, k] - usual[j - 1, k]) / s
    f.extend([symmetry, symmetry / h, np.minimum(first, last) / (symmetry + 0.25)])
    # A header or a category spanning two columns usually has children below.
    owner = np.pad(filled, ((0, 0), (1, 1)))
    for o in (owner[:, :-2], owner[:, 2:]):
        count = total(o)
        f.extend([count, count / size, count - n + size, total(o & filled)])
    # Compare mass and alignment with text in ordinary slots of this strip.
    aligned = (abs(cent) < 0.42) & filled
    f.extend(
        [
            total(aligned),
            aligned.mean(1)[i],
            aligned.mean(1)[j - 1],
            aggregate / (size + 0.01),
            aggregate / (mass.mean() + 0.01),
            total(mass.mean(1)[:, None] + mass * 0) / size,
        ]
    )
    return i, j, k, np.array(f, dtype="f").T


def restore(x):
    """Use the ratio of two derivative energies to detect diffuse edges.

    Subsample across rows and measure adjacent horizontal differences.
    Additive noise raises the typical second difference. A blur instead
    shrinks its energy relative to the first. Limit the amplification on
    edges with intermediate confidence to avoid boosting JPEG ringing.
    """
    if min(x.shape) < 4:
        return x
    d = np.diff(x[::4].astype("h"))
    u = np.diff(d)
    n = np.median(abs(u))
    if n > 8:
        b = box(x, 1)
        return np.where(abs(x - b) > 29, x, b).astype("B")
    r = u.std() / (d.std() + 0.001)
    if 0 < r < 1.29:
        a = x.astype("f")
        y = a + (2 if r > 1.18 else min(14, 7 / r**2)) * (a - box(a, 1))
        return y.clip(0, 255).astype("B")
    return x


def consensus_grid(views):
    """Match boundaries by mutual nearest neighbor within one glyph height."""
    bounds = []
    sources = [list(proposals(b, e, s)) for b, e, s in views]
    shape = views[0][0].shape
    for d in range(2):
        p, feat = sources[0][d]
        scale = views[0][2]
        bias = 1 + 2 * d
        raw = logits(feat, CUTS) * (4 / 3) + bias
        # The coarse grid also provides an independent geometric vote. Demand
        # slightly more support for a column absent from that first grid.
        raw -= 3 * d * (feat[:, 44] == 0)
        votes = []
        for src, (b, _, _) in zip(sources[1:], views[1:]):
            u, f = src[d]
            if len(u) and len(p):
                q = logits(f, CUTS) * (4 / 3) + bias
                distance = abs(u[:, None] * shape[d] / b.shape[d] - p)
                jj = distance.argmin(0)
                keep = (distance.min(0) < scale) & (distance.argmin(1)[jj] == np.arange(len(p)))
                votes.append(np.where(keep, q[jj], -15).clip(-30, 30))
        # Keep the native image's vote at full strength. Bound the impact
        # of either auxiliary view. Missing evidence is a modest negative.
        value = raw + sum(votes) / max(1, len(votes))
        bounds.append(np.r_[0, p[value > 0], shape[d] - 1])
    return bounds


def consensus_spans(views, y, z):
    """Reproject a single logical grid before pooling interval scores."""
    masks = []
    for d, (u, v) in enumerate(((y, z), (z, y))):
        h, w = len(u), len(v)
        mask = np.zeros((h - 1, w - 1))
        for k, (b, e, s) in enumerate(views):
            b = b.T if d else b
            # Test the SAME logical intervals in all resolutions. A separate
            # grid per view would put the row indices out of correspondence.
            r = np.rint(u * (b.shape[0] - 1) / u[-1]).astype(int)
            l = np.rint(v * (b.shape[1] - 1) / v[-1]).astype(int)
            if min(np.diff(r).min(), np.diff(l).min()) == 0:
                continue
            i, j, c, f = intervals(b, e[d], r, l, s, d, e[1 - d])
            key = (i * h + j) * w + c
            score = logits(f, MERGES) * 1.6 - (7 if d else 9)
            # At the native scale, favor a horizontal group before the first
            # header rule when left tabs recur, right tabs vary and at most
            # one of its slots holds ink. Ordinary blanks still compete.
            if d and not k:
                score += 12 * (
                    (f[:, 72] > 0.81)
                    & (f[:, 79] < 0.75)
                    & (f[:, 92] > 0)
                    & (f[:, 91] <= 3)
                    & (f[:, 19] <= 1)
                )
            if not k:
                # In sparse headers, an occupied slot often covers adjacent
                # blanks. Counterbalance that vote when left tab stops vary.
                score += 18 * d * (f[:, 96] < 0.5) - 18 * d * (f[:, 72] < 0.4)
                first = (i, j, c)
                raw = score
                other = np.zeros(len(score))
                keys = key
            else:
                _, a, t = np.intersect1d(keys, key, return_indices=True, assume_unique=True)
                other[a] += score[t].clip(-40, 40)
        values = raw + other / max(len(views) - 1, 1)
        i, j, c = first
        for index in np.argsort(-values):
            if values[index] < 0:
                break
            part = mask[i[index] : j[index], c[index]]
            if not part.any():
                part[:] = 1
                part[-1] = -1
        masks.append(mask[:-1])
    return rectangles(masks[0], masks[1].T)


def lattice(b, s):
    """Infer a regular grid only when repeated text centers support one.

    Dilating horizontally connects glyphs within each label. Peaks with
    enough independent votes locate the tracks of the grid. At half-step
    positions, an entry likely sits across two cells. Longer centered groups
    can grow symmetrically into unused positions. A single ambiguous label
    is insufficient to override the general algorithm.
    """
    (x, y, w, h, _), _ = runs(~erode(~b, int(s * 0.54) * 2 + 1))
    x, y, w, h = np.array([x, y, w, h])[:, h > 0.41 * s]
    out = []
    for v, L in ((y + h // 2, len(b)), (x + w // 2, len(b.T))):
        if not len(v):
            return
        a = np.convolve(
            np.bincount(v, minlength=L),
            np.exp(-0.5 * (np.arange(-s, s + 1) / (0.26 * s)) ** 2),
            "same",
        )
        q = np.flatnonzero((a > 0) & (a == band(a, np.arange(len(a)), int(s * 1.6)).max(1)))
        q = q[np.diff(np.r_[-s, q]) > s * 0.5]
        t = max(2, 0.28 * len(out[0][2]) - 0.28) if out else 2
        strong = q[(abs(q[:, None] - v) < s * 0.52).sum(1) >= t]
        if len(strong) < 3:
            return
        if out:
            q = strong
            if min(np.diff(q)) < 3 * s:
                return
        else:
            dist = abs(q[:, None] - strong).min(1)
            q = q[(dist == 0) | (dist > 0.65 * np.median(np.diff(strong)))]
        z = np.rint(2 * np.interp(v, q, np.arange(len(q)))).astype(int)
        u = z // 2
        r = z % 2
        if abs(2 * v - q[u] - q[u + r]).mean() > (0.19 if out else 0.31) * s:
            return
        out.append((u, r + 1, np.r_[0, (q[:-1] + q[1:]) // 2, L]))
    (row, h, y), (col, w, x) = out
    n, m = len(y) - 1, len(x) - 1
    occ = np.zeros((n, m))
    cells = list(zip(row, col, h, w))
    if len(cells) < 0.55 * m * n:
        return
    for i, j, r, c in cells:
        occ[i : i + r, j : j + c] += 1
    if occ.max() > 1:
        return
    spans = []
    for i, j, r, c in cells:
        if not i:
            while j and j + c < m and not (occ[i : i + r, j - 1] + occ[i : i + r, j + c]).any():
                j -= 1
                c += 2
            if c > 1 and j and j + c == m and not occ[i : i + r, j - 1].any():
                j -= 1
                c += 1
        if not j and c == 1 and (h[col == j] > 1).any():
            while i and i + r < n and not occ[i - 1, j] + occ[i + r, j]:
                i -= 1
                r += 2
        occ[i : i + r, j : j + c] = 1
        if r * c > 1:
            spans.append((i, j, r, c))
    if len(spans) > 1:
        return y, x, spans


def predict(x, capture=None):
    """Return a quarter-turn, y edges, x edges and nontrivial cell spans.

    Optional capture receives the actual image in the output coordinate system.
    """
    x = deskew(restore(x))
    views = []
    for ratio in (1, 0.76, 1.3):
        k, a, b, s = prepare(x if ratio == 1 else warp(x, ratio))
        e = [edges(v, s) for v in (a, a.T)]
        matrix = integral(b)
        if ratio == 1:
            if capture:
                capture(a)
            # The complete frame path needs only the native resolution.
            direct = ruled(e, s, matrix)
            if direct:
                (y, z), (p, q) = direct
                return k, y, z, rectangles(p, q.T)
            centered = lattice(b, s)
            if centered:
                return k, *centered
            orig = k
        if k == orig:
            views.append((matrix, e, s))
    y, z = consensus_grid(views)
    return orig, y, z, consensus_spans(views, y, z)


# Eight split bytes and sixteen signed votes per symmetric decision tree.
# Transposing the table places similar feature IDs and votes next to each
# other before compression. Only the numerical parameters are encoded.
PARAMETERS = (
    b"002M$0RR90|NsC0{{R4h+@DARLo%40FadjcNyoc$!<e;o`I2u}TwSBR@9`lGCUcuCW<0d&*LG{l0QBAz&WL+z"
    b";&kvyQ_4uLKh-PurWAFJXiVkkKm@0a0su`<i{=DF0acZqay2}=Q6Px^80IV6s9!i>!5_WkMU}a)ddGKmvjL|`"
    b"b+0nE0$RN@!iztYX90Z$+U#6PhIO*&QiiSN0oh@+4Q(LF0z`b?Hf{k$sV)Nue9@`s5iYtvzgt*Ne}=+hy*xT+"
    b"x!zhF$nx_U2*nEF+woo&{Fj@#VQT6*o(Zxc_#2eE`n9Z8_%;c4QdDD@5&IS*)vY%C(|f9!W^QlQW0kP&^nemq"
    b"QCOhYOs$#>HOV9mEbMWCe4v8WRF*ygHU>3&x5LK?LMzIRzr|MCWZ#OeK%(jlKb)gPftio51~O5wU~!^VT8^h>"
    b"D#aXQxK^l0T4N6-9wRxI1?>eo=5HD)r59z0Tu77))Hdk+%ZoFt$nYVNcPlfbAb;NzBU&^CViz`6uk?x~ZYYis"
    b"kQ&J;G6ekHoOV{3LOg@oz^5e<_c}U@h5x~7o|J)a`DXR+x*9GC447$SC!wm;Zbkf!__lAXtJi=MYk+c&Igga7"
    b"h6xtwaH9pk1N2n5f%jKET`6d8A~jG}A;LtiS8eRSCGP29S0i=>Q>DvO7XAyhs?eS*C#Gnd4EGEDt^YPK;I>&J"
    b"7;bi-M&j}2WU(y-jvjSN)U+vJ`|wWOEu{MDw^PZ${I3}C*CpYCZ`?l8IhPk2*w$rV(ir_jzPdF6!UC&l!c?~~"
    b"LP!Hbt1R7?hWvHRfGXHO77VB{i@C+Tp;w%jpA>==kHuj(z-;8kvHsG#O}#UGpLUa6p*|$4s+j2XzOu(gSweR8"
    b"4?^TG@uU(M%`uNnB^bEm;MY~)UC!>I9(w+@A`Z-78x^t_x&ToLC1mIKLs$HYw01t>zmMNv8;%W6Z=Xd`77C^N"
    b"korwDc!K4wb2~2r@Fh7)z4vR|{8BC^pCT)`{}j72m9XW|TnM7|fY2JvaZfb@cyXP>)nSd##lvGSwyL4j89@Er"
    b"wEQK$(?j}Lz+xt@YiGyJ<&*|k1TcOmpw{}sB?XSgvFSXa=V9+*RbBo>JaJz{t8hbOhOr)8gKDmG!TnLxSO3*^"
    b"M&y->2^7gF0~vH~hYq<7OatFN{rW<q=NLTF*MRI`kAzn4y0iMq=(4*F^@vz0R;`5tcz`ooy^FUD(He7=IA8~w"
    b"98+a{PG1c3M}N(wFH$Um8b-HTg`<W6$i=Om21Y!rX&OrL6mM3(x<J1(>*dZ?{&l!cvm}w(V!t2TC7QPDBg6a0"
    b"s#?$&TMo+wvXyn<DDi>Iofg<aAG$3Fxn*#VYVK@EW+nbwGs!TB`+GEN@M<Lx4!0CJS`BtW(VIBvDP>P&4htkP"
    b"fvB&GEO1%)Zqcp<-=#pnN9!K1%l!x_)VUZPv>-F+#UU_q*V0O54u#~ZQk`LbkIaDOpPYhughKm-At^edUS<zq"
    b"k%5=Cx^jzi#h!e)w2!{#J@tUm&o6tp@$qolFhJky^j;-qVzEoms$~UuR)yC^d{6r<xJRPg_dYcNJ!p%RHUXO&"
    b"eHl`GV`PcYw@yphzdjv{pv{rbkRdE1p_hWV`8GhAuRPlcyyX#`C<+k!HCCr-DX*Te=*Z7B2OSk01@TE|_;j`="
    b"Rw_QNW|yJ2w@?-8WZJxJCKlv=QuUnXln}msaa*2}`UD)=r?Rwa2A8`dBvNl${Er<i`_PqY6X0s$7?8gO%n2!1"
    b"BxkLEuY8U4`20R{fI$;MAG~PwiNf8mXNbn9V>QD{|5G3SfErIMNlc@z+OO%8T`Ix&SxC<8Nkw8P%#m$IRT3L~"
    b"8b#@#Rkd0PVUo(lm#k99i&lYH5ZEc4b>OGm`%_1YVQHm<r=Kh&nvSIyB!(Y>Wt%GzD$SEJCfS+ZMbs2Cc1W9|"
    b"9l-7zpWd~h1paFMNkqaMsoo~cUBa!^u`rOyidG2MiJX}8)9?-1{CwZwBx$3MG#D*_=&u+~$eATjKyxJGOGLgm"
    b"0?h4$t|M6W(HVi_@(TU<FX*HAY&cV|{7q&$mE{0>D8y@n1uNPqJ<|U(?DpM<te1SK`oBEQ(SWKPSKM6xg9zJ<"
    b"js-I6JhqgsyiPbSrX?X_eR}+|0yuCMd^#SA$BdHxIO?xV$n27Ji}3!ahEN{n^WP1;yLa}&_+^{vBoLp(M9&$@"
    b"eA*s&ORlJQzR$Q;z#IX)m7H!zx-se;MtdWS$*uL1Gqh#-t7RGInGU(!1VW>&Ns8C3gSCT%IZS`7;73D_tjan4"
    b"0OkI<r4Se(FB<~(%-3xFJ+g|l3{&oaB`JJXrlHt4S#1Waf9JjA_L4!GQxrl!JG%IzDarWt6xOZEx#kRU*e<iL"
    b"mb)jB4iA62OUrz=agF(E0jSk^kKH89l@qysmQz$m{3i3dBaqT$-eTd1ZV#AC2D~G>3r_Fac}&}t=C^*^FhyAv"
    b"np;8xb7eu6-Z#U|)qUrE6Kr!@f<*={@>v>-rj0;YPw0&wXBucFV}ZUHp_UiF=1CxoF<i*%E`V?A$XxYKM#i}("
    b"ZokqRDpsPWn<dFlmF_tpLzO8PMFz+o6!Tgdv_vrwdg>SgcUVFb&`xD{qv_4)$}Qx`n1FX?8BhHx+|A(_dwl(y"
    b"IU2uA^=l{vP?6rp_93BR6+<`UO>Fr7{~9;|KsnUfokDo+!*=y0dF)E~zQ4R==3zz6q^CRjf&3^9wyHGVbV9ai"
    b"S|2b7fDYIwk@oeYMZQYwRooaUlOpK9`{WO|8Ici*u{YuXpB0Py;O48>W#^BY87rjRhY=I@*w3J+eas&uM6X(G"
    b"g)D#ToF=eutgC@5C-rNx5GYNsVxF3m?%6(oonFg>tH@dgGyPSA!UpEI8A5AXThR!=2YZz}HS~C>_e$nsWC~I}"
    b"<)&~Zv{KA94RsaLjs{PfTTIpuwzCl&4TjF(#*I0oUVy*FNX}GP7`3+e-DgPC^kQOs*7<sIR7iqEk_M0X+%_TH"
    b"&UY)AX-ZJH$L|N{5izt9_ALIE459*iFiG&r0-W(tmQ0}c@O9n#o%mrAQCJ*HjXLa2xZ%K3z#Qrc)!~-%QP&;L"
    b"#H3l9;y<c7`<KoNeiecO*LRZ!es&5g8b>gU`iwn#ms0l_E_o+;5UxUz4<81<0_R;62O`BLh^yU2bf51Vg!`C6"
    b"h}0B1<6GYMIG2(ch+XQZC!T3)xKYY0<fRf&D2%t8HpK|g)|zSX^$8%0Tf_8(QLsZo8Ucsb5vu2UBnuu&l5!hh"
    b")@E1#1W1&+yKs7!Mt1X!`S0@3x1|H_#`w^v^6^6<bg(PrdyY-}`&C9G>Vr}JwlW$jg)n`2q}>^UERo|3Xe?Ph"
    b"22Il;tGBT9(MFKtTRYJ=lJZKHJ8cr%81M@o-1I+XZLLLMnV|~jt9zMU?ty@1_V%Y|`xHWys}?926Y6b2&5qM<"
    b"jv`I`*mX!6!7%N33JFs5z+5!Z$oZFCU<a}%A=;z=I2j2=(&w`zS?;D3|7bKB?vUh?1iuMPEd+VkCfKQjQb(Tl"
    b"#Z>jE$oDII#Ih(qD&KHJddL9yhUhRpcoXATbXi_YRuipk9PSN%l;MqhBM9Dl!oTtVOtNJ+U2=nT6JQL|`bPwP"
    b"{8Aqe>)XFnYx`E3&K8W&uSP?kBp>yAPAq&IjBaX92v~Vh4AC1$KE6G-&2k&*8+p|7JSgiLjPn3j@Nhj;I|r+o"
    b"Du|2=-7P=7KwL&=+;_ZployLFxyCP~>>rJ55&rdUn7{"
)
TREES = np.frombuffer(decompress(b85decode(PARAMETERS)), dtype="B").reshape(24, -1).T
CUTS, MERGES = TREES[:90], TREES[90:]
