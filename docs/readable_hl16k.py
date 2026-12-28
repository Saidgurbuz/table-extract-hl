"""HL 16 KB in full, including both sets of integer tree parameters. Start at predict."""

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
                (p < 0) | (p >= h),
                255,
                a + (x[(i + 1).clip(max=h - 1), u] - a) * (p - i),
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
        extra[extra] = ((w < 5 * s) & (h < 2.4 * s) & (area > max(3, 0.028 * s * s)))[
            idx
        ]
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
    score = 2.5 * np.maximum(0, rule - 0.16) - avg(
        np.minimum(body * 20, 1), 0.42 if col else 0.13
    )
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
            f.extend(
                [
                    np.mean(abs(heights[:, None] - v) < 0.23, 0),
                    abs(v - np.median(heights)),
                ]
            )
    else:
        f.extend([p] * 9)
    f.extend([seq * 0 + body.mean() * 100, seq * 0 + full.mean() * 100])
    return p, np.array(f, dtype="f").T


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
        left = (
            p[:, None] - 1 - np.maximum.accumulate(np.where(fg, step, -L))[p - 1]
        ) / s
        right = (
            np.minimum.accumulate(np.where(fg, step, 2 * L)[::-1])[::-1][p] - p[:, None]
        ) / s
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
        for v in (
            mass.max(1),
            mass.sum(1) / (count + 0.2),
            mass[:, 0] / (0.02 + mass.sum(1)),
        ):
            u, w = v[:-1], v[1:]
            new.extend([u, w, np.minimum(u, w)])
        for v in (left, right):
            near = v - v.min(1)[:, None] < 0.26
            new.extend(
                [near.sum(1), near.mean(1), near.sum(1) / ((v < 8).sum(1) + 0.01)]
            )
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

        # Position in the local gap distribution, its reliability and a scale.
        for value in (f[:, 41], f[:, 24], np.minimum(f[:, 21], f[:, 22]), count[1:]):
            if len(value):
                dev = value - value[:, None]
                new.extend(
                    [
                        np.sum(dev < 0, 1),
                        np.mean(dev < 0, 1),
                        np.mean(abs(dev) < 0.25, 1),
                        value / (np.quantile(value, 0.75) + 0.01),
                    ]
                )
            else:
                new.extend([p] * 4)
        new.extend(
            [
                0 * p + of[:, 7].sum(),
                0 * p + (of[:, 7] > 0.36).sum(),
                0 * p + np.std(count),
                0 * p + filled[-1].mean(),
                0 * p + np.mean(np.diff(np.r_[opp, len(b.T) - 1])) / s,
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
    for p, case, margin in [
        (lo - u[:-1, None], i, left),
        (u[1:, None] - hi, j - 1, right),
        ((hi + lo) / 2, i, mid / s),
    ]:
        p = p / s
        med = np.sort(np.where(filled, p, L), axis=1)[
            np.arange(R), np.maximum(0, occ - 1) // 2
        ]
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
                total(close),
                total(abs(p - med[:, None]) * filled),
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
    f.extend(
        [
            np.maximum(left, right) / h,
            internal(gap < 0.12),
            internal(line > 0.22),
            0 * i + L / s / R,
            0 * i + np.mean(np.diff(z)) / s,
            0 * i + np.std(np.diff(u)) / s,
            occ[i] / C,
            occ[j - 1] / C,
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


def quant(features):
    """Compress nonnegative observations into approximately logarithmic bins."""
    return np.clip(np.rint(27 * np.log1p(features.clip(0) * 15)), 0, 255).astype("B")


def logits(features, trees):
    """Four comparisons select a signed integer vote in each symmetric tree."""
    q = quant(features)
    a = np.zeros((len(trees), len(q)), dtype="B")
    for j in (6, 4, 2, 0):
        a = 2 * a + (q[:, trees[:, j]].T > trees[:, j + 1, None])
    return trees[:, 8:].view("b")[np.arange(len(trees))[:, None], a].sum(0)


def consensus_grid(views):
    """Match boundaries by mutual nearest neighbor within one glyph height."""
    bounds = []
    sources = [list(proposals(b, e, s)) for b, e, s in views]
    shape = views[0][0].shape
    for d in range(2):
        p, feat = sources[0][d]
        scale = views[0][2]
        bias = 1 + 2 * d
        native = logits(feat, CUTS) * (4 / 3) + bias
        # Require more evidence of a column that the simple grid could not locate.
        raw = native - 3 * d * (feat[:, 44] == 0)
        votes = []
        for src, (b, _, _) in zip(sources[1:], views[1:]):
            u, f = src[d]
            if len(u) and len(p):
                q = logits(f, CUTS) * (4 / 3) + bias
                distance = abs(u[:, None] * shape[d] / b.shape[d] - p)
                jj = distance.argmin(0)
                keep = (distance.min(0) < scale) & (
                    distance.argmin(1)[jj] == np.arange(len(p))
                )
                votes.append(np.where(keep, q[jj], -15).clip(-30, 30))
        value = raw + sum(votes) / max(1, len(votes))
        # Estimate a residual from the candidates just above and just below
        # zero on other training documents. Preserve confident decisions.
        if len(value):
            correction = (
                quant(feat[:, [0, 44, 94, 63, 141, 16, 110, 124, 46, 34, 119, 96]])
                @ [1, -4, -6, 4, -5, -10, 2, -6, 3, 3, -4, -2]
                / 100
                - native * 0.175
                - (np.min(votes, 0) if votes else 0) * 0.11
                - value.max(initial=-100) * 0.06
                + (value > 0).sum() * 0.097
                + 16.74
            )
            value = value + (abs(value) < 23) * np.clip(correction, -13, 13)
        bounds.append(np.r_[0, p[value > 0], shape[d] - 1])
    return bounds


def consensus_spans(views, y, z):
    """Use one grid at every resolution and check related intervals together."""
    masks = []
    for d, (u, v) in enumerate(((y, z), (z, y))):
        h, w = len(u), len(v)
        mask = np.zeros((h - 1, w - 1))
        for index, (b, e, s) in enumerate(views):
            b = b.T if d else b
            r = np.rint(u * (b.shape[0] - 1) / u[-1]).astype(int)
            boundaries = np.rint(v * (b.shape[1] - 1) / v[-1]).astype(int)
            if min(np.diff(r).min(), np.diff(boundaries).min()) == 0:
                continue
            i, j, c, f = intervals(b, e[d], r, boundaries, s, d, e[1 - d])
            key = (i * h + j) * w + c
            score = logits(f, MERGES) * 1.6 - (7 if d else 9)
            if d and not index:
                # Left-aligned text can be the entire heading of a group
                # even when it does not cross the first column boundary.
                score += 12 * (
                    (f[:, 72] > 0.81)
                    & (f[:, 81] < 0.75)
                    & (f[:, 105] > 0)
                    & (f[:, 104] <= 3)
                    & (f[:, 19] <= 1)
                )
            if not index:
                score += 18 * d * (f[:, 109] < 0.5) - 18 * d * (f[:, 72] < 0.4)
                first = (i, j, c)
                raw = score
                other = np.zeros(len(score))
                keys = key
                native = f
            else:
                _, a, t = np.intersect1d(
                    keys, key, return_indices=True, assume_unique=True
                )
                other[a] += score[t].clip(-40, 40)
        average = other / max(len(views) - 1, 1)
        values = raw + average
        i, j, c = first
        if len(values):
            # Similar starts and repeated groups in a strip offer additional
            # support. Count them before making an irreversible choice.
            correction = (
                quant(native[:, [116, 8, 77, 50, 71, 23, 91, 27, 108, 126, 94, 65]])
                @ [-4, 7, 9, 2, -13, -3, 2, -7, 3, 4, -3, 9]
                / 100
                - values * 0.383
                + np.bincount(i, values > 0)[i] * 1.7
                + np.bincount(c, values > 0)[c] * 1.038
                - average * 0.114
                - 18.34
            )
            values = values + (abs(values) < 23) * np.clip(correction, -15, 15)
        for idx in np.argsort(-values):
            if values[idx] < 0:
                break
            piece = mask[i[idx] : j[idx], c[idx]]
            if not piece.any():
                piece[:] = 1
                piece[-1] = -1
        masks.append(mask[:-1])
    return rectangles(masks[0], masks[1].T)


def predict(x, capture=None):
    """Return the reading rotation, horizontal cuts, vertical cuts and merged spans."""
    x = restore(deskew(x))
    views = []
    for ratio in (1, 0.6, 1.3):
        k, a, b, s = prepare(x if ratio == 1 else warp(x, ratio))
        e = [edges(v, s) for v in (a, a.T)]
        matrix = integral(b)
        if ratio == 1:
            if capture:
                capture(a)
            direct = ruled(e, s, matrix)
            if direct:
                (y, z), (p, q) = direct
                return k, y, z, rectangles(p, q.T)
            orig = k
        if k == orig:
            views.append((matrix, e, s))
    y, z = consensus_grid(views)
    return orig, y, z, consensus_spans(views, y, z)


from base64 import b85decode
from lzma import decompress

q = (
    np.frombuffer(
        decompress(
            b85decode(
                b"002M$0RR90|NsC0{{R7LIi_JY$gE{Vr?MMiGj@gP|BfKLa7sz@44I5Mpu@`hv0E28K0hX1AgRG$XiJ_f&T=x1gGi&kodAMI9RTyo`zqVKdbz|LAY3N=olR8uV1g|ZH>tJ*L}+4a`@dP_F}VyYk{;l)wawT+Utz;}ZnyF4#%Jth)7t?^Cp}&WO5)E>@}&{d@7wcnyo=l&;1qXVE|E33*l%UYl|Bd!FymRq`Wja9T4e|rVH|%dg7SE4F8e$~;-BiGkKpkjNbz8bmG0sz$yXs($+TcJKlrz(MQIbVTNpjlG#QxrRL$kd-{3dWR1fVlN&$(t+!1G>u)2XUHRi}Unnb+aavdD3ipu!K8%5aLQM^+C#4rU$N{LsOJH*iEK+wjOjx|SW@y(TBnf)%3kp)#@NzBcT60fMgtemEub?VEV0kuSr^`A`UY$sdY!D*=TH{`1!W{I6QmTa?#5w_?yz)@XCrm9AAwrNlLr*E;!@{YCKKc0cP;qyT1W?ptoh<?)dTO(Y{e=C78o2GFTh${9Iq0b)V+2s@oC~~b2*9BL(R_SJPqLc7W;Vv;cS7zkz8@M+HXZdX6JuCArCVeBQbdP?a*tR?FT)Ph{5qjJyn`_zWM4>$mH8rlvYUlzc6^SrmKbquG{JU2J?x4Yu)W(9QeN`^zKS(c5C74ToF%flz=5&WgG+=<rNv3iiYlON_CSfpcN{dzO(qCXUYMd(nk0U3!5$ZM95XvIljXo!&OgRvNEqJ89?<62L&m+X2BZ-)d#<^QLd7!ZV>3KNmUNKHcyYY^Ae-!8!g-1h={X^@tw}hGD`IvSE(Ud|ojhmZYB1ut%8N+hh;E~{2qvNw3KhKOsT3pOv;G|^1n0Bhg+jXm_ioozIUrSNz$KPNKB`%)k2d(wMFdd2SH}%{xAsIfsBDIJRfnGIM_la4V;v_Ui+q;hXweV$`%%Z#-%((@doV@(iqb2p!3!`G;Fc#b`bZcF<@qIP07-PWxCHd<v9YPUg3%UuFgn>jGR@eO{fSaPWm{$uaz?V?Vl_DOfptJ~00f8!<1496K;^woJpS=^>L^wrSVl<>HgY-5aUE>?s1nl@^w-0`XVS(>FCp!%rVvnFD*MC8zhGWjbFv9?W)U(rZLl{X^1cj%B!;^9mnnI1eXgxyqy^IX~s1@oqR<STCnO1(9&fFK(0Fc0y*fKoqsTVyaKl_g96fHjmzF>WC9Q1X<Ht$wHO0%M=ZT=h;ZUmaZ1lB%MBne*Ds_gG7*UhT_p-|~^5yCWyIq9wZ>89~MsN(=B*u7x*pPF+}w|ajx%cPcWGO>YvbV<{t@4upj=lZ)u$PMK($|g97=QhS{!av^oc4K^u-}s=GUv2b#66YG=!I7ObtwZK>CrI-Kx!lssvqbg&lB#3j@-<A}mhf2E_X>CQPZ^2%9$bOq=QxUtXj2#)mu*e-Z1l#xm^AnAJyfZ~k@(OT;lk#kg7ofO;to>m3JVxT>VF!%Iq4M53S>2GW)RoRwTz-8cT^XG?JIF=o+(HpYgR_<E}l$9P{q)bNZ-pnYrFWzZ+qg5b}AhZ7D2>4#bC$E<gZb@jBmp2$K<v)z1vjNmjh8iijb&fdYP4jup>8~fsb3$=X@Xbi&MgB8`yE0{Cz}yZs8P0pNWEnpfWQcF@;;!++%o$91UcT9~;E;B3Z{i`e2I2o9Z16^*&N0Q=jw48(5P^_dOYlK8VYyZGLsYAlC0nLz@ZTsJ%qK?=5!7Q+_t;wc5uwT`a61%EOj1$aIzJCAq0TwkVTrid|_#$g%s{U9YJDd8BV3L<rs2xDgD`K(Zt@$fbO=m*T0<$%M&I+UO};9p-W)F`Av)ogCqzMYn-LS@)DrvpYKBqbGV_83bP{I#2%?M)n^H9kl~(1e-Ed>lt1uTjq0SaUdJ~o(45hV+_q;k_`!?-uL;d>N}9>byo^dNx$*B1A8dd{h}zdwaVvY0kI&t_Io_XrNi6?QBKxQps<qyM;so{1fry=b<UTxMuz?JvMOYh&jJ*D;R=Vf9jWV*r82(1cIW|U-H$sR0bHIj{M!k9e-_4e6y!&P4HQ;qD^X$zm9lAuWykdi0?9G-Qiz>GI}>dUE5|+|2LvDlR^MjKotCT4!lyI!P#u`9l27B2!U@{`>2~{av6mb@em^3&Zl=k4)K-9?o){4h1>k}iq?a|?SzJ>vA1lD{k>$H^jbajNsiIT4iDK9grlqZ3&`SwQORMNOY&kwLzK-)D@SzQ6g|foO1CIPcUjuZaRb@n_Hbh;xp~E6uf5b^KfJrBRO?i>qhu5^O&5nXjNAfQ!27GY`Zc~m7uwP?aM6Iu4b}RMuzGv*{fdd!tO`88dEBoA9h}2fBtJwRtX|jeffV~zTxM3!bR4mmFJcaT0-AoY;&oyPPrLqsB@6NZ~Iwy9v0(g);?5Z+8%_QrzRPOac4*L2wrV5lXQ!!^(15-qwepW?659h@#^UW43qhK7dd~M6MQwyZuJfjM+R)TxZN^%3Hl|-E5vSr6>P>_7R;g;hG#+B#06Rl}!=wj@~lWDb0EEAyw9LlSpLVrN^C@JeHo+FdM8kRc9akz0Z<!Z5_`q4P*aBwrUaz$R#d82{#27hj&faeBw$S1faE0MWVPQ9&k_yQxZ!ZySY?|{Nt=W@LFb@1cM(~$B`{Mg_O*?ok>;O4aoiY611N}-Y$DJ(bn=U=WrlCzmXqZ(3urkIh%sdHT4XfbG*H2kfPuyy)`A7v1j0oet;X04Cw;_i%ISe{yQzvOuy<y^{Uz2gO>>xdQwKUj`u7OFddLlj#tewZm3k?TY`@uMA7cDQmCgb89*V~3l)2;<>|Kmk)72>~+Hw7ZDe@E@}h+_(#xEGZg9T#Dg56&4f4&KH_*3IVLS?kw$003RAEWSh|$M7;0;x77*=dLrN5xzol>&jxWAX5xz;2FN83azT^8M%dTGL&xQ^;_J7g$U>buJ=SgNMk~P}@`u)syeAr+=;|+`Y|E;~XagBYm}l32nWeuyf15^B?^+UpE|xgnxH({mR3<T~v%gOjHDam-9xVI?EaZ$~`?YGwyv@%mv+Vn)$xmH-F;(UtT>KT9yPBto<BlLns=EIB4AtZ!XLswGM`5l(D+~`A(JAxe%m>#t@2TufbLiF4!?+vUK)Og_ZnG)5m`JH|ROQXIFQO`<howrQfXrz>G;Si4=GhpdP=N5OpbJptkrzUaCRYgl^xgNOm=}v(cUTx>f@6lQvVL=T<I$)wsku^Uxg0c}7ctqsfeHJg{7^sNyRD4n-qhtBiYFWVSMyYNwrgtX*&}xKNX#GHYSx$#4US&31wH_<4f}6L(cC<Y1qyW#g%5q^?;T%C8iLi!hMo@6R`x+K7;U7YsoH{m<IUX}(lRifpF36=AL(%=T{4?Bu`_B9#|ckF=)^YSrPM`{N{xQh=!>(^Q9&N=YI{<tUbTb7YwG9ERDbT7Dwmsni$77TW;u$8X^hdOyV%JaXbM^gH%1sbe_g)Y#q1f*8V+`a5H?t+qanM);?pKx_!abQ3ar_QG?6JiV#KGIb&I`@z!hcwl*J52hbybEN9K8X9OCDDCVyZd&H$R9j4n-OM+$EQv{i(&D}Vb^bEfmh>=NX_ntQ@d2|o3WcUHasCnEmA8je&<=%DEV{c>>Es}mJ^DusPrp~ZWHwU|N3qZtaD43JYcxJ02e9V{l1UA2I$tNHNHSc~sOIVg++vx?5?6ZpG1tkdTkDEa(fm?e&$Q0!am>m$u4hfx_zo$VS-mSmH0JI_ge;KJ{tP+k|P)|GNB+$*d5MSAacI3;B5sOpCUzt#};ykD>2#Q%CVLF!PP&&_2{{zEzOpkGx$#gbode!%R*)EA2jdI6{%Uhrrjnl$fa9f3OA;3JBgvQK4#K^h8~2PmTzxo)IcF=$@)@;Iu4Cd%rk?#(`yWcmfTI~MzSbaA<DL{6wST8n2`r7Z$r&|8>Br!%QPtJ29#X(?ByS-e`_-nd;#Nqjdh%7i(8JO@USCeC+Xy07kNg;B?k3sa_K)E&cl#>hDFXv`1vKNl9R4!|(WEzekV!Gge9NjP4d)Qw;7r!_sn!92_(=5Co+^>akD-)Kwa<Dg|3WpgTjdr63z6|)t<-#RL0<$4M~Wd{t<dc+nb`(&;S>csQ>tZ55IFtao8zzTECJ;n4Q2{Tsyk6_3-SkTVGRKex!gH)_98zA%13-8a^3~^AY;8umeKdyrE{PdiDhqmVO%vaPczgRl{Pm7Y%fcRxm`Re?^zaR"
            )
        ),
        dtype="B",
    )
    .reshape(24, -1)
    .T
)
CUTS, MERGES = q[:117], q[117:]
