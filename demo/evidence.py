"""Trace the readable implementation, then verify it against the compact file."""

import linecache
import sys

import numpy as np

from docs import readable_hl16k as model
from table_extract_hl import Layout, extract_with_frame, load


class Evidence:
    def __init__(self):
        self.image = load("examples/observations.png")
        self.prediction, self.frame = extract_with_frame(self.image, model="hl16k")
        self.cuts = []
        self.spans = []
        self.views = []
        previous = sys.gettrace()
        try:
            sys.settrace(self.trace)
            out = model.predict(self.image)
        finally:
            sys.settrace(previous)
        assert Layout.parse(out) == self.prediction
        assert self.prediction.structure == (7, 5, ((1, 0, 2, 1), (3, 0, 2, 1), (5, 0, 2, 1)))
        assert len(self.views) == 3 and len(self.cuts) == len(self.spans) == 2
        assert all(k == 0 for k, *_ in self.views)
        self.ink = self.views[0][2]
        self.boxes = list(zip(*model.runs(self.ink)[0]))

    def trace(self, frame, event, arg):
        if frame.f_globals is not vars(model):
            return None
        fn = frame.f_code.co_name
        if fn == "prepare" and event == "return":
            self.views.append(arg)
        if event == "line" and fn in ("consensus_grid", "consensus_spans"):
            line = linecache.getline(frame.f_code.co_filename, frame.f_lineno).strip()
            if line.startswith("bounds.append"):
                self.cuts.append(frame.f_locals.copy())
            if line.startswith("for idx in np.argsort") and len(self.spans) == frame.f_locals["d"]:
                self.spans.append(frame.f_locals.copy())
        return self.trace


def leaves(features, trees):
    """Signed votes, one per tree. The four tests give a 4-bit leaf address."""
    values = model.quant(features)
    address = 0
    for shift in range(4):
        f, t = trees[:, shift * 2 : shift * 2 + 2].T
        address += (values[:, f] > t) * (1 << shift)
    votes = trees[:, 8:].view("b")[np.arange(len(trees)), address]
    assert np.array_equal(votes.sum(1), model.logits(features, trees))
    return votes
