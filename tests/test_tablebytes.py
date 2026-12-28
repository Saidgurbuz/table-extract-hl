import json
from pathlib import Path
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from docs import readable, readable_16k
from tablebytes import Layout, extract, extract_with_frame, load

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "examples/ferry.png"
EXPECTED = (6, 5, ((0, 0, 2, 1), (0, 1, 1, 2), (0, 3, 1, 2)))


class TestTableBytes(unittest.TestCase):
    def test_size(self):
        for name, budget in [("small", 997), ("table", 15898)]:
            data = (ROOT / "tablebytes" / f"{name}.py").read_bytes()
            self.assertEqual(len(data), budget)

    def test_ferry(self):
        original = load(IMAGE)
        for model in ("small", "table"):
            for turn in (0, 1):
                gray = np.rot90(original, turn)
                with self.subTest(model=model, turn=turn):
                    layout, frame = extract_with_frame(gray, model)
                    self.assertEqual(layout.structure, EXPECTED)
                    self.assertEqual(layout.k, -turn)
                    self.assertEqual(frame.shape, original.shape)
                    self.assertEqual(len(list(layout.cells())), 27)
                    self.assertEqual(Layout.from_dict(layout.as_dict()), layout)
                    html = ET.fromstring(layout.html())
                    self.assertEqual(len(html.findall("tr")), 6)
                    self.assertEqual(len(html.findall(".//td")), 27)
                    self.assertEqual(html[0][0].get("rowspan"), "2")
                    self.assertEqual(html[0][1].get("colspan"), "2")
                    program = readable if model == "small" else readable_16k
                    self.assertEqual(Layout.parse(program.predict(gray)), layout)

    def test_readable_versions_on_incomplete_rules(self):
        gray = load(IMAGE)
        for crop in (gray[30:, 49:-57], gray[20:-10:2, 20:-10:2], np.full((12, 26), 255, "B")):
            for model, module in [("small", readable), ("table", readable_16k)]:
                with self.subTest(model=model, shape=crop.shape):
                    self.assertEqual(Layout.parse(module.predict(crop)), extract(crop, model))

    def test_cli(self):
        result = subprocess.check_output(
            [sys.executable, "-m", "tablebytes", str(IMAGE), "--model", "small"],
            cwd=ROOT,
            text=True,
        )
        self.assertEqual(Layout.from_dict(json.loads(result)).structure, EXPECTED)

    def test_bad_inputs(self):
        for shape, dtype in [((1, 0), "u1"), ((2, 3, 3), "u1"), ((20, 20), "f4")]:
            with self.assertRaises(ValueError):
                extract(np.zeros(shape, dtype=dtype))

    def test_disallow_overlaps(self):
        with self.assertRaises(ValueError):
            Layout.parse((0, [0, 1, 2], [0, 1, 2], [(0, 0, 1, 2), (0, 0, 2, 1)]))
