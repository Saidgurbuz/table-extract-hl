import json
from pathlib import Path
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET

import numpy as np

from docs import readable, readable_16k, readable_gap, readable_refined
from tablebytes import Layout, extract, extract_with_frame, load
from tablebytes.extract import MODELS

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "examples/ferry.png"
EXPECTED = (6, 5, ((0, 0, 2, 1), (0, 1, 1, 2), (0, 3, 1, 2)))
REFERENCES = {
    "small": readable,
    "table": readable_16k,
    "gap": readable_gap,
    "refined": readable_refined,
}
SIZES = {"small": 997, "table": 15898, "gap": 996, "refined": 15904}


class TestTableBytes(unittest.TestCase):
    def test_size(self):
        self.assertEqual(set(MODELS), set(SIZES))
        self.assertEqual(set(MODELS), set(REFERENCES))
        for name, budget in SIZES.items():
            data = (ROOT / "tablebytes" / f"{name}.py").read_bytes()
            self.assertEqual(len(data), budget)
            self.assertTrue(all(b == 10 or 32 <= b <= 126 for b in data))

    def test_ferry(self):
        original = load(IMAGE)
        for model in MODELS:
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
                    program = REFERENCES[model]
                    self.assertEqual(Layout.parse(program.predict(gray)), layout)

    def test_readable_versions_on_incomplete_rules(self):
        gray = load(IMAGE)
        for crop in (
            gray[30:, 49:-57],
            gray[20:-10:2, 20:-10:2],
            np.full((12, 26), 255, "B"),
        ):
            for model, module in REFERENCES.items():
                with self.subTest(model=model, shape=crop.shape):
                    self.assertEqual(
                        Layout.parse(module.predict(crop)), extract(crop, model)
                    )

    def test_refined_observations(self):
        gray = load(ROOT / "examples/observations.png")
        result = extract(gray, "refined")
        self.assertEqual(result.structure, (7, 5, ((1, 0, 2, 1), (3, 0, 2, 1), (5, 0, 2, 1))))
        self.assertEqual(Layout.parse(readable_refined.predict(gray)), result)
        self.assertEqual(len(list(result.cells())), 32)

    def test_default_is_stable(self):
        gray = load(IMAGE)
        self.assertEqual(extract(gray), extract(gray, "table"))

    def test_cli(self):
        for model in MODELS:
            with self.subTest(model=model):
                result = subprocess.check_output(
                    [sys.executable, "-m", "tablebytes", str(IMAGE), "--model", model],
                    cwd=ROOT,
                    text=True,
                )
                self.assertEqual(
                    Layout.from_dict(json.loads(result)).structure, EXPECTED
                )

    def test_bad_inputs(self):
        for shape, dtype in [((1, 0), "u1"), ((2, 3, 3), "u1"), ((20, 20), "f4")]:
            with self.assertRaises(ValueError):
                extract(np.zeros(shape, dtype=dtype))

    def test_disallow_overlaps(self):
        with self.assertRaises(ValueError):
            Layout.parse((0, [0, 1, 2], [0, 1, 2], [(0, 0, 1, 2), (0, 0, 2, 1)]))
