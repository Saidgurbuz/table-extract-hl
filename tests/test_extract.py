import json
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from docs import readable_hl1k, readable_hl1k_v1, readable_hl16k, readable_hl16k_v1
from table_extract_hl import Layout, extract, extract_with_frame, load
from table_extract_hl.extract import MODELS

ROOT = Path(__file__).resolve().parents[1]
IMAGE = ROOT / "examples/ferry.png"
EXPECTED = (6, 5, ((0, 0, 2, 1), (0, 1, 1, 2), (0, 3, 1, 2)))
REFERENCES = {
    "hl1k_v1": readable_hl1k_v1,
    "hl16k_v1": readable_hl16k_v1,
    "hl1k": readable_hl1k,
    "hl16k": readable_hl16k,
}
SIZES = {"hl1k_v1": 997, "hl16k_v1": 15898, "hl1k": 996, "hl16k": 15904}


class TestExtract(unittest.TestCase):
    def test_size(self):
        self.assertEqual(set(MODELS), set(SIZES))
        self.assertEqual(set(MODELS), set(REFERENCES))
        for name, budget in SIZES.items():
            data = (ROOT / "table_extract_hl" / f"{name}.py").read_bytes()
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
                    self.assertEqual(Layout.parse(module.predict(crop)), extract(crop, model))

    def test_hl16k_observations(self):
        gray = load(ROOT / "examples/observations.png")
        result = extract(gray, "hl16k")
        self.assertEqual(result.structure, (7, 5, ((1, 0, 2, 1), (3, 0, 2, 1), (5, 0, 2, 1))))
        self.assertEqual(Layout.parse(readable_hl16k.predict(gray)), result)
        self.assertEqual(len(list(result.cells())), 32)

    def test_default_uses_hl16k(self):
        gray = load(IMAGE)
        self.assertEqual(extract(gray), extract(gray, "hl16k"))

    def test_cli(self):
        for model in MODELS:
            with self.subTest(model=model):
                result = subprocess.check_output(
                    [sys.executable, "-m", "table_extract_hl", str(IMAGE), "--model", model],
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

    def test_previous_api_aliases(self):
        import tablebytes

        original = load(ROOT / "examples/observations.png")
        for old, new in (
            ("table", "hl16k_v1"),
            ("small", "hl1k_v1"),
            ("refined", "hl16k"),
            ("gap", "hl1k"),
        ):
            self.assertEqual(tablebytes.extract(original, old), extract(original, new))

    def test_verified_aggregate_input(self):
        from demo.benchmark import read

        data = read()
        self.assertEqual(len(data), 72)
        self.assertEqual(data["HL 16 KB", "Docling"]["exact"], "53.66")
        self.assertEqual(data["HL 1 KB", "Equal mean"]["teds"], "82.23")

    def test_case_figures(self):
        import json

        from demo.cases import OUT, verify

        cases = sorted(OUT.glob("*/predictions.json"))
        self.assertEqual(len(cases), 8)
        for file in cases:
            with self.subTest(case=file.parent.name):
                verify(json.loads(file.read_text()), load(file.with_name("input.png")))
                for name in ("comparison.png", "all.png"):
                    self.assertTrue(file.with_name(name).is_file())
