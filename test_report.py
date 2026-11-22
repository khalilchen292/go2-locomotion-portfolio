"""助手提供的验收测试；全部使用临时文件，不修改真实评估数据。"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from report import heading_deg, load_summary, make_row


class TestReport(unittest.TestCase):
    def test_heading_units_and_sign(self):
        for radians, degrees in [(0, 0), (math.pi / 2, 90), (-math.pi, -180)]:
            with self.subTest(radians=radians):
                self.assertAlmostEqual(heading_deg(radians), degrees)

    def test_load_valid_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text(json.dumps({"summary": {"seed": 7}}), encoding="utf-8")
            self.assertEqual(load_summary(path), {"seed": 7})

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_summary(Path(directory) / "missing.json")

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text("not json", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                load_summary(path)

    def test_missing_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_summary(path)

    def test_non_dictionary_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "summary.json"
            path.write_text('{"summary": []}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_summary(path)

    def test_make_row_without_hardcoded_answers(self):
        row = make_row({
            "seed": 7,
            "mean_body_vx_mps": 0.25,
            "reset_count_including_timeout": 2,
            "gait_diagnostic": {"heading_change_before_last_step_rad": math.pi / 2},
        })
        self.assertEqual(set(row), {"seed", "vx_mps", "heading_deg", "resets"})
        self.assertEqual(row["seed"], 7)
        self.assertAlmostEqual(row["vx_mps"], 0.25)
        self.assertAlmostEqual(row["heading_deg"], 90)
        self.assertEqual(row["resets"], 2)

    def test_make_row_missing_field(self):
        with self.assertRaises(KeyError):
            make_row({})


if __name__ == "__main__":
    unittest.main()
