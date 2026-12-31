import json
from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = json.loads((ROOT / "model" / "samples.json").read_text(encoding="utf-8"))


def start():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()


class AppTests(unittest.TestCase):
    def test_starts_empty_without_a_prediction(self):
        at = start()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.metric), 0)
        self.assertEqual(at.text_input(key="in_Area").value, "")

    def test_every_sample_predicts_its_own_variety(self):
        at = start()
        for name in SAMPLES:
            at.selectbox(key="sample_choice").select(name).run()
            self.assertFalse(at.exception)
            self.assertEqual(at.metric[0].value, SAMPLES[name]["Class"].title())
            low = any("Low confidence" in m.value for m in at.markdown)
            self.assertEqual(low, name.startswith("Borderline"))

    def test_bad_input_is_rejected_without_crashing(self):
        cases = [("Area", v) for v in ["abc", "nan", "inf", "-5", "0", "53,048", "999999"]]
        cases += [("Extent", "1.005"), ("ConvexArea", "30000"), ("Area", "25000"),
                  ("Perimeter", "600")]
        at = start()
        for field, value in cases:
            with self.subTest(field=field, value=value):
                at.selectbox(key="sample_choice").select("Seker").run()
                at.text_input(key=f"in_{field}").input(value).run()
                self.assertFalse(at.exception)
                self.assertEqual(len(at.metric), 0)
                self.assertGreaterEqual(len(at.error), 1)

    def test_typing_predicts_without_a_button_and_reset_clears(self):
        at = start()
        at.selectbox(key="sample_choice").select("Seker").run()
        at.text_input(key="in_Area").input("").run()
        self.assertEqual(len(at.metric), 0)
        self.assertIn("1 more measurement", at.info[0].value)
        at.text_input(key="in_Area").input("39000").run()
        self.assertEqual(len(at.metric), 1)
        at.button(key="reset").click().run()
        self.assertEqual(at.text_input(key="in_Area").value, "")
        self.assertEqual(len(at.metric), 0)

    def test_formulas_match_the_dataset(self):
        import ast
        import math
        tree = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
        func = next(n for n in tree.body if getattr(n, "name", "") == "derive")
        scope = {"math": math}
        exec(compile(ast.Module([func], []), "app.py", "exec"), scope)
        for row in pd.read_excel(ROOT / "Dry_Bean_Dataset.xlsx").to_dict("records"):
            for f, value in scope["derive"](row).items():
                self.assertAlmostEqual(value / row[f], 1, places=9, msg=f)

    def test_no_dataset_row_is_rejected_by_the_limits(self):
        df = pd.read_excel(ROOT / "Dry_Bean_Dataset.xlsx")
        ranges = json.loads((ROOT / "model" / "feature_ranges.json").read_text())["ranges"]
        for f, r in ranges.items():
            self.assertGreaterEqual(df[f].min(), r["min"] - 1e-9)
            self.assertLessEqual(df[f].max(), r["max"] + 1e-9)
        self.assertTrue((df.Area <= df.ConvexArea).all())
        self.assertTrue((df.MinorAxisLength <= df.MajorAxisLength).all())


if __name__ == "__main__":
    unittest.main()
