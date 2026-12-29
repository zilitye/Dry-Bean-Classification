import json
from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


class SampleSelectionTests(unittest.TestCase):
    def test_selecting_samples_updates_measurements_and_prediction(self):
        samples = json.loads((ROOT / "model" / "samples.json").read_text())
        at = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(at.exception)
        initial_prediction = at.success[0].value

        at.selectbox(key="sample_choice").select("BOMBAY").run()
        self.assertFalse(at.exception)
        bombay_measurement = at.text_input(key="in_Area").value
        bombay_prediction = at.success[0].value
        self.assertEqual(bombay_measurement, str(float(samples["BOMBAY"]["Area"])))
        self.assertNotEqual(bombay_prediction, initial_prediction)
        self.assertEqual(len(at.get("vega_lite_chart")), 1)

        at.selectbox(key="sample_choice").select("HOROZ").run()
        self.assertFalse(at.exception)
        horoz_measurement = at.text_input(key="in_Area").value
        horoz_prediction = at.success[0].value
        self.assertEqual(horoz_measurement, str(float(samples["HOROZ"]["Area"])))
        self.assertNotEqual(horoz_measurement, bombay_measurement)
        self.assertNotEqual(horoz_prediction, bombay_prediction)
        self.assertEqual(len(at.get("vega_lite_chart")), 1)
