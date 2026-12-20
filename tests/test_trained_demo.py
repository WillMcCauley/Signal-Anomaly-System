"""Optional end-to-end tests after running python -m src.evaluate --synthetic."""
import unittest

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from src.config import MIN_HISTORY, MODEL_DIR, NASA_COLUMNS, PROCESSED_DIR
from src.decision_support import severity_from_event
from src.inference import load_artifacts, score_frame


@unittest.skipUnless(
    (MODEL_DIR / "decision_support_context.joblib").exists()
    and (PROCESSED_DIR / "test_scored.csv").exists(),
    "Train the demo to compare the saved predictions, engine histories and API.",
)
class TrainedDemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(PROCESSED_DIR / "test.csv")[NASA_COLUMNS]
        cls.artifacts = load_artifacts()
        cls.batch = score_frame(cls.raw, cls.artifacts)

    def test_saved_and_per_engine_results_match_batch(self):
        saved = pd.read_csv(PROCESSED_DIR / "test_scored.csv")
        individual = pd.concat([
            score_frame(history, self.artifacts) for _, history in self.raw.groupby("unit_id")
        ])
        for other in [saved, individual]:
            for key in ["unit_id", "cycle", "anomaly_detected", "predicted_event_type"]:
                np.testing.assert_array_equal(self.batch[key], other[key])
            for key in ["anomaly_score", "critical_risk_probability", "warning_probability"]:
                np.testing.assert_allclose(self.batch[key], other[key], rtol=0, atol=1e-10)

    def test_api_matches_batch_at_three_points_per_engine(self):
        with TestClient(app) as client:
            for path in ["/health", "/sample-alert"]:
                self.assertEqual(client.get(path).status_code, 200)
            for unit, history in self.raw.groupby("unit_id"):
                history = history.sort_values("cycle")
                for count in (MIN_HISTORY, 100, len(history)):
                    with self.subTest(unit=unit, count=count):
                        prefix = history.head(count)
                        response = client.post("/predict", json=prefix.to_dict("records"))
                        self.assertEqual(response.status_code, 200)
                        result = response.json()
                        expected = self.batch.loc[prefix.index[-1]]
                        for key in ["unit_id", "cycle", "anomaly_detected", "predicted_event_type"]:
                            self.assertEqual(result[key], expected[key])
                        for key in ["anomaly_score", "critical_risk_probability", "warning_probability"]:
                            self.assertAlmostEqual(result[key], expected[key], places=10)
                        self.assertEqual(result["severity"], severity_from_event(
                            expected.predicted_event_type, expected.anomaly_detected
                        ))
