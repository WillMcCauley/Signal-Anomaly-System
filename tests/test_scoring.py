"""Regression checks using small deterministic models. No downloads or saved weights."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import make_pipeline

from app.main import app
from src.config import MIN_HISTORY, NASA_COLUMNS
from src.data_loader import generate_synthetic_turbofan, split_by_unit
from src.decision_support import severity_from_event
from src.features import full_history_features, get_feature_columns
from src.inference import latest_alert_for_unit, score_features, score_frame
from src.preprocess import add_targets, build_preprocessor
from src.train_baseline import train_isolation_forest


class ScoringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = generate_synthetic_turbofan(units=6, min_cycles=105, max_cycles=110)
        cls.raw = raw
        train = full_history_features(add_targets(raw[raw.unit_id <= 4]))
        cls.test = raw[raw.unit_id > 4][NASA_COLUMNS]
        cls.unit = cls.test[cls.test.unit_id == 5]
        baseline, cols = train_isolation_forest(train)
        advanced = make_pipeline(
            build_preprocessor(), HistGradientBoostingClassifier(max_iter=5, random_state=42)
        ).fit(train[cols], train.event_type)
        cls.artifacts = {
            "baseline": {"model": baseline, "feature_columns": cols},
            "advanced": {"model": advanced, "feature_columns": cols},
            "context": {
                "threshold": 0.47,
                "baseline_medians": train[cols].median().to_dict(),
                "baseline_stds": train[cols].std().to_dict(),
            },
        }
        cls.client = TestClient(app)

    def test_no_target_features_or_shared_units(self):
        features = get_feature_columns(full_history_features(add_targets(self.raw)))
        self.assertFalse(set(features) & {"cycle", "unit_id", "rul", "event_type", "is_anomaly"})
        bundle = split_by_unit(self.raw, validation_frac=0.2)
        groups = [set(frame.unit_id) for frame in (bundle.train, bundle.validation, bundle.test)]
        self.assertTrue(all(groups))
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_window_warmup(self):
        frame = full_history_features(self.unit)
        self.assertEqual(frame.cycle.min(), MIN_HISTORY)
        self.assertFalse(frame.isna().any().any())
        self.assertAlmostEqual(frame.iloc[0].sensor_1_trend,
                               (self.unit.iloc[30].sensor_1 - self.unit.iloc[0].sensor_1) / 30)

    def test_batch_and_future_data_invariance(self):
        batch = score_frame(self.test, self.artifacts)
        alone = score_frame(self.unit, self.artifacts)
        prefix = score_frame(self.unit.iloc[:70], self.artifacts)
        for subset in (alone, prefix):
            expected = batch.loc[subset.index]
            np.testing.assert_allclose(subset.anomaly_score, expected.anomaly_score, atol=1e-12)
            np.testing.assert_array_equal(subset.anomaly_detected, expected.anomaly_detected)
            np.testing.assert_array_equal(subset.predicted_event_type, expected.predicted_event_type)
        single = score_features(full_history_features(self.unit).tail(1), self.artifacts)
        self.assertAlmostEqual(single.anomaly_score.iloc[0], alone.anomaly_score.iloc[-1])
        self.assertGreater(single.anomaly_score.iloc[0], 0)

    def test_warning_is_separate_from_critical(self):
        model = self.artifacts["advanced"]["model"]
        probs = {"critical_failure_risk": 0.01, "degradation_warning": 0.95, "normal_operation": 0.04}
        ordered = np.array([[probs[name] for name in model.classes_]])
        with patch.object(model, "predict_proba", return_value=ordered):
            alert = latest_alert_for_unit(self.unit, self.artifacts)
        self.assertEqual(alert.critical_risk_probability, 0.01)
        self.assertEqual(alert.warning_probability, 0.95)
        self.assertEqual(alert.severity, "high")
        self.assertEqual(severity_from_event("critical_failure_risk", False), "critical")

    def test_threshold_used_in_alert(self):
        for threshold, detected in [(0.0, True), (1.0, False)]:
            artifacts = dict(self.artifacts, context=dict(self.artifacts["context"], threshold=threshold))
            self.assertEqual(latest_alert_for_unit(self.unit, artifacts).anomaly_detected, detected)

    def test_bad_histories_rejected_before_loading_models(self):
        rows = self.unit.to_dict("records")
        invalid = {
            "empty": [], "one": rows[:1], "short": rows[:MIN_HISTORY-1],
            "duplicate": rows + [rows[-1]], "gap": rows[:5] + rows[6:],
            "mixed": rows + [dict(rows[-1], unit_id=6)],
            "nonfinite": rows[:-1] + [dict(rows[-1], sensor_1="NaN")],
            "negative": rows[:-1] + [dict(rows[-1], cycle=-1)],
            "missing": rows[:-1] + [{"cycle": 10}],
        }
        with patch("src.inference.load_artifacts") as load:
            for name, payload in invalid.items():
                with self.subTest(name=name):
                    self.assertEqual(self.client.post("/predict", json=payload).status_code, 422)
            load.assert_not_called()

    def test_api_latest_complete_window(self):
        expected = score_frame(self.unit, self.artifacts).iloc[-1]
        rows = self.unit.tail(MIN_HISTORY).iloc[::-1].to_dict("records")
        with patch("src.inference.load_artifacts", return_value=self.artifacts):
            response = self.client.post("/predict", json=rows)
        self.assertEqual(response.status_code, 200)
        alert = response.json()
        self.assertEqual(alert["cycle"], expected.cycle)
        self.assertAlmostEqual(alert["anomaly_score"], expected.anomaly_score)
        self.assertEqual(alert["anomaly_detected"], expected.anomaly_detected)
        self.assertAlmostEqual(alert["warning_probability"], expected.warning_probability)
        self.assertNotIn("probability_failure", alert)

    def test_target_boundaries(self):
        df = add_targets(pd.DataFrame({"rul": [0, 30, 31, 60, 61]}))
        self.assertEqual(df.event_type.tolist(), ["critical_failure_risk"] * 2
                         + ["degradation_warning"] * 2 + ["normal_operation"])
