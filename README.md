# Turbofan sensor anomaly detection

This theoretical Python study asks whether rolling statistics and spectral energy can help identify unusual sensor readings as a simulated turbofan engine approaches the end of its useful life. The example uses synthetic data. It has no field validation, and its example actions are for demonstration only.

## Quick start

Run these commands from the repository root in a Python 3.12 environment.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.evaluate --synthetic
python -m unittest discover -v
python -m src.inference
```

On Windows, activate the environment with `.venv\Scripts\activate`. Eight regression tests use small models trained in memory. Two additional tests run when trained artifacts are available. They compare saved predictions, full batches, individual engines and API responses. The evaluation command creates local data and model files and refreshes the example [metrics](outputs/metrics/metrics.json) and [figures](outputs/figures).

To run the interactive demo after training, use separate terminals in the same environment.

```bash
python -m streamlit run app/dashboard.py
python -m uvicorn app.main:app --reload
```

The dashboard lets you inspect a simulated engine's sensor history and anomaly scores. The API exposes [interactive documentation](http://127.0.0.1:8000/docs), a [health check](http://127.0.0.1:8000/health) and a [sample alert](http://127.0.0.1:8000/sample-alert).

## What changed in the scoring update

- **Stable scores.** Evaluation, the dashboard and the API use the same negated Isolation Forest score. A reading's score no longer depends on percentiles from other engines or future observations. Larger scores indicate more unusual readings. The score is not a probability.
- **Separate event probabilities.** The API replaces `probability_failure` with `critical_risk_probability` and `warning_probability`. These are model estimates for two distinct remaining-life ranges. They are not calibrated field failure rates.
- **Consistent history.** Each prediction requires 31 consecutive readings from one engine. A window of 30 first differences requires 31 samples. Training and evaluation omit each engine's first 30 cycles.
- **Model compatibility.** Run `python -m src.evaluate --synthetic` after upgrading. The previous model files used a different score scale and threshold.

## Experiment

The default demo generates 90 synthetic engines with 21 sensor channels and three operating settings. Engines are split into 58 training, 13 validation and 19 test units. No engine appears in multiple splits. For an optional second simulation dataset, place NASA C-MAPSS `train_FD001.txt` in `data/raw/` and run `python -m src.evaluate`. Without that file the loader uses synthetic data. Check `dataset_source` in the metrics before comparing runs.

Each feature vector contains current settings and sensor values, changes, rolling means and standard deviations, mean differences, and a spectral energy feature for each of the first five channels. The spectral feature sums squared non-DC real FFT magnitudes of the centered window and divides by the window length. Remaining life, cycle number, engine ID and labels are excluded from model inputs.

An Isolation Forest scores each window. The anomaly label is a proxy for the final 30 cycles of remaining life, including zero. The validation split sets the threshold that maximizes F1. The same threshold determines `anomaly_detected` on the test split and at inference time.

A histogram gradient boosting classifier estimates three mutually exclusive events.

| Event | Remaining life | Demo severity |
| --- | --- | --- |
| Normal operation | More than 60 cycles | Low, or medium if the anomaly threshold is reached |
| Degradation warning | 31 to 60 cycles | High |
| Critical risk | 0 to 30 cycles | Critical |

The alert lists the largest standardized deviations from training medians. These are descriptive clues, not causal explanations. The separate random forest produces global feature importances for the anomaly proxy.

## Synthetic benchmark

The checked-in run used Python 3.12, NumPy 2.5.5, pandas 3.1.2 and scikit-learn 1.10.0. It scored 3,106 held-out windows after excluding incomplete histories. The earlier benchmark included those windows, so its scores are not directly comparable.

| Measure | Test result |
| --- | ---: |
| Anomaly ROC-AUC | 0.9415 |
| Anomaly F1 | 0.7398 |
| Precision | 0.7726 |
| Recall | 0.7097 |
| False positive rate | 0.0489 |
| Event classification macro F1 | 0.8230 |

The model detected 52.8% of degradation warnings. That class remains harder to recognize than normal operation or critical risk. The benchmark measures agreement with simulated remaining-life labels, not performance on live equipment or sonar data.

## Scoring a history

Send a JSON array to `POST /predict`. Each reading needs a positive integer `unit_id`, a positive integer `cycle` and numeric fields `sensor_1` through `sensor_21`. The three optional operating settings default to zero. The API sorts by cycle and scores the latest complete window. Short histories, mixed units, repeated or missing cycles and nonfinite measurements return HTTP 422.

With the API running, this example scores the first 31 readings from one held-out engine.

```python
import httpx
import pandas as pd
from src.config import MIN_HISTORY, NASA_COLUMNS

data = pd.read_csv("data/processed/test.csv")
engine = data[data.unit_id == data.unit_id.iloc[0]].sort_values("cycle")
readings = engine[NASA_COLUMNS].head(MIN_HISTORY).to_dict("records")
response = httpx.post("http://127.0.0.1:8000/predict", json=readings)
response.raise_for_status()
print(response.json())
```
