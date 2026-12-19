# Early Road Crash Severity Prediction for Emergency Ambulance Dispatch Prioritisation

An end-to-end ML system that estimates, within seconds of an emergency call about a road crash,
the probability that someone was killed or seriously injured (KSI). Input: call audio (English),
location and time. Output: calibrated KSI probability, priority level (Low / Medium / High) and
the top-3 factors behind the prediction.

Data: [UK Road Safety Data (STATS19)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
Open Government Licence.

## Team

| Student | Role | Responsible for |
| --- | --- | --- |
| Keneskhan Alkhaidar | Data and severity model | data pipeline, features, road lookup, models, calibration, priority bands, experiments |
| Sagynbek Alinur | Backend and integration | FastAPI service, Docker, demo page, API tests |
| Jaitabar Aktumar | Audio and NLP | Whisper speech-to-text, fact extraction from the transcript, test calls |

## How it works

```
call audio ──► Whisper ──► fact extraction ──► caller facts (vehicles, motorcycle, pedestrian, ...)
location   ──► road lookup (nearest past collisions) ──► road type, speed limit, urban/rural, junction
time       ──► hour, weekday, month, darkness (sunrise/sunset), weather
                                   │
                                   ▼
             CatBoost ──► isotonic calibration ──► P(KSI) ──► priority band + top-3 reasons
```

- **Priority bands** (set on validation 2024): High = the 20% of calls with the highest risk,
  Medium = the next 30%, Low = the remaining 50%.
- **Escalate only:** the model can raise a call above the priority given by the dispatch protocol,
  never lower it. The dispatcher always makes the final decision.
- Every call is scored on the CRASH injury-recording scale, and the police force is never shown as a reason.

## Results

Test year 2025 (101,507 collisions, 26.2% KSI), never used for training, tuning or calibration
(`notebooks/07_final_test.ipynb`, `reports/final_test_2025.json`):

| Model | PR-AUC | ROC-AUC | Calls flagged to catch as many KSI as the rule |
| --- | --- | --- | --- |
| Prior (no ranking) | 0.262 | 0.500 | 100% |
| Rule: motorcycle, pedestrian or speed limit ≥ 60 mph | 0.302 | 0.582 | 48.8% |
| Logistic Regression | 0.417 | 0.665 | 43.5% |
| Random Forest | 0.432 | 0.676 | 43.1% |
| CatBoost, police-recorded road features | 0.440 | 0.682 | 42.1% |
| **CatBoost, road features from the lookup (service)** | **0.425** | **0.677** | **45.0%** |

The first five use the road as recorded by the police after the crash; the service only has the location at call
time. Priority bands of the service on 2025, with the thresholds fixed on 2024:

| Band | Share of calls | KSI share in band | Share of all KSI | Lift |
| --- | --- | --- | --- | --- |
| High | 25.1% | 43.5% | 41.5% | 1.66× |
| Medium | 38.1% | 26.1% | 37.8% | 0.99× |
| Low | 36.9% | 14.7% | 20.6% | 0.56× |

Mean predicted probability 26.4% against 26.2% observed (Brier 0.178). With 30% of the caller facts unknown,
PR-AUC is 0.403. Even the full police report only raises validation ROC-AUC from 0.694 to 0.718
(Experiment 1), so severity is only moderately predictable from what is known at call time.

## Repository structure

```
data/            raw/ processed/ audio/                    (not tracked by git)
notebooks/       01 EDA · 02 baselines · 03 CatBoost · 04 calibration and priority bands
                 05 road lookup (Experiment 2) · 06 at call vs full report (Experiment 1)
                 07 final test on 2025
models/          trained models, calibration and the road lookup table used by the service
reports/figures/ figures for the report
docs/            architecture figure
src/
  config.py      paths, years, random seed
  schema.py      data contract shared by all roles
  tracking.py    MLflow setup
  data/          download, three tables joined into one row per collision (make_dataset.py)
  features/      cleaning, year split, hiding caller facts, road lookup, call-time features
                 (time, darkness), witness facts (Experiment 1), weather from Open-Meteo (planned)
  models/        baselines, metrics, prediction interface for the API (predict.py)
  audio/         Whisper, fact extraction by keywords with negation handling, test calls (planned)
  api/           FastAPI service and demo page (planned)
tests/           year split, leakage, cleaning, road lookup, call features, prediction; API tests (planned)
```

## Setup

Tested with Python 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Reproduce

1. Data (about 255 MB):

   ```bash
   python -m src.data.download        # 3 STATS19 CSV files (collision, vehicle, casualty) into data/raw/
   python -m src.data.make_dataset    # one row per collision -> data/processed/collisions.parquet
   ```

   The Data Guide (Excel file that decodes the numeric codes) is only needed to read the codes; download it
   manually from the gov.uk page above into `data/raw/`.

2. Notebooks, from the `notebooks/` folder, in this order:

   **01 → 02 → 03 → 05 → 04 → 06 → 07**

   04 needs the lookup-trained model from 05; 07 uses the frozen models and runs the final test. 03 and 05 train the models and overwrite the files in `models/`
   (03 takes about 30 minutes because of the Optuna search).

3. Tests and experiment runs:

   ```bash
   pytest
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

## Models

| File | What it is | Made by |
| --- | --- | --- |
| `catboost_lookup_v1.cbm` / `.json` | **model used by the service**: CatBoost trained with road features from the lookup | 05 |
| `catboost_lookup_v1_calibration.json` | isotonic calibration curve and priority-band thresholds | 04 |
| `road_lookup.parquet` | coordinates and road features of all 2021–2025 collisions, searched at call time | 05 |
| `catboost_v1.cbm` / `.json` | CatBoost trained with police-recorded road features; its settings are reused in 05 and 06 | 03 |

The `.json` files hold the features, settings, validation metrics and the MLflow run ID, which the API returns
as `model_version`.

## Using the model (for the API)

```python
from src.models.predict import predict_call

predict_call(latitude=53.7956, longitude=-2.6806, time="2026-12-12T02:15",
             caller_facts={"n_vehicles": "1", "has_motorcycle": "yes"},
             weather_conditions=None, road_surface_conditions=None)
```

```json
{
  "p_ksi": 0.6071,
  "priority": "High",
  "top3": [
    {"feature": "has_motorcycle", "value": "yes", "effect": "+", "shap": 0.6866},
    {"feature": "n_vehicles", "value": "1", "effect": "+", "shap": 0.3135},
    {"feature": "hour", "value": 2, "effect": "+", "shap": 0.1952}
  ],
  "model_version": "6eac564a3ba04d528137661da729d703",
  "road": {"road_type": 3, "speed_limit": 70, "first_road_class": 1, "urban_or_rural_area": 2,
           "junction_detail": 0, "police_force": 4, "lookup_distance_m": 89.8},
  "features": {"...": "all 20 model features, as used for this call"}
}
```

- `time` without a timezone is taken as UK local time.
- Caller facts that are missing become `"unknown"`; allowed values are in `src/schema.py`.
- Missing weather and road surface become the most common values (fine, dry).
- `model_info()` returns the model version, features, thresholds and validation metrics (for `/model/info`).

## Data contract

`src/schema.py` defines the caller-reported fields and their allowed values. The fact extraction, the severity
model and the API all use this file, so field names must not be changed without agreeing as a team.
