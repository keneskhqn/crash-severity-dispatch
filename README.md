# Early Road Crash Severity Prediction for Emergency Ambulance Dispatch Prioritisation

An end-to-end ML system that estimates, within seconds of an emergency call about a road crash,
the probability that someone was killed or seriously injured (KSI) and the probability that someone
died. Input: call audio (English), location and time. Output: calibrated KSI probability, priority level
(Low / Medium / High), a critical flag for the calls with the highest death risk and the top-3 factors
behind the prediction.

Data: [UK Road Safety Data (STATS19)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
Open Government Licence.

## Team

| Student | Role | Responsible for |
| --- | --- | --- |
| Keneskhan Alkhaidar | Data and severity model | data pipeline, features, road lookup, models (KSI and death risk), calibration, priority bands, experiments |
| Sagynbek Alinur | Backend and integration | FastAPI service, Docker, demo page, API tests |
| Jaitabar Aktumar | Audio and NLP | Whisper speech-to-text, fact extraction from the transcript, test calls |

## How it works

![System architecture](reports/figures/architecture.png)

```
call audio ──► Whisper ──► fact extraction ──► caller facts (vehicles, motorcycle, pedestrian, ...)
                                            ├──► optional facts (people hurt, left the road, ...)
                                            └──► red flags (unconscious, not breathing, trapped, ...)
location   ──► road lookup (nearest past collisions) ──► road type, speed limit, urban/rural, junction
time       ──► hour, weekday, month, darkness (sunrise/sunset), weather
                                   │
                                   ▼
   CatBoost (KSI) ──► isotonic calibration ──► P(KSI) ──► priority band + top-3 reasons ─┐
   CatBoost (death) ─────────────────────────► P(death) ──► critical flag ────────────────┼──► final priority
   red flags ─────────────────────────────────────────────────────────────────────────────┘
```

- **Priority bands** (set on validation 2024): High = the 20% of calls with the highest risk,
  Medium = the next 35%, Low = the remaining 45%.
- **Critical flag** (set on validation 2024): the 10% of calls with the highest death risk. A critical call
  is raised to High.
- **Red flags** from the caller (unconscious, not breathing, not moving, bleeding, trapped, fire) set the call to
  High and critical. STATS19 has no data on the state of the people hurt, so these are rules, not model features.
- **Escalate only:** the system can raise a call above the priority given by the dispatch protocol,
  never lower it. The dispatcher always makes the final decision.
- **Optional facts** (models v2): number of people hurt, a vehicle left the road, someone hurt in a car, an elderly
  person hurt. Nobody has to ask: a caller in panic skips them and the models work as before, a calm witness makes
  the estimate more accurate.
- Every call is scored on the CRASH injury-recording scale, and the police force is never shown as a reason.

## Results

### Models v2, used by the service

Test year 2025 (`notebooks/11_v2_service.ipynb`, `reports/final_test_v2_2025.json`). v2 = v1 + the four optional facts.
This is the **second** use of 2025: v1 was tested on it first. v2 was designed and chosen on validation 2024.

| Call | KSI ROC-AUC, v1 → v2 | Death ROC-AUC, v1 → v2 | Deaths in High, v1 → v2 |
| --- | --- | --- | --- |
| Panic: 70% of basic facts unknown, no optional facts | 0.631 → 0.630 | 0.748 → 0.746 | 49.2% → 46.9% |
| Basic facts known, no optional facts | 0.678 → 0.677 | 0.798 → 0.797 | 65.4% → 64.6% |
| Partial: 30% basic and 50% optional unknown, 10% of optional answers wrong | 0.657 → 0.669 | 0.780 → 0.793 | 59.4% → 63.1% |
| Calm witness: everything known | 0.678 → **0.703** | 0.798 → **0.842** | 65.4% → **74.5%** |

High holds 19–27% of calls in all rows. In an everyday mix of answers Low receives 20.8% of the KSI collisions (21.7% in v1). The Low
band was set to 45% after a first run with 50% sent 25.6% of them there on 2025; the threshold itself comes from 2024. The shares of unknown and wrong answers are
assumptions: there are no data on real callers, and the facts themselves come from the police record.

### Models v1

Test year 2025 (101,507 collisions, 26.2% KSI), not used for training, tuning or calibration
(`notebooks/07_final_test.ipynb`, `reports/final_test_2025.json`):

| Model | PR-AUC | ROC-AUC | Calls flagged to catch as many KSI as the rule |
| --- | --- | --- | --- |
| Prior (no ranking) | 0.262 | 0.500 | 100% |
| Rule: motorcycle, pedestrian or speed limit ≥ 60 mph | 0.302 | 0.582 | 48.8% |
| Logistic Regression | 0.417 | 0.665 | 43.5% |
| Random Forest | 0.432 | 0.676 | 43.1% |
| CatBoost, police-recorded road features | 0.440 | 0.682 | 42.1% |
| **CatBoost, road features from the lookup (v1)** | **0.425** | **0.677** | **45.0%** |

The first five use the road as recorded by the police after the crash; the service only has the location at call
time. Priority bands of v1 on 2025 (20/30/50 target), with the thresholds fixed on 2024:

| Band | Share of calls | KSI share in band | Share of all KSI | Lift |
| --- | --- | --- | --- | --- |
| High | 25.1% | 43.5% | 41.5% | 1.66× |
| Medium | 38.1% | 26.1% | 37.8% | 0.99× |
| Low | 36.9% | 14.7% | 20.6% | 0.56× |

Mean predicted probability 26.4% against 26.2% observed (Brier 0.178). With 30% of the caller facts unknown,
PR-AUC is 0.403. Details of the first vehicle from the police report raise validation ROC-AUC from 0.694 to 0.718
(Experiment 1), so severity is only moderately predictable from what is known at call time.

**Death-risk model** (`notebooks/08_fatal_model.ipynb`, `reports/fatal_test_2025.json`). Death (1.43% of
collisions in 2025) is recorded the same way by every police force, unlike "serious injury", and it is
easier to predict from a call:

| Who will die? Test 2025 | PR-AUC | ROC-AUC | Deaths among the 10% riskiest calls |
| --- | --- | --- | --- |
| Prior (no ranking) | 0.014 | 0.500 | 10% |
| Rule: motorcycle, pedestrian or speed limit ≥ 60 mph | 0.020 | 0.634 | (flags 48.6% of calls, catches 74.9%) |
| Logistic Regression | 0.065 | 0.780 | 40.2% |
| KSI model (p_ksi) | 0.055 | 0.746 | 37.2% |
| **CatBoost death-risk model** | **0.083** | **0.798** | **42.3%** |

The critical flag (p_fatal ≥ 0.0357) marks 10.4% of 2025 calls; 5.9% of them end in a death (4.1× average).
78% of them are already High; raising the rest makes High 27.4% of calls instead of 25.1%, and High then
holds 65.4% of all deaths instead of 59.5%.

## Repository structure

```
data/            raw/ processed/ audio/                    (not tracked by git)
notebooks/       01 EDA · 02 baselines · 03 CatBoost · 04 calibration and priority bands
                 05 road lookup (Experiment 2) · 06 at call vs full report (Experiment 1)
                 07 final test on 2025 · 08 death-risk model and critical flag
                 09 fact extraction from the call text · 10 models v2 with optional facts
                 11 v2 calibration and test 2025
models/          trained models, calibration and the road lookup table used by the service
reports/figures/ figures for the report
docs/            architecture figure
src/
  config.py      paths, years, random seed
  schema.py      data contract shared by all roles
  tracking.py    MLflow setup
  data/          download, three tables joined into one row per collision (make_dataset.py)
  features/      cleaning, year split, hiding caller facts, road lookup, call-time features
                 (time, darkness), witness facts (Experiment 1), optional facts
                 (extra_facts.py)
  models/        baselines, metrics, escalation rules (rules.py), prediction interface for the API (predict.py)
  audio/         Whisper, fact extraction by keywords with negation handling, test calls
  api/           FastAPI service (main.py), demo page (static/index.html), link to the audio part (audio_bridge.py)
tests/           year split, leakage, cleaning, road lookup, call features, rules, prediction, API
```

## Setup

Tested with Python 3.14.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Run the service

The trained models are in the repository, so no data download is needed. With Docker:

```bash
docker compose up --build
```

or without it, after the setup above:

```bash
uvicorn src.api.main:app
```

Open `http://localhost:8000` for the demo page or `http://localhost:8000/docs` for the API. The models are loaded
at startup (up to 30 seconds); the service answers only after that.

The demo page keeps a list of open calls, the most urgent first (critical, High, Medium, Low; at the same level the
longest wait first). The list lives only in the browser tab. The system ranks the calls; it does not choose an ambulance.

| Endpoint | Input | Output |
| --- | --- | --- |
| `POST /predict` | location, time, caller facts, red flags | prediction |
| `POST /predict/text` | the same + `transcript` | transcript, extracted facts, prediction |
| `POST /predict/audio` | form with an `audio` file + location, time | transcript, extracted facts, prediction |
| `GET /model/info` | | model versions, thresholds, metrics |
| `GET /health` | | `ready`, and whether the audio part is connected |

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"latitude": 53.7956, "longitude": -2.6806, "time": "2026-12-12T02:15",
       "caller_facts": {"n_vehicles": "1", "has_motorcycle": "yes"}, "red_flags": ["trapped"]}'
```

Wrong input (a place outside Great Britain, an unknown value) returns 422 with the reason. Caller facts set by the
dispatcher replace the extracted ones; red flags from both are combined.

To run the tests inside the container: `docker build --target test -t crash-test . && docker run --rm crash-test`.

## Reproduce

1. Data (about 255 MB):

   ```bash
   python -m src.data.download        # 3 STATS19 CSV files (collision, vehicle, casualty) into data/raw/
   python -m src.data.make_dataset    # one row per collision -> data/processed/collisions.parquet
   ```

   The Data Guide (Excel file that decodes the numeric codes) is only needed to read the codes; download it
   manually from the gov.uk page above into `data/raw/`.

2. Notebooks, from the `notebooks/` folder, in this order:

   **01 → 02 → 03 → 05 → 04 → 06 → 07 → 08 → 10 → 11**

   04 needs the lookup-trained model from 05; 07 uses the frozen models and runs the final test; 08 trains the
   death-risk model and tests it on 2025. 10 trains the v2 models, 11 calibrates and tests them. 03, 05, 08 and 10 train models and overwrite the files in `models/`
   (03 takes about 30 minutes because of the Optuna search). 09 scores the fact extraction rules; it needs no data
   or models and can be run at any time.

3. Tests and experiment runs:

   ```bash
   pytest
   mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

## Models

| File | What it is | Made by |
| --- | --- | --- |
| `catboost_lookup_v2.cbm` / `.json` | **KSI model used by the service** (24 features) | 10, 11 |
| `catboost_lookup_v2_calibration.json` | its calibration curve and priority-band thresholds | 11 |
| `catboost_fatal_v2.cbm` / `.json` | **death-risk model used by the service** and the critical threshold | 10, 11 |
| `catboost_lookup_v1.cbm` / `.json` | KSI model v1: CatBoost trained with road features from the lookup | 05 |
| `catboost_lookup_v1_calibration.json` | isotonic calibration curve and priority-band thresholds | 04 |
| `road_lookup.parquet` | coordinates and road features of all 2021–2025 collisions, searched at call time | 05 |
| `catboost_fatal_v1.cbm` / `.json` | death-risk model v1 | 08 |
| `catboost_v1.cbm` / `.json` | CatBoost trained with police-recorded road features; its settings are reused in 05, 06 and 08 | 03 |

The `.json` files hold the features, settings, validation metrics and the MLflow run ID, which the API returns
as `model_version` (KSI model) and `fatal_model_version` (death-risk model).

## Using the model (for the API)

```python
from src.models.predict import predict_call

predict_call(latitude=53.7956, longitude=-2.6806, time="2026-12-12T02:15",
             caller_facts={"n_vehicles": "1", "has_motorcycle": "yes", "left_carriageway": "yes"},
             weather_conditions=None, road_surface_conditions=None, red_flags=["trapped"])
```

```json
{
  "p_ksi": 0.6296,
  "p_fatal": 0.1924,
  "priority": "High",
  "critical": true,
  "red_flags": ["trapped"],
  "escalated_by": null,
  "top3": [
    {"feature": "has_motorcycle", "value": "yes", "effect": "+", "shap": 0.7435},
    {"feature": "n_vehicles", "value": "1", "effect": "+", "shap": 0.2673},
    {"feature": "hour", "value": 2, "effect": "+", "shap": 0.2018}
  ],
  "model_version": "3311708186d54080a160cffee7c0ee7e",
  "fatal_model_version": "c872baa8f685450b990c95005e00404a",
  "road": {"road_type": 3, "speed_limit": 70, "first_road_class": 1, "urban_or_rural_area": 2,
           "junction_detail": 0, "police_force": 4, "lookup_distance_m": 89.8},
  "features": {"...": "all 24 model features, as used for this call"}
}
```

- `time` without a timezone is taken as UK local time.
- Caller facts that are missing become `"unknown"`; allowed values are in `src/schema.py`.
- The optional facts (`OPTIONAL_FIELDS`) go into the same `caller_facts`. Facts nobody mentioned are never shown as reasons.
- Missing weather and road surface become the most common values (fine, dry).
- `priority` is the final priority. `escalated_by` is `"critical"` or `"red_flags"` when that raised the call
  above its KSI band, otherwise `null` (here the call was High already). The top-3 reasons explain `p_ksi`.
- Red flag names are in `src/schema.py` (`RED_FLAGS`); an unknown name is an error.
- `model_info()` returns the model version, features, thresholds and validation metrics (for `/model/info`).

## Data contract

`src/schema.py` defines the caller-reported fields, their allowed values and the red flag names. The fact
extraction, the severity models and the API all use this file, so field names must not be changed without agreeing as a team.


### Audio and fact extraction

Rule-based `extract_facts` (keywords, number words, negation) reads the caller facts, the optional facts and the
red flags from the text of the call. Only what the caller said is returned; the rest stays "unknown".

| Calls (invented examples) | Facts found | Wrong facts | Red flags found | False red flags |
|---|---|---|---|---|
| 50 calls used to develop the rules | 81 of 81 | 0 | 33 of 33 | 0 |
| 40 new calls, first rules | 54 of 97 | 3 | 11 of 21 | 1 |
| **40 new calls, current rules** | **77 of 97** | **0** | **19 of 21** | **0** |

The 40 new calls were written with an AI assistant before the rules were changed and scored once after that. The two missed red flags
were fixed afterwards, so the last row is the result before that fix. The first rules did not read the optional
facts at all. None of them are real emergency calls, so real calls will probably be harder.

Whisper small on 8 own recordings: mean WER 0.106, facts from audio match typed text in 7 of 8 calls.

Run: `python -m src.audio.evaluate` and `python -m src.audio.evaluate_audio` (MLflow: fact-extraction, audio-pipeline).
