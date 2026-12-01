# Early Road Crash Severity Prediction for Emergency Ambulance Dispatch Prioritisation

An end-to-end ML system that estimates, within seconds of an emergency call about a road crash,
the probability that someone was killed or seriously injured (KSI). Input: call audio (English),
location and time. Output: calibrated KSI probability, priority level (Low / Medium / High) and
the top-3 factors behind the prediction.

Data: [UK Road Safety Data (STATS19)](https://www.gov.uk/government/statistical-data-sets/road-safety-open-data),
Open Government Licence.

## Team

| Student | Role |
| --- | --- |
| Keneskhan Alkhaidar | Data and severity model |
| Sagynbek Alinur | TBD |
| Jaitabar Aktumar | TBD |

## Repository structure

```
data/            raw/ processed/ audio/     (not tracked by git)
notebooks/       EDA, baselines, experiments
reports/         figures and metrics for the report
src/
  config.py      paths, years, random seed
  schema.py      data contract shared by all roles
  tracking.py    MLflow setup
  data/          download, decoding, aggregation, splits
  features/      at-call / full-report features, road lookup, light, weather
  models/        severity model, calibration, thresholds, fact extractor
  audio/         Whisper, synthetic calls, TTS, noise
  api/           FastAPI service
tests/           leakage test, API tests
```

## Setup

Python 3.11 or 3.12 is recommended (some ML libraries may not ship wheels for newer versions yet).

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

## Reproduce

```bash
python -m src.data.download      # download STATS19 CSV files into data/raw/
pytest                           # run tests, including the leakage test
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse experiment runs
```

## Data contract

`src/schema.py` defines the caller-reported fields and their allowed values. The severity model,
the fact extractor and the API all use this file, so field names must not be changed without
agreeing as a team.
