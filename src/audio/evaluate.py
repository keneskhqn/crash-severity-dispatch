"""Evaluate extract_facts on tests/fixtures/transcripts.jsonl and log to MLflow."""
import json
from pathlib import Path

from src.audio.extract import extract_facts
from src.schema import CALLER_FIELDS, RED_FLAGS

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "transcripts.jsonl"


def load(path=FIXTURE):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def evaluate(rows=None):
    rows = rows or load()
    field_ok = {f: 0 for f in CALLER_FIELDS}
    tp = {f: 0 for f in RED_FLAGS}; fp = dict(tp); fn = dict(tp)
    errors = []
    for r in rows:
        out = extract_facts(r["transcript"])
        for f in CALLER_FIELDS:  # missing key == "unknown"
            exp = r["caller_facts"].get(f, "unknown")
            got = out["caller_facts"].get(f, "unknown")
            field_ok[f] += exp == got
            if exp != got:
                errors.append((r["id"], f, exp, got, r["transcript"]))
        exp_f, got_f = set(r["red_flags"]), set(out["red_flags"])
        for f in RED_FLAGS:
            tp[f] += f in exp_f and f in got_f
            fp[f] += f not in exp_f and f in got_f
            fn[f] += f in exp_f and f not in got_f
            if (f in exp_f) != (f in got_f):
                errors.append((r["id"], f, f in exp_f, f in got_f, r["transcript"]))
    n = len(rows)
    T, P, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    metrics = {f"acc_{f}": field_ok[f] / n for f in CALLER_FIELDS}
    metrics["acc_mean"] = sum(field_ok.values()) / (n * len(CALLER_FIELDS))
    metrics["flag_recall"] = T / (T + N) if T + N else 1.0
    metrics["flag_precision"] = T / (T + P) if T + P else 1.0
    return metrics, errors, n


if __name__ == "__main__":
    metrics, errors, n = evaluate()
    print(f"{n} transcripts")
    for k, v in metrics.items():
        print(f"{k:28s} {v:.3f}")
    print("\nErrors:")
    for e in errors:
        print(" ", e)
    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("fact-extraction")
        with mlflow.start_run(run_name="rules_v1"):
            mlflow.log_param("n_transcripts", n)
            mlflow.log_metrics(metrics)
        print("\nlogged to MLflow")
    except Exception as ex:  # MLflow is optional for a quick check
        print("\nMLflow skipped:", ex)
