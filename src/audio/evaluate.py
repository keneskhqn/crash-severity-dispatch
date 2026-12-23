"""Evaluate extract_facts and log to MLflow. Two sets of invented calls in tests/fixtures/:

- transcripts.jsonl: 50 calls the rules were developed on, so a perfect score is expected;
- transcripts_check.jsonl: 40 calls in everyday wording, written before the rules were changed (v2) and
  first scored after that. Also has the optional facts of models v2.
"""
import json
from pathlib import Path

from src.audio.extract import extract_facts
from src.schema import ALL_CALLER_FIELDS, CALLER_FIELDS, RED_FLAGS

FIXTURE = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "transcripts.jsonl"
CHECK_FIXTURE = FIXTURE.with_name("transcripts_check.jsonl")


def load(path=FIXTURE):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def evaluate(rows=None, fields=tuple(CALLER_FIELDS)):
    """fields: the caller facts that are labelled in these rows."""
    rows = rows or load()
    field_ok = {f: 0 for f in fields}
    said = found = wrong = 0  # facts the caller said, found correctly, found but wrong
    tp = {f: 0 for f in RED_FLAGS}; fp = dict(tp); fn = dict(tp)
    errors = []
    for r in rows:
        out = extract_facts(r["transcript"])
        for f in fields:  # missing key == "unknown"
            exp = r["caller_facts"].get(f, "unknown")
            got = out["caller_facts"].get(f, "unknown")
            field_ok[f] += exp == got
            said += exp != "unknown"
            found += exp == got != "unknown"
            wrong += got not in ("unknown", exp)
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
    metrics = {f"acc_{f}": field_ok[f] / n for f in fields}
    metrics["acc_mean"] = sum(field_ok.values()) / (n * len(fields))
    metrics["facts_found"] = found / said  # stricter than accuracy, where "unknown" == "unknown" also counts
    metrics["facts_wrong"] = wrong
    metrics["flag_recall"] = T / (T + N) if T + N else 1.0
    metrics["flag_precision"] = T / (T + P) if T + P else 1.0
    return metrics, errors, n


if __name__ == "__main__":
    for name, path, fields in (("development", FIXTURE, CALLER_FIELDS), ("check", CHECK_FIXTURE, ALL_CALLER_FIELDS)):
        metrics, errors, n = evaluate(load(path), tuple(fields))
        print(f"\n{name}: {n} transcripts")
        for k, v in metrics.items():
            print(f"{k:28s} {v:.3f}")
        print("Errors:")
        for e in errors:
            print(" ", e)
        try:
            import mlflow
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("fact-extraction")
            with mlflow.start_run(run_name=f"rules_v2_{name}"):
                mlflow.log_param("n_transcripts", n)
                mlflow.log_metrics(metrics)
            print("logged to MLflow")
        except Exception as ex:  # MLflow is optional for a quick check
            print("MLflow skipped:", ex)
