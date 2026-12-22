"""Whisper WER and "facts from audio == facts from typed text" on test_calls/.

File names: call_<id>_<anything>.<wav|mp3|m4a|...>  where <id> is the id in transcripts.jsonl.
Run:  python -m src.audio.evaluate_audio
"""
import re
import sys
from pathlib import Path

import jiwer

from src.audio.evaluate import load
from src.audio.extract import extract_facts

ROOT = Path(__file__).resolve().parents[2]
CALLS = ROOT / "test_calls"
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".mp4"}


def norm(text):
    """Lower-case, no punctuation: WER should measure words, not commas."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()


def run(transcribe_fn=None):
    if transcribe_fn is None:
        from src.audio.transcribe import transcribe as transcribe_fn
    refs = {r["id"]: r for r in load()}
    rows = []
    for path in sorted(CALLS.iterdir()):
        m = re.match(r"call_(\d+)", path.stem)
        if path.suffix.lower() not in AUDIO_EXT or not m or int(m.group(1)) not in refs:
            continue
        ref = refs[int(m.group(1))]
        hyp = transcribe_fn(str(path))
        wer = jiwer.wer(norm(ref["transcript"]), norm(hyp))
        typed = extract_facts(ref["transcript"])
        heard = extract_facts(hyp)
        same = (typed["caller_facts"] == heard["caller_facts"]
                and sorted(typed["red_flags"]) == sorted(heard["red_flags"]))
        rows.append({"file": path.name, "wer": wer, "same": same, "hyp": hyp,
                     "typed": typed["caller_facts"], "heard": heard["caller_facts"],
                     "typed_flags": typed["red_flags"], "heard_flags": heard["red_flags"]})
    return rows


def main():
    rows = run()
    if not rows:
        print("No audio files found in test_calls/ (names like call_03_clear.wav)")
        sys.exit(1)
    for r in rows:
        print(f"{r['file']:24s} WER={r['wer']:.3f}  facts_match={r['same']}")
        print(f"   heard: {r['hyp']}")
        if not r["same"]:
            print(f"   typed facts={r['typed']} flags={r['typed_flags']}")
            print(f"   audio facts={r['heard']} flags={r['heard_flags']}")
    mean_wer = sum(r["wer"] for r in rows) / len(rows)
    match = sum(r["same"] for r in rows) / len(rows)
    print(f"\n{len(rows)} files | mean WER {mean_wer:.3f} | facts match typed text {match:.2%}")
    try:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("audio-pipeline")
        with mlflow.start_run(run_name="whisper_small"):
            mlflow.log_params({"whisper_model": "small", "n_files": len(rows)})
            mlflow.log_metrics({"mean_wer": mean_wer, "facts_match_rate": match})
        print("logged to MLflow")
    except Exception as ex:
        print("MLflow skipped:", ex)


if __name__ == "__main__":
    main()
