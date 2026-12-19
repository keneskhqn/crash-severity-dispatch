"""MLflow setup. Import and call `setup()` at the start of every training script or notebook."""
import mlflow

from src.config import ROOT

EXPERIMENTS = ("ksi-severity", "fatal-risk", "fact-extraction", "audio-pipeline")


def setup(experiment: str = "ksi-severity") -> None:
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{experiment}'. Use one of {EXPERIMENTS}.")
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}")
    mlflow.set_experiment(experiment)
