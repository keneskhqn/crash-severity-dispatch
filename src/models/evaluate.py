"""One set of metrics for every model, so results are comparable.

p = predicted probability of KSI (or any score where higher = more severe).
"""
import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

TARGET_RECALL = 0.85 


def high_threshold_for_recall(y, p, recall: float = TARGET_RECALL) -> float:
    """Largest threshold t such that flagging p >= t as High catches at least `recall` of KSI."""
    ksi_scores = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    k = int(np.ceil(recall * len(ksi_scores)))
    return float(ksi_scores[k - 1])


def high_band(y, high) -> dict:
    """Recall of KSI inside the High band and the share of all calls flagged High."""
    y, high = np.asarray(y), np.asarray(high, dtype=bool)
    return {"recall_high": float(high[y == 1].mean()), "share_high": float(high.mean())}


def evaluate(y, p, probabilities: bool = True) -> dict:
    """PR-AUC, ROC-AUC, and for real probabilities also Brier and the share of calls that must be
    flagged High to reach TARGET_RECALL. A yes/no score (a rule) cannot be moved to a chosen recall,
    so it gets neither."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    out = {"pr_auc": float(average_precision_score(y, p)),
           "roc_auc": float(roc_auc_score(y, p))}
    if not probabilities:
        return out
    out["brier"] = float(brier_score_loss(y, p))
    t = high_threshold_for_recall(y, p)
    out.update({f"{k}_at_{int(TARGET_RECALL * 100)}": v for k, v in high_band(y, p >= t).items()})
    return out
