from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve

from llm_detector.config import CC_CONFIG as SETTINGS
from llm_detector.config import ROOT


def verify_sha256(path: Path, expected: str) -> None:
    """Check downloaded files without loading model weights into memory."""
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def check_ids(actual: pd.Series, expected: pd.Series, source: str) -> None:
    """Require one row per expected document, in any order."""
    if not actual.is_unique:
        raise ValueError(f"{source}: duplicate document IDs")
    actual_ids, expected_ids = set(actual), set(expected)
    missing = expected_ids - actual_ids
    extra = actual_ids - expected_ids
    if missing or extra:
        raise ValueError(f"{source}: {len(missing)} missing and {len(extra)} unexpected IDs")


def check_split_groups(data: pd.DataFrame, **splits: np.ndarray) -> None:
    """Catch source groups shared by different parts of a fold."""
    seen = set()
    for role, indices in splits.items():
        groups = set(data.iloc[indices].group_id)
        overlap = seen & groups
        if overlap:
            raise ValueError(f"{role} shares {len(overlap)} groups with another split")
        seen.update(groups)


def check_predictions(scores: Any, predictions: Any) -> None:
    """Validate the score and decision columns before evaluation."""
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain NaN or infinity")
    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must be 0 or 1")


def metrics(labels: Any, scores: Any, predictions: Any) -> dict:
    labels = np.asarray(labels)
    scores = np.asarray(scores)
    predictions = np.asarray(predictions)
    check_predictions(scores, predictions)
    result = {
        "n": len(labels),
        "n_llm": int(labels.sum()),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "fpr": float(predictions[labels == 0].mean()) if (labels == 0).any() else None,
        "tpr": float(predictions[labels == 1].mean()) if (labels == 1).any() else None,
    }
    if len(set(labels)) == 2:
        false_positive, true_positive, _ = roc_curve(labels, scores)
        result.update(
            pr_auc=float(average_precision_score(labels, scores)),
            roc_auc=float(roc_auc_score(labels, scores)),
            tpr_at_fpr_1pct=float(true_positive[false_positive <= 0.01].max()),
        )
    else:
        result.update(pr_auc=None, roc_auc=None, tpr_at_fpr_1pct=None)
    return result


def official_evaluate(labels: Any, predictions: Any, n_boot: int = 0) -> dict:
    path = ROOT / "data/raw/official/evaluate.py"
    spec = importlib.util.spec_from_file_location("official_evaluator", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load official evaluation script: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.evaluate(labels, predictions, n_boot=n_boot)


def length_bins(lengths: Any) -> pd.Series:
    edges = [0] + SETTINGS["length_edges"] + [np.inf]
    return pd.cut(lengths, edges, labels=SETTINGS["length_names"], right=False).astype(str)
