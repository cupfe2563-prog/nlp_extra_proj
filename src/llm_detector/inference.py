from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from llm_detector.config import OFFLINE_METHODS, ROOT
from llm_detector.models import (
    encode_texts,
    hybrid_inputs,
    hybrid_scores,
    load_encoder,
    model_scores,
)
from llm_detector.text import feature_matrix, prepare_text


def predict_texts(
    folds: list[dict], method: str, texts: list[str], encoder: tuple | None = None
) -> np.ndarray:
    if method == "hybrid":
        pages, style = hybrid_inputs(texts)
        return np.mean([hybrid_scores(fold[method], pages, style) for fold in folds], axis=0)
    texts = [prepare_text(text) for text in texts]
    features = feature_matrix(texts) if method == "features" else None
    embeddings = encode_texts(texts, encoder) if method == "embeddings" else None
    scores = [model_scores(fold[method], texts, features, embeddings) for fold in folds]
    return np.mean(scores, axis=0)


def write_batch(
    writer: Any,
    rows: list[dict],
    folds: list[dict],
    method: str,
    threshold: float,
    encoder: tuple | None,
) -> None:
    scores = predict_texts(folds, method, [row["text"] for row in rows], encoder)
    if not np.isfinite(scores).all():
        raise ValueError("Predictions contain NaN or infinity")
    for row, score in zip(rows, scores):
        writer.writerow([row["id"], f"{score:.10f}", int(score >= threshold)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=OFFLINE_METHODS)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"])
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    started = time.monotonic()
    folder = ROOT / "models/classifiers"
    selection = json.loads((folder / "selection.json").read_text())
    method = args.method or selection["method"]
    folds = [joblib.load(folder / f"fold_{i}.joblib") for i in range(selection["folds"])]
    threshold = float(np.mean([fold[method]["threshold"] for fold in folds]))
    encoder = load_encoder(args.device) if method == "embeddings" else None
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    seen = set()
    batch = []
    with (
        Path(args.input).open(encoding="utf-8-sig") as source,
        temporary.open("w", encoding="utf-8", newline="") as destination,
    ):
        writer = csv.writer(destination)
        writer.writerow(["id", "score", "pred"])
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row.get("id"), str) or not isinstance(row.get("text"), str):
                raise ValueError("Every row must contain string id and text")
            if row["id"] in seen:
                raise ValueError("Duplicate input id")
            seen.add(row["id"])
            batch.append(row)
            if len(batch) == args.batch_size:
                write_batch(writer, batch, folds, method, threshold, encoder)
                batch = []
        if batch:
            write_batch(writer, batch, folds, method, threshold, encoder)
    temporary.replace(output)
    print(
        json.dumps(
            {
                "method": method,
                "documents": len(seen),
                "threshold": threshold,
                "seconds": round(time.monotonic() - started, 3),
            }
        )
    )


if __name__ == "__main__":
    main()
