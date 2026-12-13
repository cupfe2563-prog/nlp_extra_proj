from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler

from llm_detector.config import ROOT
from llm_detector.config import TRAINING_CONFIG as CONFIG
from llm_detector.text import (
    feature_matrix,
    layout_features,
    page_ngrams,
    prepare_text,
    truncate_text,
)


def choose_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(device: str | None = None) -> tuple:
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = device or choose_device()
    path = ROOT / CONFIG["encoder_dir"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    tokenizer.model_max_length = 1000000
    model = AutoModel.from_pretrained(path, local_files_only=True, attn_implementation="eager")
    model.to(device)
    model.eval()
    return tokenizer, model, device


def encode_texts(
    texts: list[str], encoder: tuple | None = None, progress: bool = False
) -> np.ndarray:
    import torch

    tokenizer, model, device = encoder or load_encoder()
    prefix = tokenizer.encode("query: ", add_special_tokens=False)
    chunks = []
    owners = []
    for index, text in enumerate(texts):
        ids = tokenizer.encode(text, add_special_tokens=False)
        starts = list(range(0, len(ids), CONFIG["embedding_window_tokens"])) or [0]
        if len(starts) > CONFIG["embedding_max_windows"]:
            positions = np.linspace(0, len(starts) - 1, CONFIG["embedding_max_windows"]).astype(int)
            starts = [starts[position] for position in positions]
        for start in starts:
            part = prefix + ids[start : start + CONFIG["embedding_window_tokens"]]
            chunks.append([tokenizer.cls_token_id] + part + [tokenizer.sep_token_id])
            owners.append(index)
    result = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    counts = np.zeros(len(texts), dtype=np.float32)
    batch_size = CONFIG["embedding_batch_size"]
    with torch.inference_mode():
        for start in range(0, len(chunks), batch_size):
            batch = tokenizer.pad(
                {"input_ids": chunks[start : start + batch_size]}, padding=True, return_tensors="pt"
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1).cpu().numpy()
            for offset, vector in enumerate(pooled):
                owner = owners[start + offset]
                result[owner] += vector
                counts[owner] += 1
            if progress and start % (batch_size * 50) == 0:
                print(
                    "Encoded windows",
                    min(start + batch_size, len(chunks)),
                    "/",
                    len(chunks),
                    device,
                    flush=True,
                )
    result /= counts[:, None]
    result /= np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-12)
    if not np.isfinite(result).all():
        raise ValueError("Encoder returned non-finite embeddings")
    return result


def threshold_for_f1(y: Any, scores: Any) -> float:
    precision, recall, thresholds = precision_recall_curve(y, scores)
    values = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.flatnonzero(values == values.max())[-1]])


def logistic(x: Any, y: Any, c: float) -> LogisticRegression:
    model = LogisticRegression(
        C=c, class_weight="balanced", solver="liblinear", max_iter=2000, random_state=CONFIG["seed"]
    )
    model.fit(x, y)
    return model


def page_inputs(data: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Recover layout before cleaning, keeping the original document order."""
    public = pd.read_parquet(ROOT / "data/raw/official/public.parquet", columns=["id", "text"])
    original = data.id.map(public.set_index("id").text)
    if original[data.source_dataset == "public"].isna().any():
        raise ValueError("Missing public page")
    return hybrid_inputs(original.fillna(data.text).tolist())


def hybrid_inputs(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Strip boundary whitespace before either branch sees the input."""
    stripped = [text.strip() for text in texts]
    pages = [truncate_text(t.replace("\r\n", "\n").replace("\r", "\n")) for t in stripped]
    features = feature_matrix([prepare_text(t) for t in stripped])
    return pages, np.column_stack([features, [layout_features(t) for t in pages]])


def hybrid_scores(detector: dict, pages: list[str], style: np.ndarray) -> np.ndarray:
    matrix = detector["vectorizer"].transform(pages)
    linear = detector["model"].decision_function(matrix)
    trees = detector["trees"].decision_function(style)
    return expit(linear + detector["params"]["tree_weight"] * trees)


def fit_hybrid(
    pages: list[str], style: np.ndarray, labels: np.ndarray, train: np.ndarray, val: np.ndarray
) -> dict:
    """Combine character patterns and page structure before choosing the threshold."""
    params = CONFIG["hybrid"]
    vectorizer = TfidfVectorizer(
        analyzer="char",
        preprocessor=page_ngrams,
        lowercase=False,
        ngram_range=(2, 4),
        max_features=params["max_features"],
        min_df=3,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform([pages[i] for i in train])
    trees = HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, l2_regularization=1, random_state=CONFIG["seed"]
    )
    detector = {
        "method": "hybrid",
        "params": params,
        "vectorizer": vectorizer,
        "model": logistic(matrix, labels[train], params["C"]),
        "trees": trees.fit(style[train], labels[train]),
    }
    scores = hybrid_scores(detector, [pages[i] for i in val], style[val])
    detector["threshold"] = threshold_for_f1(labels[val], scores)
    detector["val_pr_auc"] = float(average_precision_score(labels[val], scores))
    return detector


def model_scores(
    artifact: dict,
    texts: list[str],
    features: np.ndarray | None = None,
    embeddings: np.ndarray | None = None,
) -> np.ndarray:
    method = artifact["method"]
    if method == "tfidf":
        x = artifact["vectorizer"].transform(texts)
    elif method == "features":
        x = features if features is not None else feature_matrix(texts)
    elif method == "embeddings":
        x = embeddings if embeddings is not None else encode_texts(texts)
        x = artifact["scaler"].transform(x)
    else:
        raise ValueError(f"Unknown detector: {method}")
    return artifact["model"].predict_proba(x)[:, 1]


def fit_detectors(
    data: pd.DataFrame,
    features: np.ndarray,
    embeddings: np.ndarray,
    train: np.ndarray,
    val: np.ndarray,
) -> tuple[dict, list[dict]]:
    labels = data.label.to_numpy()
    fitted = {}
    history = []
    validation = {}
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        max_features=CONFIG["tfidf_max_features"],
        min_df=2,
        sublinear_tf=True,
        lowercase=False,
        dtype=np.float32,
    )
    train_matrix = vectorizer.fit_transform(data.iloc[train].text)
    val_matrix = vectorizer.transform(data.iloc[val].text)
    scaler = StandardScaler().fit(embeddings[train])
    for method in ("tfidf", "features", "embeddings"):
        candidates = CONFIG["forest_leaf_sizes"] if method == "features" else CONFIG["logistic_c"]
        best_ap = -1
        for value in candidates:
            if method == "tfidf":
                model = logistic(train_matrix, labels[train], value)
                artifact = {
                    "method": method,
                    "model": model,
                    "vectorizer": vectorizer,
                    "params": {"C": value},
                }
            elif method == "features":
                model = RandomForestClassifier(
                    n_estimators=CONFIG["forest_trees"],
                    min_samples_leaf=value,
                    max_features=0.8,
                    class_weight="balanced",
                    n_jobs=4,
                    random_state=CONFIG["seed"],
                )
                model.fit(features[train], labels[train])
                artifact = {"method": method, "model": model, "params": {"min_samples_leaf": value}}
            else:
                model = logistic(scaler.transform(embeddings[train]), labels[train], value)
                artifact = {
                    "method": method,
                    "model": model,
                    "scaler": scaler,
                    "params": {"C": value},
                }
            if method == "tfidf":
                scores = model.predict_proba(val_matrix)[:, 1]
            else:
                scores = model_scores(
                    artifact, data.iloc[val].text.tolist(), features[val], embeddings[val]
                )
            ap = average_precision_score(labels[val], scores)
            history.append({"method": method, "parameter": value, "val_pr_auc": float(ap)})
            if ap > best_ap:
                best_ap = ap
                fitted[method] = artifact
                validation[method] = scores
    for name in fitted:
        fitted[name]["threshold"] = threshold_for_f1(labels[val], validation[name])
        fitted[name]["val_pr_auc"] = float(average_precision_score(labels[val], validation[name]))
    return fitted, history
