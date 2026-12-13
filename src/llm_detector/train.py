from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from llm_detector.config import METHODS, OFFLINE_METHODS, ROOT
from llm_detector.config import TRAINING_CONFIG as CONFIG
from llm_detector.judge import read_scores
from llm_detector.models import (
    encode_texts,
    fit_detectors,
    fit_hybrid,
    hybrid_scores,
    model_scores,
    page_inputs,
    threshold_for_f1,
)
from llm_detector.text import FEATURE_NAMES, feature_matrix, input_hash, prepare_text
from llm_detector.utils import (
    check_ids,
    check_predictions,
    check_split_groups,
    official_evaluate,
    verify_sha256,
)


def prepare_experiment() -> None:
    (ROOT / "reports/training").mkdir(parents=True, exist_ok=True)
    output = ROOT / "data/experiments"
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / "models/classifiers").mkdir(parents=True, exist_ok=True)
    columns = ["id", "text", "label", "generator", "lang", "length", "group_id"]
    public = pd.read_parquet(ROOT / "data/processed/public_grouped.parquet")[columns].copy()
    public["source_dataset"] = "public"
    public["own_split"] = ""
    own = pd.read_parquet(ROOT / "data/processed/corpus.parquet")
    own = own.rename(columns={"split": "own_split"})
    own["source_dataset"] = "paired"
    data = pd.concat([public, own[columns + ["source_dataset", "own_split"]]], ignore_index=True)
    data = data.sort_values("id").reset_index(drop=True)
    data["label"] = data.label.astype(int)
    data["text"] = data.text.map(prepare_text)
    data["input_hash"] = data.text.map(input_hash)
    data["input_length"] = data.text.str.len()
    if not data.id.is_unique:
        raise ValueError("Duplicate document IDs in training data")
    if data.groupby("group_id").source_dataset.nunique().gt(1).any():
        raise ValueError("Public and paired datasets share document groups")
    public = data[data.source_dataset == "public"]
    strata = public.label.astype(str) + "_" + public.lang
    outer = StratifiedGroupKFold(
        n_splits=CONFIG["outer_folds"], shuffle=True, random_state=CONFIG["seed"]
    )
    records = []
    for fold, (remaining, held) in enumerate(outer.split(public, strata, public.group_id)):
        part = public.iloc[remaining]
        inner_strata = part.label.astype(str) + "_" + part.lang
        inner = StratifiedGroupKFold(
            n_splits=CONFIG["inner_folds"], shuffle=True, random_state=CONFIG["seed"] + fold
        )
        train_idx, val_idx = next(inner.split(part, inner_strata, part.group_id))
        for role, indices in [
            ("train", part.iloc[train_idx].index),
            ("val", part.iloc[val_idx].index),
            ("outer", public.iloc[held].index),
        ]:
            for index in indices:
                records.append({"fold": fold, "id": data.at[index, "id"], "role": role})
        for role in ["train", "val", "test"]:
            for identifier in data[(data.source_dataset == "paired") & (data.own_split == role)].id:
                records.append(
                    {
                        "fold": fold,
                        "id": identifier,
                        "role": "paired_test" if role == "test" else role,
                    }
                )
    folds = pd.DataFrame(records)
    grouped = folds.merge(data[["id", "group_id"]], on="id", validate="many_to_one")
    if grouped.groupby(["fold", "group_id"]).role.nunique().gt(1).any():
        raise ValueError("A document group has multiple roles in the same fold")
    check_ids(folds.loc[folds.role == "outer", "id"], public.id, "Outer folds")
    data.to_parquet(output / "documents.parquet", index=False)
    folds.to_parquet(output / "folds.parquet", index=False)
    own[own.own_split == "test"].to_parquet(output / "paired_test_labels.parquet", index=False)
    folds.groupby(["fold", "role"]).size().rename("n").to_csv(
        ROOT / "reports/training/fold_sizes.csv"
    )
    (ROOT / "reports/training/experiment_input.json").write_text(
        json.dumps(
            {
                "documents": len(data),
                "public": len(public),
                "paired_test": int((data.own_split == "test").sum()),
                "max_input_chars": int(data.input_length.max()),
                "empty_inputs": int(data.text.eq("").sum()),
                "group_leakage": False,
            },
            indent=2,
        )
    )
    print("Prepared", len(data), "documents and", CONFIG["outer_folds"], "folds", flush=True)


def feature_manifest(data: pd.DataFrame) -> dict:
    """Identify cached features by document order, text and encoder settings."""
    inputs = "\n".join(data.id + ":" + data.input_hash)
    return {
        "input_digest": hashlib.sha256(inputs.encode()).hexdigest(),
        "ids": data.id.tolist(),
        "feature_names": FEATURE_NAMES,
        "encoder": CONFIG["encoder_repo"],
        "revision": CONFIG["encoder_revision"],
        "window_tokens": CONFIG["embedding_window_tokens"],
        "max_windows": CONFIG["embedding_max_windows"],
    }


def cache_features() -> None:
    folder = ROOT / "data/experiments"
    data = pd.read_parquet(folder / "documents.parquet")
    feature_path = folder / "features.npy"
    embedding_path = folder / "embeddings.npy"
    manifest_path = folder / "cache_manifest.json"
    manifest = feature_manifest(data)
    cached = manifest_path.exists()
    if cached and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Stale feature cache in {folder}. Rebuild features and embeddings.")
    if not cached or not feature_path.exists():
        np.save(feature_path, feature_matrix(data.text.tolist()))
        print("Feature cache saved", flush=True)
    if not cached or not embedding_path.exists():
        embeddings = encode_texts(data.text.tolist(), progress=True)
        np.save(embedding_path, embeddings)
        print("Embedding cache saved", embeddings.shape, flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=2))


def train_models() -> None:
    (ROOT / "reports/training").mkdir(parents=True, exist_ok=True)
    folder = ROOT / "data/experiments"
    output = folder / "predictions"
    output.mkdir(exist_ok=True)
    model_folder = ROOT / "models/classifiers"
    data = pd.read_parquet(folder / "documents.parquet")
    folds = pd.read_parquet(folder / "folds.parquet")
    features = np.load(folder / "features.npy")
    embeddings = np.load(folder / "embeddings.npy")
    if json.loads((folder / "cache_manifest.json").read_text()) != feature_manifest(data):
        raise ValueError("Training data or encoder settings differ from the feature cache")
    labels = data.label.to_numpy()
    pages, style = page_inputs(data)
    public_ids = data.loc[data.source_dataset == "public", "id"]
    public_predictions = {name: [] for name in OFFLINE_METHODS}
    paired_scores = {name: [] for name in OFFLINE_METHODS}
    thresholds = {name: [] for name in OFFLINE_METHODS}
    validation = []
    candidates = []
    importances = []
    paired_index = data[
        (data.source_dataset == "paired") & (data.own_split == "test")
    ].index.to_numpy()
    for fold in range(CONFIG["outer_folds"]):
        started = time.monotonic()
        part = folds[folds.fold == fold]
        indices = {
            role: data.index[data.id.isin(part.loc[part.role == role, "id"])].to_numpy()
            for role in ("train", "val", "outer")
        }
        check_split_groups(data, **indices, paired_test=paired_index)
        val = indices["val"]
        outer = indices["outer"]
        fitted, search = fit_detectors(data, features, embeddings, indices["train"], val)
        fitted["hybrid"] = fit_hybrid(pages, style, labels, indices["train"], val)
        candidates.extend({"fold": fold, **row} for row in search)
        for name, importance in zip(
            FEATURE_NAMES, fitted["features"]["model"].feature_importances_
        ):
            importances.append({"fold": fold, "feature": name, "importance": float(importance)})
        for name, detector in fitted.items():
            threshold = detector["threshold"]
            thresholds[name].append(threshold)
            scores = {
                role: hybrid_scores(detector, [pages[i] for i in idx], style[idx])
                if name == "hybrid"
                else model_scores(
                    detector, data.iloc[idx].text.tolist(), features[idx], embeddings[idx]
                )
                for role, idx in (("val", val), ("outer", outer), ("paired_test", paired_index))
            }
            validation.append(
                {
                    "fold": fold,
                    "method": name,
                    "val_n": len(val),
                    "val_pr_auc": detector["val_pr_auc"],
                    "val_f1": float(f1_score(labels[val], scores["val"] >= threshold)),
                    "threshold": threshold,
                    "params": json.dumps(detector["params"]),
                }
            )
            pred = pd.DataFrame(
                {
                    "id": data.iloc[outer].id.to_numpy(),
                    "score": scores["outer"],
                    "pred": (scores["outer"] >= threshold).astype(int),
                }
            )
            public_predictions[name].append(pred)
            paired_scores[name].append(scores["paired_test"])
        joblib.dump(fitted, model_folder / f"fold_{fold}.joblib", compress=3)
        print(
            "Trained fold", fold, "in", round(time.monotonic() - started, 1), "seconds", flush=True
        )
    for name in OFFLINE_METHODS:
        public = pd.concat(public_predictions[name], ignore_index=True)
        check_ids(public.id, public_ids, f"{name} OOF")
        public.to_csv(output / f"public_{name}_oof.csv", index=False)
        score = np.mean(paired_scores[name], axis=0)
        threshold = float(np.mean(thresholds[name]))
        pd.DataFrame(
            {
                "id": data.iloc[paired_index].id.to_numpy(),
                "score": score,
                "pred": (score >= threshold).astype(int),
            }
        ).to_csv(output / f"paired_test_{name}.csv", index=False)
    validation = pd.DataFrame(validation)
    validation.to_csv(ROOT / "reports/training/validation_metrics.csv", index=False)
    pd.DataFrame(candidates).to_csv(
        ROOT / "reports/training/hyperparameter_search.csv", index=False
    )
    pd.DataFrame(importances).to_csv(ROOT / "reports/training/feature_importance.csv", index=False)
    selectable = validation.groupby("method").val_pr_auc.mean()
    best = selectable.idxmax()
    selection = {
        "method": best,
        "threshold": float(np.mean(thresholds[best])),
        "selection_rule": "mean inner-validation PR-AUC",
        "validation_pr_auc": selectable.to_dict(),
        "folds": CONFIG["outer_folds"],
        "encoder_dir": CONFIG["encoder_dir"],
        "max_chars": CONFIG["max_chars"],
        "test_used_for_selection": False,
    }
    (model_folder / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Selected offline method:", best, flush=True)


def judge_predictions(
    data: pd.DataFrame, folds: pd.DataFrame, scores: pd.DataFrame, output: Path
) -> None:
    score_map = scores.set_index("id").score
    own = data[(data.source_dataset == "paired") & (data.own_split == "test")]
    public = []
    validation = []
    thresholds = []
    for fold in range(CONFIG["outer_folds"]):
        part = folds[folds.fold == fold]
        val = data[data.id.isin(part[part.role == "val"].id)]
        probability = val.id.map(score_map).to_numpy()
        threshold = threshold_for_f1(val.label.to_numpy(), probability)
        thresholds.append(threshold)
        validation.append(
            {
                "fold": fold,
                "method": "llm_judge",
                "val_n": len(val),
                "val_pr_auc": float(average_precision_score(val.label, probability)),
                "val_f1": float(f1_score(val.label, probability >= threshold)),
                "threshold": threshold,
                "params": CONFIG["judge_model"],
            }
        )
        held = data[data.id.isin(part[part.role == "outer"].id)]
        probability = held.id.map(score_map).to_numpy()
        public.append(
            pd.DataFrame(
                {
                    "id": held.id.to_numpy(),
                    "score": probability,
                    "pred": (probability >= threshold).astype(int),
                }
            )
        )
    pd.concat(public, ignore_index=True).to_csv(output / "public_llm_judge_oof.csv", index=False)
    probability = own.id.map(score_map).to_numpy()
    pd.DataFrame(
        {
            "id": own.id,
            "score": probability,
            "pred": (probability >= np.mean(thresholds)).astype(int),
        }
    ).to_csv(output / "paired_test_llm_judge.csv", index=False)
    pd.DataFrame(validation).to_csv(
        ROOT / "reports/training/judge_validation_metrics.csv", index=False
    )


def evaluate_models() -> None:
    (ROOT / "reports/training").mkdir(parents=True, exist_ok=True)
    folder = ROOT / "data/experiments"
    output = folder / "predictions"
    data = pd.read_parquet(folder / "documents.parquet")
    scores = read_scores(folder, data)
    folds = pd.read_parquet(folder / "folds.parquet")
    judge_predictions(data, folds, scores, output)
    result_folder = ROOT / "reports/training/metrics"
    result_folder.mkdir(exist_ok=True)
    records = []
    for dataset, label_path in [
        ("public_oof", ROOT / "data/raw/official/public.parquet"),
        ("paired_test", folder / "paired_test_labels.parquet"),
    ]:
        labels = pd.read_parquet(label_path)
        for method in METHODS:
            name = (
                f"public_{method}_oof.csv"
                if dataset == "public_oof"
                else f"paired_test_{method}.csv"
            )
            predictions = pd.read_csv(output / name, dtype={"id": str})
            check_ids(predictions.id, labels.id, name)
            check_predictions(predictions.score, predictions.pred)
            result = official_evaluate(labels, predictions, n_boot=0)
            (result_folder / f"{dataset}_{method}.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False)
            )
            keys = [
                "n",
                "n_llm",
                "pr_auc",
                "roc_auc",
                "f1",
                "tpr_at_fpr_1pct",
                "fpr",
                "tpr",
                "worst_generator_roc_auc",
            ]
            records.append(
                {"dataset": dataset, "method": method, **{key: result[key] for key in keys}}
            )
    table = pd.DataFrame(records)
    table.to_csv(ROOT / "reports/training/comparison.csv", index=False)
    print(
        table[["dataset", "method", "pr_auc", "roc_auc", "f1", "tpr_at_fpr_1pct"]].to_string(
            index=False
        )
    )


def download_encoder() -> None:
    (ROOT / "reports/training").mkdir(parents=True, exist_ok=True)
    import os

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import snapshot_download

    path = ROOT / CONFIG["encoder_dir"]
    snapshot_download(
        repo_id=CONFIG["encoder_repo"],
        revision=CONFIG["encoder_revision"],
        local_dir=path,
        allow_patterns=[
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            "README.md",
        ],
        max_workers=3,
    )
    verify_sha256(path / "model.safetensors", CONFIG["encoder_sha256"])
    print("Encoder downloaded and verified", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "encode", "fit", "evaluate"])
    args = parser.parse_args()
    if args.step == "prepare":
        prepare_experiment()
    elif args.step == "encode":
        if not (ROOT / CONFIG["encoder_dir"] / "model.safetensors").exists():
            download_encoder()
        cache_features()
    elif args.step == "fit":
        train_models()
    else:
        evaluate_models()


if __name__ == "__main__":
    main()
