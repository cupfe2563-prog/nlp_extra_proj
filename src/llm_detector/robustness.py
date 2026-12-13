from __future__ import annotations

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from llm_detector.config import METHODS, OFFLINE_METHODS, ROOT
from llm_detector.config import ROBUSTNESS_DATA as FOLDER
from llm_detector.config import ROBUSTNESS_REPORTS as REPORTS
from llm_detector.config import TRAINING_CONFIG as CONFIG
from llm_detector.judge import read_scores
from llm_detector.models import (
    encode_texts,
    fit_detectors,
    fit_hybrid,
    hybrid_inputs,
    hybrid_scores,
    model_scores,
    page_inputs,
)
from llm_detector.text import feature_matrix
from llm_detector.utils import check_ids, check_split_groups, metrics


def leave_one_generator_out() -> None:
    FOLDER.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    data = pd.read_parquet(ROOT / "data/experiments/documents.parquet")
    folds = pd.read_parquet(ROOT / "data/experiments/folds.parquet")
    features = np.load(ROOT / "data/experiments/features.npy")
    embeddings = np.load(ROOT / "data/experiments/embeddings.npy")
    pages, style = page_inputs(data)
    public = data[data.source_dataset == "public"]
    generators = sorted(public[public.label == 1].generator.unique())
    records = []
    validations = []
    for generator in generators:
        started = time.monotonic()
        name = "".join(char if char.isalnum() else "_" for char in generator)
        folder = ROOT / "models/robustness" / name
        folder.mkdir(parents=True, exist_ok=True)
        forbidden = set(data[data.generator == generator].group_id)
        collected = []
        for fold in range(CONFIG["outer_folds"]):
            split = folds[folds.fold == fold]
            train = data.index[
                data.id.isin(split[split.role == "train"].id) & ~data.group_id.isin(forbidden)
            ].to_numpy()
            val = data.index[
                data.id.isin(split[split.role == "val"].id) & ~data.group_id.isin(forbidden)
            ].to_numpy()
            test = data.index[
                data.id.isin(split[split.role == "outer"].id)
                & ((data.label == 0) | (data.generator == generator))
            ].to_numpy()
            check_split_groups(data, train=train, val=val, test=test)
            if data.iloc[np.concatenate([train, val])].generator.eq(generator).any():
                raise ValueError(f"{generator} was not excluded from fold {fold}")
            manifest = {
                "generator": generator,
                "fold": fold,
                "train": data.iloc[train].id.tolist(),
                "val": data.iloc[val].id.tolist(),
                "test": data.iloc[test].id.tolist(),
                "group_leakage": False,
            }
            split_path = folder / f"split_{fold}.json"
            path = folder / f"fold_{fold}.joblib"
            if (
                path.exists()
                and split_path.exists()
                and json.loads(split_path.read_text()) == manifest
            ):
                fitted = joblib.load(path)
            else:
                fitted, _ = fit_detectors(data, features, embeddings, train, val)
            if fitted.get("hybrid", {}).get("params") != CONFIG["hybrid"]:
                fitted["hybrid"] = fit_hybrid(pages, style, data.label.to_numpy(), train, val)
                joblib.dump(fitted, path, compress=3)
                split_path.write_text(json.dumps(manifest))
            test_texts = data.iloc[test].text.tolist()
            for method in OFFLINE_METHODS:
                if method == "hybrid":
                    scores = hybrid_scores(fitted[method], [pages[i] for i in test], style[test])
                else:
                    scores = model_scores(
                        fitted[method], test_texts, features[test], embeddings[test]
                    )
                threshold = fitted[method]["threshold"]
                part = pd.DataFrame(
                    {
                        "id": data.iloc[test].id.to_numpy(),
                        "method": method,
                        "fold": fold,
                        "score": scores,
                        "pred": (scores >= threshold).astype(int),
                    }
                )
                collected.append(part)
                validations.append(
                    {
                        "generator": generator,
                        "fold": fold,
                        "method": method,
                        "train_n": len(train),
                        "val_n": len(val),
                        "threshold": threshold,
                        "val_pr_auc": fitted[method]["val_pr_auc"],
                        "params": json.dumps(fitted[method]["params"]),
                    }
                )
        predictions = pd.concat(collected, ignore_index=True)
        predictions.to_csv(FOLDER / f"logo_{name}.csv", index=False)
        labels = public[(public.label == 0) | (public.generator == generator)]
        for method in METHODS:
            seen = pd.read_csv(
                ROOT / "data/experiments/predictions" / f"public_{method}_oof.csv",
                dtype={"id": str},
            )
            for condition in ["seen", "unseen"]:
                chosen = (
                    seen
                    if condition == "seen" or method == "llm_judge"
                    else predictions[predictions.method == method]
                )
                joined = labels.merge(
                    chosen[["id", "score", "pred"]], on="id", validate="one_to_one"
                )
                check_ids(joined.id, labels.id, f"{generator} {method} {condition}")
                records.append(
                    {
                        "generator": generator,
                        "method": method,
                        "condition": condition,
                        **metrics(joined.label, joined.score, joined.pred),
                    }
                )
        pd.DataFrame(records).to_csv(REPORTS / "logo_metrics.csv", index=False)
        pd.DataFrame(validations).to_csv(REPORTS / "logo_validation.csv", index=False)
        print(
            "LOGO complete", generator, round(time.monotonic() - started, 1), "seconds", flush=True
        )
    comparison = pd.DataFrame(records).pivot(
        index=["generator", "method"], columns="condition", values="pr_auc"
    )
    comparison["unseen_minus_seen"] = comparison.unseen - comparison.seen
    comparison.to_csv(REPORTS / "logo_comparison.csv")


def score_variants() -> None:
    data = pd.read_parquet(FOLDER / "documents.parquet")
    fingerprint = {
        "ids": data.id.tolist(),
        "hashes": data.input_hash.tolist(),
        "encoder": CONFIG["encoder_revision"],
    }
    path = FOLDER / "embedding_manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != fingerprint:
            raise ValueError(f"{path} does not match the current documents or encoder")
        embeddings = np.load(FOLDER / "embeddings.npy")
    else:
        old = pd.read_parquet(ROOT / "data/experiments/documents.parquet")
        old_vectors = np.load(ROOT / "data/experiments/embeddings.npy")
        known = dict(zip(old.input_hash, old_vectors))
        fresh = data[~data.input_hash.isin(known)].drop_duplicates("input_hash")
        if len(fresh):
            vectors = encode_texts(fresh.text.tolist(), progress=True)
            known.update(zip(fresh.input_hash, vectors))
        embeddings = np.array([known[value] for value in data.input_hash])
        np.save(FOLDER / "embeddings.npy", embeddings)
        path.write_text(json.dumps(fingerprint))
    if embeddings.shape != (len(data), 384) or not np.isfinite(embeddings).all():
        raise ValueError(f"Invalid E5 embedding matrix, shape {embeddings.shape}")
    features = feature_matrix(data.text.tolist())
    folds = [
        joblib.load(ROOT / "models/classifiers" / f"fold_{fold}.joblib")
        for fold in range(CONFIG["outer_folds"])
    ]
    records = []
    texts = data.text.tolist()
    pages, style = hybrid_inputs(texts)
    for method in OFFLINE_METHODS:
        if method == "hybrid":
            fold_scores = [hybrid_scores(fold[method], pages, style) for fold in folds]
        else:
            fold_scores = [
                model_scores(fold[method], texts, features, embeddings) for fold in folds
            ]
        scores = np.mean(fold_scores, axis=0)
        threshold = float(np.mean([fold[method]["threshold"] for fold in folds]))
        records.append(
            pd.DataFrame(
                {
                    "id": data.id,
                    "method": method,
                    "score": scores,
                    "pred": (scores >= threshold).astype(int),
                    "threshold": threshold,
                }
            )
        )
    predictions = pd.concat(records, ignore_index=True)
    original = data[data.variant == "original"]
    for method in OFFLINE_METHODS:
        actual = (
            predictions[(predictions.method == method) & predictions.id.isin(original.id)]
            .set_index("id")
            .sort_index()
        )
        expected = (
            pd.read_csv(
                ROOT / "data/experiments/predictions" / f"paired_test_{method}.csv",
                dtype={"id": str},
            )
            .set_index("id")
            .sort_index()
        )
        if not actual.pred.equals(expected.pred):
            raise ValueError(f"{method} changed decisions on original test documents")
        if not np.allclose(actual.score, expected.score, atol=1e-3, rtol=0):
            raise ValueError(f"{method} scores changed by more than 0.001 on original documents")
    predictions.to_csv(FOLDER / "offline_predictions.csv", index=False)
    generated = data[
        data.variant.isin(["paraphrase", "human_rewrite", "human_proofread", "ood_rewrite"])
    ]
    index = {identifier: position for position, identifier in enumerate(data.id)}
    quality = []
    for row in generated.to_dict("records"):
        parent = data[data.id == row["parent_id"]].iloc[0]
        words = row["text"].split()
        original = parent.text.split()
        a = {tuple(words[i : i + 5]) for i in range(len(words) - 4)}
        b = {tuple(original[i : i + 5]) for i in range(len(original) - 4)}
        quality.append(
            {
                "id": row["id"],
                "parent_id": row["parent_id"],
                "variant": row["variant"],
                "genre": row["genre"],
                "lang": row["lang"],
                "length_ratio": row["length"] / parent.length,
                "shingle_jaccard": len(a & b) / max(1, len(a | b)),
                "embedding_cosine": float(
                    embeddings[index[row["id"]]] @ embeddings[index[row["parent_id"]]]
                ),
                "normalized_unchanged": row["text"] == parent.text,
            }
        )
    pd.DataFrame(quality).to_csv(ROOT / "reports/robustness/generation_quality.csv", index=False)
    print("Offline robustness scores complete:", len(predictions), flush=True)


def evaluate_variants() -> None:
    data = pd.read_parquet(FOLDER / "documents.parquet")
    judge = read_scores(FOLDER, data)[["id", "score"]]
    threshold = pd.read_csv(ROOT / "reports/training/judge_validation_metrics.csv").threshold.mean()
    judge["pred"] = (judge.score >= threshold).astype(int)
    judge["method"] = "llm_judge"
    offline = pd.read_csv(FOLDER / "offline_predictions.csv", dtype={"id": str})
    predictions = pd.concat([offline, judge], ignore_index=True)
    if set(predictions.method) != set(METHODS):
        raise ValueError("Unexpected set of methods in robustness predictions")
    for method, part in predictions.groupby("method"):
        check_ids(part.id, data.id, f"{method} robustness predictions")
    joined = data.merge(predictions, on="id", validate="one_to_many")
    humans = data[(data.variant == "original") & (data.label == 0)].id.tolist()
    selections = {"own_original": data[data.variant == "original"].id.tolist()}
    for variant in ["paraphrase", "human_rewrite"]:
        selections[variant] = humans + data[data.variant == variant].id.tolist()
    for variant in ["short_prefix", "short_middle", "short_suffix"]:
        selections[variant] = data[data.variant == variant].id.tolist()
    selections["ood_all"] = data[data.variant.isin(["ood_human", "ood_rewrite"])].id.tolist()
    records = []
    for name, identifiers in selections.items():
        for method in METHODS:
            part = joined[(joined.method == method) & joined.id.isin(identifiers)]
            records.append(
                {"dataset": name, "method": method, **metrics(part.label, part.score, part.pred)}
            )
    public = pd.read_parquet(ROOT / "data/raw/official/public.parquet")
    for method in METHODS:
        scores = pd.read_csv(
            ROOT / "data/experiments/predictions" / f"public_{method}_oof.csv", dtype={"id": str}
        )
        check_ids(scores.id, public.id, f"{method} public scores")
        part = public[public.length < 1000].merge(scores, on="id", validate="one_to_one")
        records.append(
            {
                "dataset": "public_natural_short",
                "method": method,
                **metrics(part.label, part.score, part.pred),
            }
        )
    pd.DataFrame(records).to_csv(REPORTS / "metrics.csv", index=False)
    ood = joined[joined.variant.isin(["ood_human", "ood_rewrite"])]
    slices = []
    for column in ["genre", "lang"]:
        for (value, method), part in ood.groupby([column, "method"]):
            slices.append(
                {
                    "slice": column,
                    "value": value,
                    "method": method,
                    **metrics(part.label, part.score, part.pred),
                }
            )
    pd.DataFrame(slices).to_csv(REPORTS / "ood_slices.csv", index=False)
    transitions = []
    for method in METHODS:
        part = joined[joined.method == method].set_index("id")
        for variant in [
            "paraphrase",
            "human_rewrite",
            "human_proofread",
            "short_prefix",
            "short_middle",
            "short_suffix",
        ]:
            selected = part[part.variant == variant]
            for row in selected.to_dict("index").values():
                original = part.loc[row["parent_id"]]
                transitions.append(
                    {
                        "method": method,
                        "variant": variant,
                        "parent_id": row["parent_id"],
                        "source_id": row["source_id"],
                        "label_original": int(original.label),
                        "label_after": int(row["label"]),
                        "score_before": float(original.score),
                        "score_after": float(row["score"]),
                        "pred_before": int(original.pred),
                        "pred_after": int(row["pred"]),
                        "score_change": float(row["score"] - original.score),
                        "lang": row["lang"],
                    }
                )
    transitions = pd.DataFrame(transitions)
    transitions.to_csv(REPORTS / "transitions.csv", index=False)
    originals = data.set_index("id").text
    proofreading = data[data.variant == "human_proofread"]
    unchanged = proofreading[proofreading.text == proofreading.parent_id.map(originals)]
    controls = []
    for method in METHODS:
        part = transitions[
            (transitions.method == method)
            & (transitions.variant == "human_proofread")
            & transitions.parent_id.isin(unchanged.parent_id)
        ]
        controls.append(
            {
                "method": method,
                "n": len(part),
                "flagged_before": int(part.pred_before.sum()),
                "flagged_after": int(part.pred_after.sum()),
                "mean_abs_score_change": float(part.score_change.abs().mean()),
                "max_abs_score_change": float(part.score_change.abs().max()),
                "changed_decisions": int((part.pred_before != part.pred_after).sum()),
            }
        )
    pd.DataFrame(controls).to_csv(REPORTS / "unchanged_controls.csv", index=False)
    attacks = []
    edits = []
    for method in METHODS:
        part = transitions[(transitions.method == method) & (transitions.variant == "paraphrase")]
        detected = part[part.pred_before == 1]
        attacks.append(
            {
                "method": method,
                "n": len(part),
                "original_detected": len(detected),
                "tpr_before": float(part.pred_before.mean()),
                "tpr_after": float(part.pred_after.mean()),
                "mean_score_change": float(part.score_change.mean()),
                "attack_success_on_original_tp": float((detected.pred_after == 0).mean())
                if len(detected)
                else None,
                "new_detections": int(((part.pred_before == 0) & (part.pred_after == 1)).sum()),
            }
        )
        for variant in ["human_rewrite", "human_proofread"]:
            part = transitions[(transitions.method == method) & (transitions.variant == variant)]
            edits.append(
                {
                    "method": method,
                    "variant": variant,
                    "n": len(part),
                    "human_original_fpr": float(part.pred_before.mean()),
                    "flagged_share_after": float(part.pred_after.mean()),
                    "mean_score_change": float(part.score_change.mean()),
                    "metric_if_human": "FPR",
                    "metric_if_llm": "TPR",
                }
            )
    pd.DataFrame(attacks).to_csv(REPORTS / "attacks.csv", index=False)
    pd.DataFrame(edits).to_csv(REPORTS / "editing.csv", index=False)
    own = pd.read_csv(ROOT / "reports/training/comparison.csv")
    for method in METHODS:
        expected = own[(own.dataset == "paired_test") & (own.method == method)].iloc[0]
        actual = next(
            row for row in records if row["dataset"] == "own_original" and row["method"] == method
        )
        for key in ["pr_auc", "roc_auc", "f1", "tpr_at_fpr_1pct"]:
            if not np.isclose(expected[key], actual[key], atol=1e-6, rtol=0):
                raise ValueError(f"{method} {key} differs from the original test result")
    print(
        pd.DataFrame(records)[["dataset", "method", "n", "pr_auc", "f1"]].to_string(index=False),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["logo", "predict", "evaluate"])
    args = parser.parse_args()
    if args.step == "logo":
        leave_one_generator_out()
    elif args.step == "predict":
        score_variants()
    else:
        evaluate_variants()


if __name__ == "__main__":
    main()
