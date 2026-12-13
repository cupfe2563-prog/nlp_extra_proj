from __future__ import annotations

import argparse
import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd

from llm_detector.config import CC_CONFIG as SETTINGS
from llm_detector.config import CC_DATA as FOLDER
from llm_detector.config import CC_REPORTS as REPORTS
from llm_detector.config import ROOT
from llm_detector.config import TRAINING_CONFIG as CONFIG
from llm_detector.models import model_scores
from llm_detector.text import prepare_text
from llm_detector.utils import check_ids, length_bins


def score_crawl() -> None:
    started = time.monotonic()
    FOLDER.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    source = ROOT / "data/processed/cc_unlabeled.parquet"
    model_paths = [
        ROOT / "models/classifiers" / f"fold_{fold}.joblib" for fold in range(CONFIG["outer_folds"])
    ]
    # FineWeb lacks the original page layout. Keep the same baseline for scoring and calibration.
    method = "tfidf"
    fingerprint = {
        "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "method": method,
        "model_sha256": [hashlib.sha256(path.read_bytes()).hexdigest() for path in model_paths],
        "max_chars": CONFIG["max_chars"],
        "batch_size": SETTINGS["batch_size"],
    }
    manifest_path = FOLDER / "prediction_manifest.json"
    output = FOLDER / "predictions.parquet"
    if (
        output.exists()
        and manifest_path.exists()
        and json.loads(manifest_path.read_text()) == fingerprint
    ):
        print("Using cached CC predictions", flush=True)
        return
    data = pd.read_parquet(source)
    if not data.id.is_unique or not data.group_id.is_unique:
        raise ValueError("Duplicate documents or source groups in crawl")
    if data.label.notna().any():
        raise ValueError("Crawl contains labeled documents")
    for field, key in (("lang", "languages"), ("year", "years")):
        if set(data[field]) != set(SETTINGS[key]):
            raise ValueError(f"Crawl {field} values differ from cc.json")
    required = ["text", "lang", "year", "domain", "length"]
    missing = data[required].isna().any()
    if missing.any():
        raise ValueError(f"Missing crawl values in {missing[missing].index.tolist()}")
    old = pd.read_parquet(ROOT / "data/experiments/documents.parquet", columns=["group_id"])
    if data.group_id.isin(old.group_id).any():
        raise ValueError("Crawl overlaps with the labeled datasets")
    models = [joblib.load(path) for path in model_paths]
    thresholds = np.array([model[method]["threshold"] for model in models])
    scores = np.zeros((len(data), len(models)))
    size = SETTINGS["batch_size"]
    for start in range(0, len(data), size):
        texts = data.iloc[start : start + size].text.map(prepare_text).tolist()
        for fold, model in enumerate(models):
            values = model_scores(model[method], texts)
            scores[start : start + len(texts), fold] = values
        if start % (size * 8) == 0:
            print("CC scored", min(start + size, len(data)), "/", len(data), flush=True)
    if not ((scores >= 0) & (scores <= 1)).all():
        raise ValueError("Crawl scores must be probabilities in [0, 1]")
    result = data[
        ["id", "group_id", "year", "lang", "domain", "length", "source", "date", "url", "dump"]
    ].copy()
    for fold in range(len(models)):
        result[f"fold_{fold}_score"] = scores[:, fold]
        result[f"fold_{fold}_pred"] = (scores[:, fold] >= thresholds[fold]).astype(int)
    result["score"] = scores.mean(axis=1)
    result["pred"] = (result.score >= thresholds.mean()).astype(int)
    result["positive_votes"] = sum(result[f"fold_{fold}_pred"] for fold in range(len(models)))
    result["vote_fraction"] = result.positive_votes / len(models)
    result.to_parquet(output, index=False)
    manifest_path.write_text(json.dumps(fingerprint, indent=2))
    benchmark = {
        "documents": len(data),
        "fold_models": len(models),
        "seconds": round(time.monotonic() - started, 3),
        "device": "cpu",
        "api_calls": 0,
        "fold_thresholds": thresholds.tolist(),
        "deployed_threshold": float(thresholds.mean()),
    }
    (REPORTS / "prediction_benchmark.json").write_text(json.dumps(benchmark, indent=2))
    print(json.dumps(benchmark, indent=2), flush=True)


def rates(data: pd.DataFrame) -> dict:
    human = data[data.label == 0]
    llm = data[data.label == 1]
    fpr = float(human.pred.mean()) if len(human) else np.nan
    tpr = float(llm.pred.mean()) if len(llm) else np.nan
    return {
        "n_human": len(human),
        "n_llm": len(llm),
        "fp": int(human.pred.sum()),
        "tp": int(llm.pred.sum()),
        "fpr": fpr,
        "tpr": tpr,
        "youden": tpr - fpr,
    }


def selected_row(scenario: str, lang: str, length_bin: str, level: str, rows: pd.DataFrame) -> dict:
    support = bool(
        (rows.n_human >= SETTINGS["minimum_calibration_per_class_fold"]).all()
        and (rows.n_llm >= SETTINGS["minimum_calibration_per_class_fold"]).all()
    )
    fpr = float(rows.fpr.mean())
    tpr = float(rows.tpr.mean())
    return {
        "scenario": scenario,
        "lang": lang,
        "length_bin": length_bin,
        "calibration_level": level,
        "fpr": fpr,
        "tpr": tpr,
        "youden": tpr - fpr,
        "n_human": int(rows.n_human.sum()),
        "n_llm": int(rows.n_llm.sum()),
        "min_human_per_model": int(rows.n_human.min()),
        "min_llm_per_model": int(rows.n_llm.min()),
        "n_models": len(rows),
        "valid": bool(
            support and np.isfinite(tpr - fpr) and tpr - fpr > SETTINGS["minimum_youden"] + 1e-12
        ),
    }


def calibrate() -> None:
    REPORTS.mkdir(exist_ok=True)
    data = pd.read_parquet(ROOT / "data/experiments/documents.parquet")
    folds = pd.read_parquet(ROOT / "data/experiments/folds.parquet")
    public = data[data.source_dataset == "public"][["id", "group_id", "label", "lang", "length"]]
    predictions = pd.read_csv(
        ROOT / "data/experiments/predictions/public_tfidf_oof.csv", dtype={"id": str}
    )
    outer = folds[folds.role == "outer"][["id", "fold"]]
    check_ids(outer.id, public.id, "Outer folds")
    check_ids(predictions.id, public.id, "OOF calibration")
    public = public.merge(outer, on="id", validate="one_to_one").merge(
        predictions, on="id", validate="one_to_one"
    )
    public["length_bin"] = length_bins(public.length)
    records = []
    thresholds = []
    for fold in range(CONFIG["outer_folds"]):
        fitted = joblib.load(ROOT / "models/classifiers" / f"fold_{fold}.joblib")
        threshold = fitted["tfidf"]["threshold"]
        thresholds.append(threshold)
        part = public[public.fold == fold]
        if not part.pred.eq(part.score >= threshold).all():
            raise ValueError(f"Predictions disagree with the threshold for fold {fold}")
        train_val = data[
            data.id.isin(folds[(folds.fold == fold) & folds.role.isin(["train", "val"])].id)
        ]
        if part.group_id.isin(train_val.group_id).any():
            raise ValueError(f"Calibration overlaps with training or validation in fold {fold}")
        for lang in SETTINGS["languages"]:
            language = part[part.lang == lang]
            records.append(
                {
                    "fold": fold,
                    "lang": lang,
                    "length_bin": "all",
                    "level": "lang",
                    "threshold": threshold,
                    **rates(language),
                }
            )
            for length_bin in SETTINGS["length_names"]:
                subset = language[language.length_bin == length_bin]
                records.append(
                    {
                        "fold": fold,
                        "lang": lang,
                        "length_bin": length_bin,
                        "level": "lang_length",
                        "threshold": threshold,
                        **rates(subset),
                    }
                )
    frame = pd.DataFrame(records)
    frame.to_csv(REPORTS / "calibration_folds.csv", index=False)
    selected = []
    for lang in SETTINGS["languages"]:
        language = frame[(frame.lang == lang) & (frame.level == "lang")]
        for length_bin in SETTINGS["length_names"]:
            detailed = frame[(frame.lang == lang) & (frame.length_bin == length_bin)]
            usable = (
                detailed.n_human >= SETTINGS["minimum_calibration_per_class_fold"]
            ).all() and (detailed.n_llm >= SETTINGS["minimum_calibration_per_class_fold"]).all()
            chosen = detailed if usable else language
            selected.append(
                selected_row(
                    "public_lang_length",
                    lang,
                    length_bin,
                    "lang_length" if usable else "lang_fallback",
                    chosen,
                )
            )
            selected.append(selected_row("public_lang_only", lang, length_bin, "lang", language))
    own = pd.read_parquet(ROOT / "data/processed/test.parquet")
    own_predictions = pd.read_csv(
        ROOT / "data/experiments/predictions/paired_test_tfidf.csv", dtype={"id": str}
    )
    check_ids(own_predictions.id, own.id, "Paired test calibration")
    own = own.merge(own_predictions, on="id", validate="one_to_one")
    threshold = float(np.mean(thresholds))
    if not own.pred.eq(own.score >= threshold).all():
        raise ValueError("Paired test predictions disagree with the selected threshold")
    own_rates = []
    for lang in SETTINGS["languages"]:
        row = {"lang": lang, "threshold": threshold, **rates(own[own.lang == lang])}
        own_rates.append(row)
        for length_bin in SETTINGS["length_names"]:
            selected.append(
                selected_row(
                    "own_test_deployed", lang, length_bin, "own_test_lang", pd.DataFrame([row])
                )
            )
    pd.DataFrame(own_rates).to_csv(REPORTS / "calibration_own_test.csv", index=False)
    pd.DataFrame(selected).to_csv(REPORTS / "calibration_selected.csv", index=False)
    public.to_csv(REPORTS / "calibration_public_reference.csv", index=False)
    summary = {
        "public_documents": len(public),
        "own_test_documents": len(own),
        "public_folds": CONFIG["outer_folds"],
        "public_primary_fallback_strata": [
            row["lang"] + ":" + row["length_bin"]
            for row in selected
            if row["scenario"] == "public_lang_length"
            and row["calibration_level"] == "lang_fallback"
        ],
        "invalid_selected_rows": sum(not row["valid"] for row in selected),
        "calibration_group_leakage": False,
    }
    (REPORTS / "calibration_audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def estimate(
    part: pd.DataFrame, scenario: str, calibration: dict, metadata: dict, strata: list[dict]
) -> dict:
    n = len(part)
    result = {
        **metadata,
        "scenario": scenario,
        "n": n,
        "small_sample": n < SETTINGS["small_domain_n"],
    }
    if not n:
        return {
            **result,
            "raw_share": np.nan,
            "raw_vote_share": np.nan,
            "deployed_raw_share": np.nan,
            "corrected_unbounded": np.nan,
            "corrected_share": np.nan,
            "calibration_coverage": 0.0,
            "calibration_status": "no_data",
        }
    weighted_p = 0.0
    weighted_fpr = 0.0
    weighted_tpr = 0.0
    coverage = 0.0
    fallback = 0.0
    negative = 0.0
    above_one = 0.0
    for (lang, length_bin), subset in part.groupby(["lang", "length_bin"]):
        row = calibration[(scenario, lang, length_bin)]
        weight = len(subset) / n
        q = (
            float(subset.pred.mean())
            if scenario == "own_test_deployed"
            else float(subset.vote_fraction.mean())
        )
        value = (q - row["fpr"]) / row["youden"] if row["valid"] else np.nan
        if row["valid"]:
            weighted_p += weight * value
            weighted_fpr += weight * row["fpr"]
            weighted_tpr += weight * row["tpr"]
            coverage += weight
            negative += weight * (value < 0)
            above_one += weight * (value > 1)
        fallback += weight * (row["calibration_level"] == "lang_fallback")
        strata.append(
            {
                **metadata,
                "scenario": scenario,
                "stratum_lang": lang,
                "length_bin": length_bin,
                "n": len(subset),
                "weight": weight,
                "raw_share": q,
                "fpr": row["fpr"],
                "tpr": row["tpr"],
                "youden": row["youden"],
                "calibration_level": row["calibration_level"],
                "calibration_n_human": row["n_human"],
                "calibration_n_llm": row["n_llm"],
                "calibration_valid": row["valid"],
                "corrected_unbounded": value,
            }
        )
    valid = abs(coverage - 1) < 1e-10
    if not valid:
        weighted_p = np.nan
        status = "invalid_calibration"
    elif weighted_p < 0:
        status = "clipped_below_zero"
    elif weighted_p > 1:
        status = "clipped_above_one"
    elif negative + above_one > 0:
        status = "strata_outside_range"
    else:
        status = "within_range"
    return {
        **result,
        "raw_share": float(part.pred.mean())
        if scenario == "own_test_deployed"
        else float(part.vote_fraction.mean()),
        "raw_vote_share": float(part.vote_fraction.mean()),
        "deployed_raw_share": float(part.pred.mean()),
        "positive_votes": int(part.positive_votes.sum()),
        "vote_denominator": n * CONFIG["outer_folds"],
        "deployed_positive_documents": int(part.pred.sum()),
        "corrected_unbounded": weighted_p,
        "corrected_share": float(np.clip(weighted_p, 0, 1)) if valid else np.nan,
        "expected_all_human_positive_share": weighted_fpr if valid else np.nan,
        "weighted_tpr": weighted_tpr if valid else np.nan,
        "calibration_coverage": coverage,
        "fallback_share": fallback,
        "negative_strata_share": negative,
        "above_one_strata_share": above_one,
        "calibration_status": status,
    }


def estimate_shares() -> None:
    data = pd.read_parquet(FOLDER / "predictions.parquet")
    data["length_bin"] = length_bins(data.length)
    frame = pd.read_csv(REPORTS / "calibration_selected.csv")
    calibration = {
        (row["scenario"], row["lang"], row["length_bin"]): row for row in frame.to_dict("records")
    }
    domains = (
        data.groupby("domain")
        .size()
        .rename("n")
        .reset_index()
        .sort_values(["n", "domain"], ascending=[False, True])
        .head(SETTINGS["top_domains"])
    )
    domains["rank"] = range(1, len(domains) + 1)
    domains.to_csv(REPORTS / "domain_selection.csv", index=False)
    groups = []
    for (year, lang), part in data.groupby(["year", "lang"]):
        groups.append(
            ({"slice": "year_lang", "year": int(year), "lang": lang, "domain": "all"}, part)
        )
    for year, part in data.groupby("year"):
        groups.append(({"slice": "year", "year": int(year), "lang": "all", "domain": "all"}, part))
    for lang, part in data.groupby("lang"):
        groups.append(({"slice": "lang", "year": None, "lang": lang, "domain": "all"}, part))
    groups.append(({"slice": "overall", "year": None, "lang": "all", "domain": "all"}, data))
    for domain in domains.domain:
        subset = data[data.domain == domain]
        groups.append(({"slice": "domain", "year": None, "lang": "all", "domain": domain}, subset))
        for year in SETTINGS["years"]:
            for lang in SETTINGS["languages"]:
                part = subset[(subset.year == year) & (subset.lang == lang)]
                groups.append(
                    (
                        {"slice": "domain_year_lang", "year": year, "lang": lang, "domain": domain},
                        part,
                    )
                )
    early = data[data.year <= SETTINGS["pre_chatgpt_last_year"]]
    for lang, part in early.groupby("lang"):
        groups.append(({"slice": "pre_chatgpt", "year": None, "lang": lang, "domain": "all"}, part))
    groups.append(({"slice": "pre_chatgpt", "year": None, "lang": "all", "domain": "all"}, early))
    records = []
    strata = []
    scenarios = [SETTINGS["primary_scenario"]] + SETTINGS["sensitivity_scenarios"]
    for metadata, part in groups:
        for scenario in scenarios:
            records.append(estimate(part, scenario, calibration, metadata, strata))
    result = pd.DataFrame(records)
    equal_languages = []
    for (year, scenario), part in result[result.slice == "year_lang"].groupby(["year", "scenario"]):
        value = (
            float(part.corrected_unbounded.mean())
            if part.corrected_unbounded.notna().all()
            else np.nan
        )
        equal_languages.append(
            {
                "slice": "year_equal_languages",
                "year": year,
                "lang": "equal_en_ru",
                "domain": "all",
                "scenario": scenario,
                "n": int(part.n.sum()),
                "raw_share": float(part.raw_share.mean()),
                "deployed_raw_share": float(part.deployed_raw_share.mean()),
                "corrected_unbounded": value,
                "corrected_share": float(np.clip(value, 0, 1)),
                "calibration_coverage": float(part.calibration_coverage.mean()),
                "fallback_share": float(part.fallback_share.mean()),
                "small_sample": False,
                "calibration_status": "equal_language_weights",
            }
        )
    result = pd.concat([result, pd.DataFrame(equal_languages)], ignore_index=True)
    result.to_csv(REPORTS / "estimates_all.csv", index=False)
    pd.DataFrame(strata).to_csv(REPORTS / "estimation_strata.csv", index=False)
    primary = result[result.scenario == SETTINGS["primary_scenario"]]
    for name in ["year_lang", "domain"]:
        primary[primary.slice == name].to_csv(REPORTS / f"{name}.csv", index=False)
    export = primary[primary.slice.isin(["year_lang", "domain_year_lang"])].copy()
    export = export.rename(columns={"n": "n_docs"})
    export["year"] = export.year.astype(int)
    export["ci_low"] = np.nan
    export["ci_high"] = np.nan
    export[
        ["year", "lang", "domain", "n_docs", "raw_share", "corrected_share", "ci_low", "ci_high"]
    ].to_csv(REPORTS / "cc_share.csv", index=False)
    sanity = result[result.slice == "pre_chatgpt"].copy()
    sanity["positive_share_minus_expected_fpr"] = (
        sanity.raw_share - sanity.expected_all_human_positive_share
    )
    sanity.to_csv(REPORTS / "sanity_check.csv", index=False)
    yearly_sanity = result[
        (result.slice == "year_lang") & (result.year <= SETTINGS["pre_chatgpt_last_year"])
    ].copy()
    yearly_sanity["positive_share_minus_expected_fpr"] = (
        yearly_sanity.raw_share - yearly_sanity.expected_all_human_positive_share
    )
    yearly_sanity.to_csv(REPORTS / "sanity_by_year.csv", index=False)
    summary = {
        "documents": len(data),
        "domains": int(data.domain.nunique()),
        "top_domains": len(domains),
        "domain_n_min": int(domains.n.min()),
        "domain_n_max": int(domains.n.max()),
        "primary_estimates": len(primary),
        "missing_domain_year_language_cells": int(
            ((primary.slice == "domain_year_lang") & primary.n.eq(0)).sum()
        ),
        "invalid_nonempty_primary_estimates": int(
            ((primary.n > 0) & primary.corrected_share.isna()).sum()
        ),
        "confidence_intervals": False,
        "api_calls": 0,
    }
    (REPORTS / "estimation_audit.json").write_text(json.dumps(summary, indent=2))
    print(
        primary[primary.slice == "year_lang"][
            [
                "year",
                "lang",
                "n",
                "raw_share",
                "corrected_unbounded",
                "corrected_share",
                "fallback_share",
            ]
        ].to_string(index=False)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["predict", "calibrate", "estimate", "all"], default="all", nargs="?"
    )
    args = parser.parse_args()
    if args.step in ["predict", "all"]:
        score_crawl()
    if args.step in ["calibrate", "all"]:
        calibrate()
    if args.step in ["estimate", "all"]:
        estimate_shares()


if __name__ == "__main__":
    main()
