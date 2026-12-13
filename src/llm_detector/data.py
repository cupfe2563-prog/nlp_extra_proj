from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path

import pandas as pd
import requests
from datasketch import MinHash, MinHashLSH
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from llm_detector.config import DATA_CONFIG as CONFIG
from llm_detector.config import ROOT
from llm_detector.text import canonical_url, clean_format, domain, language, normalize, text_hash
from llm_detector.utils import verify_sha256

RAW = ROOT / "data/raw"


def get(url: str, params: dict | None = None) -> requests.Response:
    for attempt in range(8):
        try:
            response = requests.get(url, params=params, timeout=60)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 7:
                raise
            time.sleep(min(30, 2 ** (attempt + 1)))
    raise RuntimeError("Download retries exhausted")


def download(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temporary.open("wb") as file:
            for block in response.iter_content(1024 * 1024):
                file.write(block)
    temporary.replace(path)


def official(*, evaluation_only: bool = False) -> None:
    files = {
        "baseline_tfidf.py": "1NWXi8sbgwRXDnueYGLT0CTf9kIcUnM70",
        "evaluate.py": "1uf9wDR3-wEVNeTAYisf-PrF6I9HpM0Dc",
        "sample_input.jsonl": "1n4SSQ0urwCAgPcroT7mgaU-LyWPRY9PH",
        "sample_predictions.csv": "1azFx9IMaHEizs8E22a6PBA0Ln-mYRcJc",
        "public.parquet": "1nviTR4MK5eZL5CbjhAd1VVQbhaeLHBWk",
    }
    checksums = {
        "baseline_tfidf.py": "2e429bacbde94fafe1e6a30c8b1f97631f3f6805be807903b3d2ffb6bcb47c10",
        "evaluate.py": "7b9b3e690fc76c4cb515ac1b1e89d462c532aef6cdb701aac9ace7b4ed608570",
        "sample_input.jsonl": "8d1d1cddf06efc9ffc474e92b90440255ef9bfe2a95a3184ce1fd99cba20e1b7",
        "sample_predictions.csv": "1f3513dc2567e90a0e4401b1a0e9bc7f86871358e8a7273f28a78340c9fc03df",
        "public.parquet": "00ac2e5e4f4941e6c81376557e1fad03df5c867fe8c4114728b833f97f911007",
    }
    for name, file_id in files.items():
        if evaluation_only and name not in ("public.parquet", "evaluate.py"):
            continue
        url = f"https://drive.google.com/uc?export=download&id={file_id}"
        path = RAW / "official" / name
        download(url, path)
        verify_sha256(path, checksums[name])
        print("Скачан", name, flush=True)


def russian() -> None:
    revision = CONFIG["fineweb2_revision"]
    url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/{revision}/data/rus_Cyrl/test/000_00000.parquet"
    path = RAW / "external/fineweb2_ru_test.parquet"
    download(url, path)
    verify_sha256(path, "b26be652265af931e203a7e8a40d249217b672b78a40243b144b0f447a674178")
    print("Скачан русский FineWeb-2", flush=True)


def english(cached_only: bool = False) -> None:
    repo = "HuggingFaceFW/fineweb"
    metadata = get(f"https://huggingface.co/api/datasets/{repo}").json()
    if metadata["sha"] != CONFIG["fineweb_revision"]:
        raise RuntimeError("FineWeb обновился, проверьте версию перед сбором")
    cache = RAW / "external/fineweb_en_pages"
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    queries = json.loads((ROOT / "configs/english_sampling.json").read_text())
    for query in queries:
        name = query["dump"]
        offset = query["offset"]
        path = cache / f"{name}_{offset}.json"
        if not path.exists():
            if cached_only:
                raise FileNotFoundError(path)
            params = {
                "dataset": repo,
                "config": name,
                "split": "train",
                "offset": offset,
                "length": query["requested"],
            }
            page = get("https://datasets-server.huggingface.co/rows", params).json()
            path.write_text(json.dumps(page, ensure_ascii=False), encoding="utf-8")
        page = json.loads(path.read_text())
        for item in page["rows"]:
            if not item["truncated_cells"]:
                row = item["row"]
                row["viewer_row_idx"] = item["row_idx"]
                rows.append(row)
    after = get(f"https://huggingface.co/api/datasets/{repo}").json()
    if after["sha"] != metadata["sha"]:
        raise RuntimeError("Версия FineWeb изменилась во время загрузки")
    pd.DataFrame(rows).to_parquet(RAW / "external/fineweb_en.parquet", index=False)
    print("Собран английский срез:", len(rows), flush=True)


def cards() -> None:
    for name, revision in [
        ("fineweb", CONFIG["fineweb_revision"]),
        ("fineweb-2", CONFIG["fineweb2_revision"]),
    ]:
        url = f"https://huggingface.co/datasets/HuggingFaceFW/{name}/resolve/{revision}/README.md"
        download(url, RAW / "external" / f"{name}_README.md")


def download_data(cached_only: bool = False) -> None:
    (ROOT / "reports/data").mkdir(parents=True, exist_ok=True)
    official()
    russian()
    english(cached_only)
    cards()
    records = []
    for path in sorted(RAW.rglob("*")):
        if path.is_file() and path.suffix != ".part":
            records.append(
                {
                    "path": str(path.relative_to(ROOT)),
                    "bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    (ROOT / "reports/data/raw_manifest.json").write_text(
        json.dumps(records, indent=2), encoding="utf-8"
    )


OUTPUT = ROOT / "data/processed"


def find(parent: list[int], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def group_documents(data: pd.DataFrame, report_name: str = "duplicate_links.csv") -> pd.DataFrame:
    parent = list(range(len(data)))
    seen_text = {}
    seen_url = {}
    shingle_sets = {}
    lsh = MinHashLSH(threshold=0.8, num_perm=64)
    links = []
    for index, row in data.iterrows():
        for value, seen, reason in [
            (row.text_hash, seen_text, "exact_text"),
            (row.canonical_url, seen_url, "url"),
        ]:
            if not value:
                continue
            if value in seen:
                previous = seen[value]
                parent[find(parent, index)] = find(parent, previous)
                links.append({"id1": row.id, "id2": data.iloc[previous].id, "reason": reason})
            else:
                seen[value] = index
        if seen_text[row.text_hash] != index:
            continue
        words = re.findall(r"\w+", normalize(row.text))
        if len(words) < 20:
            continue
        shingles = set()
        for start in range(len(words) - 4):
            value = " ".join(words[start : start + 5]).encode()
            shingles.add(hashlib.blake2b(value, digest_size=8).digest())
        fingerprint = MinHash(num_perm=64, seed=CONFIG["seed"])
        fingerprint.update_batch(list(shingles))
        for key in lsh.query(fingerprint):
            previous = int(key)
            other = shingle_sets[previous]
            similarity = len(shingles & other) / len(shingles | other)
            if similarity >= 0.85:
                parent[find(parent, index)] = find(parent, previous)
                links.append(
                    {
                        "id1": row.id,
                        "id2": data.iloc[previous].id,
                        "reason": "near_duplicate",
                        "jaccard": similarity,
                    }
                )
        lsh.insert(str(index), fingerprint)
        shingle_sets[index] = shingles
        if index % 2000 == 0:
            print("Проверена дедупликация:", index, flush=True)
    identifiers = {}
    for index, row in data.iterrows():
        root = find(parent, index)
        identifiers[root] = min(identifiers.get(root, row.id), row.id)
    data["group_id"] = [
        "g_" + hashlib.sha256(identifiers[find(parent, i)].encode()).hexdigest()[:20]
        for i in range(len(data))
    ]
    pd.DataFrame(links, columns=["id1", "id2", "reason", "jaccard"]).to_csv(
        ROOT / "reports" / (report_name if "/" in report_name else "data/" + report_name),
        index=False,
    )
    return data


def read_web() -> pd.DataFrame:
    russian = pd.read_parquet(ROOT / "data/raw/external/fineweb2_ru_test.parquet")
    russian["lang"] = "ru"
    russian["source"] = "fineweb-2/rus_Cyrl/test"
    english = pd.read_parquet(ROOT / "data/raw/external/fineweb_en.parquet")
    english["lang"] = "en"
    english["source"] = "fineweb"
    columns = ["id", "text", "url", "date", "dump", "lang", "source", "language_score"]
    web = pd.concat([russian[columns], english[columns]], ignore_index=True)
    web["original_id"] = web.id
    web["id"] = [
        "web_" + hashlib.sha256((row.source + row.id).encode()).hexdigest()[:24]
        for row in web.itertuples()
    ]
    web["year"] = web.date.str[:4].astype(int)
    web["length"] = web.text.str.len()
    web["domain"] = web.url.map(domain)
    web["text_hash"] = web.text.map(text_hash)
    web["canonical_url"] = web.url.map(canonical_url)
    web = web[web.year.isin(CONFIG["years"])]
    web = web.drop_duplicates(["year", "text_hash"]).drop_duplicates(["year", "canonical_url"])
    parts = []
    for _, part in web.groupby(["year", "lang"]):
        parts.append(part.sample(n=min(len(part), 1800), random_state=CONFIG["seed"]))
    return pd.concat(parts, ignore_index=True)


def choose_sources(web: pd.DataFrame, public_groups: set[str]) -> pd.DataFrame:
    candidates = web[(web.year < 2022) & (~web.group_id.isin(public_groups))].copy()
    candidates = candidates[
        candidates.length.between(CONFIG["min_source_chars"], CONFIG["max_source_chars"])
    ]
    candidates = candidates[candidates.language_score >= 0.9]
    candidates = candidates[candidates.text.map(language) == candidates.lang]
    candidates = candidates[
        ~candidates.text.str.contains(r"https?://|<html|<script", regex=True, case=False)
    ]
    candidates = candidates.drop_duplicates("group_id")
    modes = ["rewrite", "topic", "continue", "summary"]
    sources = []
    for lang in ["en", "ru"]:
        part = candidates[candidates.lang == lang].sample(frac=1, random_state=CONFIG["seed"])
        domains = {}
        chosen = []
        for row in part.to_dict("records"):
            if domains.get(row["domain"], 0) >= 2:
                continue
            domains[row["domain"]] = domains.get(row["domain"], 0) + 1
            chosen.append(row)
            if len(chosen) == CONFIG["pairs_per_language"]:
                break
        if len(chosen) < CONFIG["pairs_per_language"]:
            raise ValueError(f"Недостаточно источников для языка {lang}: найдено {len(chosen)}")
        order = list(range(len(chosen)))
        random.Random(CONFIG["seed"]).shuffle(order)
        split_map = {}
        for rank, index in enumerate(order):
            fraction = rank / len(order)
            split_map[index] = "train" if fraction < 0.7 else "val" if fraction < 0.85 else "test"
        for index, row in enumerate(chosen):
            row["mode"] = modes[index % 4]
            row["generator"] = CONFIG["generators"][(index // 4) % 3]["name"]
            row["split"] = split_map[index]
            row["source_id"] = row["id"]
            row["source_text"] = row["text"]
            if row["mode"] == "continue":
                position = row["text"].find(" ", int(len(row["text"]) * 0.3))
                row["prefix"] = row["text"][:position].strip()
                row["text"] = row["text"][position:].strip()
            else:
                row["prefix"] = ""
            if row["mode"] == "summary":
                position = row["text"].find(" ", int(len(row["text"]) * 0.7))
                row["text"] = row["text"][:position].strip()
            row["topic"] = re.split(r"[\n.!?]", row["source_text"], maxsplit=1)[0].strip()[:200]
            row["target_chars"] = len(row["text"])
            sources.append(row)
    return pd.DataFrame(sources)


def public_pages() -> pd.DataFrame:
    public = pd.read_parquet(ROOT / "data/raw/official/public.parquet")
    public["source"] = "official_public"
    public["text_hash"] = public.text.map(text_hash)
    public["canonical_url"] = public.url.map(canonical_url)
    public["domain"] = public.url.map(domain)
    return public


def prepare_sources() -> None:
    (ROOT / "reports/data").mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    public = public_pages()
    web = read_web()
    combined = group_documents(pd.concat([public, web], ignore_index=True))
    public = combined[combined.source == "official_public"].copy()
    public["label"] = public.label.astype(int)
    public["length"] = public.length.astype(int)
    public["role"] = "public_validation"
    public.to_parquet(OUTPUT / "public_grouped.parquet", index=False)
    web = combined[combined.source != "official_public"].copy()
    web["year"] = web.year.astype(int)
    public_groups = set(public.group_id)
    sources = choose_sources(web, public_groups)
    sources.to_parquet(OUTPUT / "generation_sources.parquet", index=False)
    human = sources.copy()
    human["id"] = "human_" + human.source_id
    human["label"] = 0
    human["generator"] = "human"
    human["generator_family"] = "human"
    human["generation_type"] = "original"
    human["label_basis"] = "crawl_before_2022_assumption"
    human["length"] = human.text.str.len()
    human["text_hash"] = human.text.map(text_hash)
    human.to_parquet(OUTPUT / "human.parquet", index=False)
    excluded = set(sources.group_id) | public_groups
    cc = web[~web.group_id.isin(excluded)].copy()
    parts = []
    for _, part in cc.groupby(["year", "lang"]):
        parts.append(
            part.sample(n=min(CONFIG["cc_docs_per_year"], len(part)), random_state=CONFIG["seed"])
        )
    cc = pd.concat(parts, ignore_index=True)
    cc["label"] = pd.array([pd.NA] * len(cc), dtype="Int64")
    cc["role"] = "cc_unlabeled"
    cc.to_parquet(OUTPUT / "cc_unlabeled.parquet", index=False)
    cc.groupby(["year", "lang"]).size().rename("n_docs").to_csv(
        ROOT / "reports/data/cc_coverage.csv"
    )
    cc.domain.value_counts().head(20).rename_axis("domain").rename("n_docs").to_csv(
        ROOT / "reports/data/top_domains.csv"
    )
    print("Human:", len(human), "CC:", len(cc), "Public:", len(public), flush=True)


def format_features(data: pd.DataFrame) -> pd.DataFrame:
    result = pd.DataFrame(index=data.index)
    result["length"] = data.text.str.len()
    result["lines"] = data.text.str.count("\n") + 1
    result["headings"] = data.text.map(lambda text: len(re.findall(r"(?m)^\s*#{1,6}\s", text)))
    result["lists"] = data.text.map(
        lambda text: len(re.findall(r"(?m)^\s*(?:[-*+]\s|\d+[.)]\s)", text))
    )
    result["code"] = data.text.str.count("```")
    result["lang"] = data.lang
    return result


def validate_pairs(corpus: pd.DataFrame, public_groups: set) -> None:
    """Check that the remaining pairs are complete and independent of public data."""
    if not corpus.id.is_unique or not corpus.text_hash.is_unique:
        raise ValueError("Повторяющиеся ID или тексты в корпусе пар")
    pairs = corpus.groupby("source_id")
    counts = pairs.label.value_counts().unstack(fill_value=0)
    if set(counts.columns) != {0, 1} or not counts.eq(1).all().all():
        raise ValueError("Для каждого источника нужны один оригинал и одна генерация")
    if pairs.lang.nunique().ne(1).any():
        raise ValueError("Язык генерации отличается от языка оригинала")
    if corpus.groupby("group_id").split.nunique().gt(1).any():
        raise ValueError("Связанные страницы попали в разные части корпуса")
    if corpus.group_id.isin(public_groups).any():
        raise ValueError("Корпус пар пересекается с публичными данными")


def audit_corpus() -> None:
    (ROOT / "reports/data").mkdir(parents=True, exist_ok=True)
    human = pd.read_parquet(OUTPUT / "human.parquet")
    sources = pd.read_parquet(OUTPUT / "generation_sources.parquet")
    accepted = pd.read_parquet(ROOT / "data/generated/accepted.parquet")
    generated = accepted.merge(
        sources.drop(columns=["text", "id", "length", "label"]),
        on=["source_id", "generator"],
        validate="one_to_one",
    )
    if len(generated) != len(sources) or len(accepted) != len(sources):
        raise ValueError("Expected one generation per source and assigned model")
    generated["id"] = "llm_" + generated.source_id
    generated["label"] = 1
    generated["generator_family"] = generated.generator.map(
        {model["name"]: model["family"] for model in CONFIG["generators"]}
    )
    generated["length"] = generated.text.str.len()
    generated["label_basis"] = "api_model_generation"
    generated["generation_type"] = generated["pair_type"] = generated["mode"]
    human["pair_type"] = human["mode"]
    columns = [
        "id",
        "text",
        "label",
        "generator",
        "generator_family",
        "lang",
        "length",
        "source_id",
        "group_id",
        "url",
        "domain",
        "source",
        "date",
        "year",
        "split",
        "generation_type",
        "pair_type",
        "label_basis",
    ]
    corpus = pd.concat([human[columns], generated[columns]], ignore_index=True)
    raw_corpus = corpus.copy()
    corpus["text"] = corpus.text.map(clean_format)
    corpus["role"] = "paired_corpus"
    public = pd.read_parquet(OUTPUT / "public_grouped.parquet")
    public["role"] = "public_validation"
    cc = pd.read_parquet(OUTPUT / "cc_unlabeled.parquet")
    cc["role"] = "cc_unlabeled"
    all_data = pd.concat([public, corpus, cc], ignore_index=True)
    all_data["text_hash"] = all_data.text.map(text_hash)
    all_data["canonical_url"] = all_data.url.map(canonical_url)
    all_data = group_documents(all_data, "final_duplicate_links.csv")
    public_groups = set(all_data[all_data.role == "public_validation"].group_id)
    corpus = all_data[all_data.role == "paired_corpus"].copy()
    excluded = corpus[corpus.group_id.isin(public_groups)].source_id.tolist()
    duplicate_hashes = corpus[corpus.text_hash.duplicated(keep=False)].text_hash
    excluded += corpus[corpus.text_hash.isin(duplicate_hashes)].source_id.tolist()
    corpus = corpus[~corpus.source_id.isin(excluded)].copy()
    for group_id, part in corpus.groupby("group_id"):
        if part.split.nunique() > 1:
            value = int(group_id.removeprefix("g_")[:8], 16) % 100
            split = "train" if value < 70 else "val" if value < 85 else "test"
            corpus.loc[part.index, "split"] = split
    corpus["label"] = corpus.label.astype(int)
    corpus["length"] = corpus.text.str.len()
    corpus["year"] = corpus.year.astype(int)
    corpus = corpus[columns + ["text_hash"]].reset_index(drop=True)
    validate_pairs(corpus, public_groups)
    corpus.to_parquet(OUTPUT / "corpus.parquet", index=False)
    corpus[corpus.split == "test"].to_parquet(OUTPUT / "test.parquet", index=False)
    cc = all_data[all_data.role == "cc_unlabeled"].copy()
    cc = cc[~cc.group_id.isin(set(corpus.group_id) | public_groups)]
    cc["year"] = cc.year.astype(int)
    cc.to_parquet(OUTPUT / "cc_unlabeled.parquet", index=False)
    public_final = all_data[all_data.role == "public_validation"].copy()
    public_final["label"] = public_final.label.astype(int)
    public_final["length"] = public_final.length.astype(int)
    public_final.to_parquet(OUTPUT / "public_grouped.parquet", index=False)
    x = format_features(corpus)
    numeric = ["length", "lines", "headings", "lists", "code"]
    preprocessing = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            ("lang", OneHotEncoder(handle_unknown="ignore"), ["lang"]),
        ]
    )
    model = make_pipeline(
        preprocessing, LogisticRegression(random_state=CONFIG["seed"], max_iter=1000)
    )
    train = corpus.split == "train"
    val = corpus.split == "val"
    model.fit(x[train], corpus.loc[train, "label"])
    scores = model.predict_proba(x[val])[:, 1]
    diagnostic_auc = float(roc_auc_score(corpus.loc[val, "label"], scores))
    joined = corpus[corpus.label == 0][["source_id", "length"]].merge(
        corpus[corpus.label == 1][["source_id", "length"]],
        on="source_id",
        suffixes=("_human", "_llm"),
    )
    ratios = joined.length_llm / joined.length_human
    distribution_gaps = {}
    for column in ["lang", "domain", "source_id", "pair_type"]:
        human_frequency = corpus[corpus.label == 0][column].value_counts(normalize=True)
        llm_frequency = corpus[corpus.label == 1][column].value_counts(normalize=True)
        difference = human_frequency.subtract(llm_frequency, fill_value=0)
        distribution_gaps[column] = float(difference.abs().sum() / 2)
    summary = {
        "documents": len(corpus),
        "pairs": int(corpus.source_id.nunique()),
        "expected_pairs": len(sources),
        "excluded_source_ids": sorted(set(excluded)),
        "by_label": {str(k): int(v) for k, v in corpus.label.value_counts().items()},
        "by_language": {str(k): int(v) for k, v in corpus.lang.value_counts().items()},
        "by_generator": {str(k): int(v) for k, v in corpus.generator.value_counts().items()},
        "by_split": {str(k): int(v) for k, v in corpus.split.value_counts().items()},
        "families": sorted(corpus[corpus.label == 1].generator_family.unique().tolist()),
        "generation_types": sorted(corpus[corpus.label == 1].generation_type.unique().tolist()),
        "confounder_total_variation": distribution_gaps,
        "length_ratio": ratios.describe().to_dict(),
        "length_ks_statistic": float(
            ks_2samp(corpus[corpus.label == 0].length, corpus[corpus.label == 1].length).statistic
        ),
        "metadata_only_validation_roc_auc": diagnostic_auc,
        "metadata_diagnostic_features": list(x.columns),
        "cc_documents": len(cc),
        "group_leakage": False,
        "status": "complete" if not excluded else "partial",
    }
    (ROOT / "reports/data/data_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    raw_corpus = raw_corpus[raw_corpus.id.isin(corpus.id)]
    for name, data in [("corpus", corpus), ("corpus_raw", raw_corpus), ("public", public)]:
        measurements = format_features(data)
        measurements["label"] = data.label
        measurements.groupby("label")[numeric].agg(["mean", "median", "min", "max"]).to_csv(
            ROOT / "reports/data" / f"{name}_confounders.csv"
        )
    corpus.groupby(["split", "label", "lang", "generator", "pair_type"]).size().rename(
        "n_docs"
    ).to_csv(ROOT / "reports/data/corpus_counts.csv")
    cc.groupby(["year", "lang"]).size().rename("n_docs").to_csv(
        ROOT / "reports/data/cc_coverage.csv"
    )
    cc.domain.value_counts().head(20).rename_axis("domain").rename("n_docs").to_csv(
        ROOT / "reports/data/top_domains.csv"
    )
    manifest = []
    for path in sorted(OUTPUT.glob("*.parquet")):
        manifest.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (ROOT / "reports/data/processed_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["official", "download", "prepare", "audit"])
    parser.add_argument("--cached-only", action="store_true")
    args = parser.parse_args()
    if args.step == "official":
        official(evaluation_only=True)
        if (OUTPUT / "public_grouped.parquet").exists():
            return
        OUTPUT.mkdir(parents=True, exist_ok=True)
        (ROOT / "reports/data").mkdir(parents=True, exist_ok=True)
        public = group_documents(public_pages(), "duplicate_links.csv")
        public.to_parquet(OUTPUT / "public_grouped.parquet", index=False)
    elif args.step == "download":
        download_data(args.cached_only)
    elif args.step == "prepare":
        prepare_sources()
    else:
        audit_corpus()


if __name__ == "__main__":
    main()
