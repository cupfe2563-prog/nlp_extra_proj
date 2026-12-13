from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from datetime import datetime, timezone

import pandas as pd
import requests

from llm_detector.config import ROBUSTNESS_CONFIG as SETTINGS
from llm_detector.config import ROBUSTNESS_DATA as FOLDER
from llm_detector.config import ROBUSTNESS_REPORTS as REPORTS
from llm_detector.config import ROOT
from llm_detector.data import group_documents
from llm_detector.text import canonical_url, input_hash, language, prepare_text, text_hash
from llm_detector.utils import check_ids

SITES = {
    "forum_en": "meta.stackoverflow",
    "forum_ru": "ru.meta.stackoverflow",
    "qa_en": "english",
    "qa_ru": "rus",
    "code_en": "stackoverflow",
    "code_ru": "ru.stackoverflow",
}


def plain_text(text: str) -> str:
    text = re.sub(r"</(?:p|div|pre|li|jats:p|jats:title)>|<br\s*/?>", "\n", text)
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def containment_audit(old: pd.DataFrame, sources: pd.DataFrame) -> None:
    def grams(text: str) -> set:
        words = re.findall(r"\w+", text.lower())
        return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}

    candidates = [(row.id, grams(row.text)) for row in sources.itertuples()]
    best = {identifier: {"containment": 0.0, "old_id": ""} for identifier, _ in candidates}
    for row in old.itertuples():
        other = grams(row.text)
        for identifier, shingles in candidates:
            value = len(shingles & other) / max(1, len(shingles))
            if value > best[identifier]["containment"]:
                best[identifier] = {"containment": value, "old_id": row.id}
    for identifier, match in best.items():
        if match["containment"] >= 0.8:
            raise ValueError(f"{identifier} overlaps with existing document {match['old_id']}")
    (REPORTS / "containment_audit.json").write_text(json.dumps(best, indent=2))


def fetch(name: str, url: str, params: dict | None) -> dict:
    path = ROOT / "data/raw/robustness" / f"{name}.json"
    if not path.exists():
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        result = response.json()
        if "error_id" in result:
            raise RuntimeError(f"{name}: {result.get('error_message', result['error_id'])}")
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    return json.loads(path.read_text())


def russian_science() -> list[dict]:
    policy_path = ROOT / "data/raw/robustness/science_ru_license.html"
    if not policy_path.exists():
        response = requests.get("https://fundamental-research.ru/page/policy", timeout=40)
        response.raise_for_status()
        policy_path.write_text(response.text, encoding="utf-8")
    if "creativecommons.org/licenses/by/4.0" not in policy_path.read_text():
        raise ValueError(f"CC BY 4.0 license missing from {policy_path}")
    records = []
    for identifier in [42665, 42666, 42667, 42668]:
        path = ROOT / "data/raw/robustness" / f"science_ru_{identifier}.html"
        url = f"https://fundamental-research.ru/article/view?id={identifier}"
        if not path.exists():
            response = requests.get(url, timeout=40)
            response.raise_for_status()
            path.write_text(response.text, encoding="utf-8")
        markup = path.read_text()
        items = [
            json.loads(value)
            for value in re.findall(
                r'<script[^>]*type="application/ld\+json"[^>]*>(.*?)</script>', markup, re.S
            )
        ]
        article = next(value for value in items if value.get("@type") == "ScholarlyArticle")
        date = article["datePublished"][:10]
        record = {
            "abstract": article["description"],
            "URL": url,
            "DOI": f"10.17513/fr.{identifier}",
            "title": [article["headline"]],
            "author": [{"family": person["name"]} for person in article.get("author", [])],
            "published": {"date-parts": [[int(value) for value in date.split("-")]]},
            "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}],
        }
        records.append(record)
    path = ROOT / "data/raw/robustness/science_ru_publisher.json"
    path.write_text(
        json.dumps(
            {
                "message": {"items": records},
                "license_source": "https://fundamental-research.ru/page/policy",
                "selection_issue": "https://fundamental-research.ru/ru/issue/view?id=785",
            },
            ensure_ascii=False,
        )
    )
    return records


def source_record(name: str, item: dict) -> dict | None:
    genre, lang = name.split("_")[:2]
    if genre == "science":
        text = plain_text(item["abstract"])
        url = item["URL"]
        key = item["DOI"]
        publication = (
            item.get("published") or item.get("published-print") or item.get("published-online")
        )
        if publication is None:
            return None
        date = publication["date-parts"][0]
        date = "-".join(str(value).zfill(2) for value in date)
        license_urls = [row["URL"] for row in item.get("license", [])]
        licenses = [value for value in license_urls if "/by/" in value or "/by-sa/" in value]
        if not licenses:
            return None
        license_name = licenses[0]
        author = "; ".join(
            " ".join([person.get("given", ""), person.get("family", "")]).strip()
            for person in item.get("author", [])
        )
        title = " ".join(item.get("title", []))
        code_fraction = 0.0
    else:
        if item.get("last_edit_date", 0) >= 1640995200:
            return None
        text = plain_text(item["body"])
        body_code = re.findall(r"<pre[^>]*>(.*?)</pre>", item["body"], re.S)
        if genre == "code" and not body_code:
            return None
        if genre == "qa" and body_code:
            return None
        code_fraction = sum(len(plain_text(value)) for value in body_code) / max(1, len(text))
        if genre == "code" and code_fraction < 0.05:
            return None
        host = (
            SITES[name] + ".com"
            if "stackoverflow" in SITES[name]
            else SITES[name] + ".stackexchange.com"
        )
        url = item.get("link") or f"https://{host}/a/{item['answer_id']}"
        key = SITES[name] + ":" + str(item.get("answer_id", item["question_id"]))
        date = datetime.fromtimestamp(item["creation_date"], timezone.utc).date().isoformat()
        license_name = item.get("content_license", "")
        author = html.unescape(item.get("owner", {}).get("display_name", "unknown"))
        title = html.unescape(item.get("title", ""))
    if language(text) != lang or len(text) < SETTINGS["source_min_chars"] or int(date[:4]) >= 2022:
        return None
    if len(text) > SETTINGS["source_max_chars"]:
        text = text[: SETTINGS["source_max_chars"]].rsplit(" ", 1)[0]
    identifier = "ood_human_" + hashlib.sha256(key.encode()).hexdigest()[:20]
    return {
        "id": identifier,
        "source_id": identifier,
        "group_id": "ood_group_" + identifier,
        "text": text,
        "raw_text": text,
        "label": 0,
        "lang": lang,
        "genre": genre,
        "variant": "ood_human",
        "generator": "human",
        "url": url,
        "source_key": key,
        "author": author,
        "title": title,
        "date": date,
        "license": license_name,
        "code_fraction_raw": code_fraction,
        "label_basis": "published_before_2022",
        "raw_file": name + ".json",
    }


def collect_sources() -> None:
    FOLDER.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    (ROOT / "data/raw/robustness").mkdir(exist_ok=True)
    records = []
    raw_files = []
    for name, site in SITES.items():
        endpoint = "questions" if name.startswith("forum") else "answers"
        params = {
            "site": site,
            "pagesize": 100,
            "fromdate": 1514764800,
            "todate": 1640995199,
            "sort": "votes",
            "order": "desc",
            "filter": "withbody",
        }
        if endpoint == "questions":
            params["tagged"] = "обсуждение" if name.endswith("ru") else "discussion"
        obj = fetch(name, "https://api.stackexchange.com/2.3/" + endpoint, params)
        records.extend(
            record for item in obj["items"] if (record := source_record(name, item)) is not None
        )
        raw_files.append(name + ".json")
    obj = fetch(
        "science_en",
        "https://api.crossref.org/prefixes/10.1371/works",
        {
            "filter": "from-pub-date:2018-01-01,until-pub-date:2021-12-31,has-abstract:true",
            "rows": 50,
        },
    )
    records.extend(
        record
        for item in obj["message"]["items"]
        if (record := source_record("science_en", item)) is not None
    )
    records.extend(
        record
        for item in russian_science()
        if (record := source_record("science_ru_publisher", item)) is not None
    )
    raw_files.extend(["science_en.json", "science_ru_publisher.json"])
    raw_files.append("science_ru_license.html")
    raw_files.extend(
        [f"science_ru_{identifier}.html" for identifier in [42665, 42666, 42667, 42668]]
    )
    candidates = pd.DataFrame(records).drop_duplicates("source_key").sort_values("source_key")
    plan_path = ROOT / "configs/robustness_sources.json"
    if plan_path.exists():
        selected = json.loads(plan_path.read_text())
        sources = candidates[candidates.id.isin(selected)].copy()
        check_ids(sources.id, pd.Series(selected), "Robustness sources")
    else:
        sources = (
            candidates.groupby(["genre", "lang"], sort=True)
            .head(SETTINGS["ood_pairs_per_genre_language"])
            .copy()
        )
    counts = sources.groupby(["genre", "lang"]).size()
    if len(counts) != 8 or counts.ne(SETTINGS["ood_pairs_per_genre_language"]).any():
        raise ValueError(f"Incomplete genre and language coverage: {counts.to_dict()}")
    if not plan_path.exists():
        plan_path.write_text(json.dumps(sources.id.tolist(), indent=2))
    old = pd.concat(
        [
            pd.read_parquet(ROOT / "data/processed/public_grouped.parquet"),
            pd.read_parquet(ROOT / "data/processed/corpus.parquet"),
        ],
        ignore_index=True,
    )
    old = old[["id", "text", "url"]].copy()
    old["text"] = old.text.map(prepare_text)
    old["role"] = "old"
    sources["role"] = "ood"
    combined = pd.concat([old, sources[["id", "text", "url", "role"]]], ignore_index=True)
    combined["text"] = combined.text.map(prepare_text)
    combined["text_hash"] = combined.text.map(text_hash)
    combined["canonical_url"] = combined.url.map(canonical_url)
    combined = group_documents(combined, "robustness/source_duplicates.csv")
    new = combined[combined.role == "ood"]
    if new.group_id.isin(combined.loc[combined.role == "old", "group_id"]).any():
        raise ValueError("New sources overlap with the original datasets")
    if not new.group_id.is_unique:
        raise ValueError("Duplicate sources in the robustness set")
    sources["text"] = sources.text.map(prepare_text)
    containment_audit(old, sources)
    sources["length"] = sources.text.str.len()
    sources.to_parquet(FOLDER / "ood_sources.parquet", index=False)
    manifest = []
    for name in sorted(set(raw_files)):
        path = ROOT / "data/raw/robustness" / name
        manifest.append(
            {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (REPORTS / "source_manifest.json").write_text(json.dumps(manifest, indent=2))
    sources.drop(columns=["text", "raw_text"]).to_csv(
        REPORTS / "source_attribution.csv", index=False
    )
    print(sources.groupby(["genre", "lang"]).size().to_string(), flush=True)


def prepare_variants() -> None:
    own = pd.read_parquet(ROOT / "data/processed/corpus.parquet", filters=[("split", "=", "test")])
    own["variant"] = "original"
    own["genre"] = "web"
    own["parent_id"] = own.id
    own["original_generator"] = own.generator
    own["raw_text"] = own.text
    generated = pd.read_parquet(FOLDER / "generated.parquet")
    sources = pd.read_parquet(FOLDER / "ood_sources.parquet")
    planned = len(sources)
    variants = {"paraphrase": 1, "human_rewrite": 0, "human_proofread": 0}
    unknown = set(generated.variant) - variants.keys() - {"ood_rewrite"}
    if unknown:
        raise ValueError(f"Unknown text transformations: {unknown}")
    for variant, label in variants.items():
        parents = generated.loc[generated.variant == variant, "parent_id"]
        check_ids(parents, own.loc[own.label == label, "id"], variant)
    rewrites = generated[generated.variant == "ood_rewrite"]
    sources = sources[sources.id.isin(rewrites.parent_id)].copy()
    check_ids(rewrites.parent_id, sources.id, "Other genres")
    sources["parent_id"] = sources.id
    sources["original_generator"] = "human"
    attribution = sources.set_index("id")
    for column in ["license", "author", "date", "raw_file"]:
        generated["source_" + column] = generated.parent_id.map(attribution[column])
    records = []
    for row in own.to_dict("records"):
        text = prepare_text(row["text"])
        size = SETTINGS["short_chars"]
        starts = {
            "prefix": 0,
            "middle": max(0, (len(text) - size) // 2),
            "suffix": max(0, len(text) - size),
        }
        for position in SETTINGS["short_cut_points"]:
            start = starts[position]
            records.append(
                {
                    **row,
                    "id": "short_" + position + "_" + row["id"],
                    "variant": "short_" + position,
                    "text": text[start : start + size],
                }
            )
    data = pd.concat([own, generated, sources, pd.DataFrame(records)], ignore_index=True)
    data["text"] = data.text.map(prepare_text)
    data["length"] = data.text.str.len()
    data["input_hash"] = data.text.map(input_hash)
    data["label"] = data.label.astype(int)
    data = data.sort_values("id").reset_index(drop=True)
    if not data.id.is_unique:
        raise ValueError("Duplicate IDs in robustness documents")
    old = pd.read_parquet(ROOT / "data/experiments/documents.parquet")
    train_groups = set(
        old[(old.source_dataset == "public") | old.own_split.isin(["train", "val"])].group_id
    )
    if data.group_id.isin(train_groups).any():
        raise ValueError("Robustness data shares groups with training or validation")
    if data.loc[data.variant != "original", "id"].isin(old.id).any():
        raise ValueError("A transformed document reuses an existing ID")
    data.to_parquet(FOLDER / "documents.parquet", index=False)
    data.groupby(["variant", "genre", "lang", "label"]).size().rename("n").to_csv(
        REPORTS / "counts.csv"
    )
    generated.groupby(["variant", "genre", "lang", "generator"]).size().rename("n").to_csv(
        REPORTS / "generator_counts.csv"
    )
    summary = {
        "documents": len(data),
        "sources": data.group_id.nunique(),
        "variants": data.variant.value_counts().to_dict(),
        "training_group_overlap": False,
        "planned_ood_sources": planned,
        "new_ood_sources": len(sources),
        "excluded_ood_sources": planned - len(sources),
        "api_generated": len(generated),
    }
    (REPORTS / "data_audit.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["sources", "prepare"])
    args = parser.parse_args()
    if args.step == "sources":
        collect_sources()
    else:
        prepare_variants()


if __name__ == "__main__":
    main()
