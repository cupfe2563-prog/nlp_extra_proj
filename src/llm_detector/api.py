"""Kilo Gateway client for optional data collection."""

import hashlib
import json
import os

import requests

from llm_detector.config import DATA_CONFIG, ROOT


def api_key() -> str:
    if key := os.getenv("KILO_API_KEY"):
        return key
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "KILO_API_KEY" and value.strip():
                return value.strip().strip("\"'")
    raise RuntimeError("Set KILO_API_KEY to request new responses")


def complete(model: str, prompt: str, seed: int, system: str = "", *, judge: bool = False) -> str:
    if not model.endswith(":free"):
        raise ValueError(f"Expected a free model, got {model}")
    messages = [{"role": "user", "content": prompt}]
    params = {} if judge else {"top_p": DATA_CONFIG["generation"]["top_p"]}
    if system:
        messages.insert(0, {"role": "system", "content": system})
        params["response_format"] = {"type": "json_object"}
    payload = dict(
        model=model,
        messages=messages,
        seed=seed,
        max_tokens=8192 if system else 4096,
        temperature=0 if judge else DATA_CONFIG["generation"]["temperature"],
        reasoning={"effort": "minimal", "exclude": True}
        if "muse" in model
        else {"enabled": False, "exclude": True},
        **params,
    )
    # A stopped run can resume without sending the same documents again.
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    path = ROOT / "data/generated/cache" / digest
    if path.exists():
        return path.read_text()
    response = requests.post(
        DATA_CONFIG["api_url"] + "/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {api_key()}"},
        timeout=(30, 240),
    )
    response.raise_for_status()
    answer = response.json()
    if answer["model"].removesuffix(":free") != model.removesuffix(":free"):
        raise ValueError(f"Unexpected model: {answer['model']}")
    choice = answer["choices"][0]
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Incomplete response: {choice['finish_reason']}")
    text = choice["message"]["content"].strip()
    if system:
        json.loads(text[text.index("{") : text.rindex("}") + 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return text


def entries(text: str, field: str, size: int) -> list[dict]:
    rows = json.loads(text[text.index("{") : text.rindex("}") + 1])[field]
    rows.sort(key=lambda row: row["i"])
    if [row["i"] for row in rows] != list(range(size)):
        raise ValueError(f"Expected one {field} entry per document")
    return rows
