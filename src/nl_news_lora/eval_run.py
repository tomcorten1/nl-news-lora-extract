from __future__ import annotations

import json
from pathlib import Path

from nl_news_lora.inference import extract_from_text, load_model_for_inference, try_parse
from nl_news_lora.schema import validate_keys
from nl_news_lora.settings import settings


def _norm_str(s: str) -> str:
    return " ".join(s.lower().split())


def field_score(pred: dict, gold: dict) -> dict[str, float]:
    """Simple overlap metrics per field."""
    out: dict[str, float] = {}
    for k in gold:
        if k not in pred:
            out[k] = 0.0
            continue
        if k == "actoren":
            g, p = set(gold[k]), set(pred.get(k, []))
            if not g and not p:
                out[k] = 1.0
            elif not g or not p:
                out[k] = 0.0
            else:
                out[k] = len(g & p) / len(g | p)
        else:
            out[k] = 1.0 if _norm_str(str(pred[k])) == _norm_str(str(gold[k])) else 0.0
    return out


def run_eval(
    *,
    test_path: Path | None = None,
    adapter_path: Path | None = None,
    limit: int | None = None,
) -> None:
    test_path = test_path or (settings.project_root / settings.processed_dir / "test.jsonl")
    if not test_path.is_file():
        raise SystemExit(f"Missing {test_path}. Run nl-news-lora export first.")

    model, tokenizer = load_model_for_inference(adapter_path=adapter_path)

    parse_ok = 0
    key_ok = 0
    n = 0
    field_totals: dict[str, list[float]] = {}

    with test_path.open(encoding="utf-8") as f:
        for line in f:
            if limit is not None and n >= limit:
                break
            row = json.loads(line)
            n += 1
            inp = row["input"]
            gold_raw = row["output"]
            gold = json.loads(gold_raw)
            raw = extract_from_text(model, tokenizer, inp)
            try:
                pred = try_parse(raw)
                parse_ok += 1
            except Exception:
                print(f"[fail parse] id={n} raw={raw[:200]!r}")
                continue
            if validate_keys(pred):
                key_ok += 1
            fs = field_score(pred, gold)
            for k, v in fs.items():
                field_totals.setdefault(k, []).append(v)

    print(f"Examples: {n}")
    print(f"JSON parse rate: {parse_ok / max(n, 1):.3f}")
    print(f"Schema key match rate: {key_ok / max(n, 1):.3f}")
    for k, vals in sorted(field_totals.items()):
        avg = sum(vals) / max(len(vals), 1)
        print(f"  Field {k} avg: {avg:.3f}")
