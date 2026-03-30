from __future__ import annotations

import json

import httpx

from nl_news_lora.db import connect, fetch_unlabeled, init_db, update_label
from nl_news_lora.schema import (
    INSTRUCTION,
    OLLAMA_LABEL_SYSTEM_PROMPT,
    SCHEMA_DESCRIPTION,
    build_user_content,
    normalize_output,
)
from nl_news_lora.settings import settings


def _iso_date_from_feed(published_at: str) -> str | None:
    """Haal YYYY-MM-DD uit ISO-datetime string van de feed."""
    p = published_at.strip()
    if len(p) >= 10 and p[4] == "-" and p[7] == "-":
        return p[:10]
    return None


def _ollama_generate(prompt: str, system: str) -> str:
    url = settings.ollama_base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": settings.ollama_model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
    }
    with httpx.Client(timeout=settings.ollama_timeout_s) as client:
        r = client.post(url, json=payload)
        if r.status_code == 404:
            raise RuntimeError(
                f"Ollama model not found: {settings.ollama_model!r}. Run: ollama pull {settings.ollama_model}"
            )
        r.raise_for_status()
        data = r.json()
    msg = data.get("message") or {}
    return str(msg.get("content", "")).strip()


def _fallback_label(title: str, summary: str, published_at: str | None = None) -> str:
    """Rule-based placeholder when Ollama is unavailable (valid JSON only)."""
    cat = "overig"
    low = (title + " " + summary).lower()
    if any(x in low for x in ("sport", "wedstrijd", "voetbal", "tennis")):
        cat = "sport"
    elif any(x in low for x in ("politiek", "tweede kamer", "kabinet", "minister")):
        cat = "politiek"
    elif any(x in low for x in ("economie", "beurs", "euro", "bank")):
        cat = "economie"
    elif any(x in low for x in ("buitenland", "eu ", "europa", "amerika", "china")):
        cat = "buitenland"
    elif any(x in low for x in ("nederland", "gemeente", "provincie")):
        cat = "binnenland"

    datum = ""
    if published_at:
        datum = _iso_date_from_feed(published_at) or ""
    obj = {
        "onderwerp": title[:200] if title else "onbekend",
        "locatie": "onbekend",
        "datum_iso": datum,
        "actoren": [],
        "kern_feiten": (summary[:400] + "…") if len(summary) > 400 else summary or title,
        "categorie": cat,
    }
    return json.dumps(obj, ensure_ascii=False)


# Aanbevolen minimum voor merkbaar betere LoRA-kwaliteit (zie README).
RECOMMENDED_LABEL_LIMIT = 400


def label_unlabeled(
    *,
    limit: int | None = RECOMMENDED_LABEL_LIMIT,
    use_ollama: bool = True,
    fallback: bool = True,
    db_path=None,
) -> tuple[int, int]:
    """
    Label rows with label_json NULL.
    Returns (labeled_count, failed_count).
    """
    from pathlib import Path

    from nl_news_lora.schema import parse_json_output, validate_keys

    db = Path(db_path) if db_path else (settings.project_root / settings.database_path)
    conn = connect(db)
    init_db(conn)
    rows = fetch_unlabeled(conn, limit=limit)
    ok = 0
    failed = 0
    system = OLLAMA_LABEL_SYSTEM_PROMPT + "\n\n" + SCHEMA_DESCRIPTION.strip()
    for row in rows:
        iid = row["id"]
        title = row["title"] or ""
        summary = row["summary"] or ""
        pub = (row["published_at"] or "").strip()
        user_parts = [build_user_content(title, summary)]
        if pub:
            user_parts.append(
                f"Pubdatum van het feed-item (ISO, gebruik voor datum_iso indien nodig): {pub}"
            )
        user_parts.append("Geef alleen het JSON-object, geen andere tekst.")
        user = "\n\n".join(user_parts)
        if use_ollama:
            try:
                raw = _ollama_generate(user, system)
                out = normalize_output(raw)
                obj = parse_json_output(out)
                if not validate_keys(obj):
                    raise ValueError("invalid keys")
                if not (obj.get("datum_iso") or "").strip() and pub:
                    iso = _iso_date_from_feed(pub)
                    if iso:
                        obj["datum_iso"] = iso
                out = json.dumps(obj, ensure_ascii=False)
            except Exception:
                if fallback:
                    out = _fallback_label(title, summary, pub or None)
                else:
                    failed += 1
                    continue
        else:
            out = _fallback_label(title, summary, pub or None)
        update_label(conn, iid, out)
        ok += 1
    conn.close()
    return ok, failed


def seed_examples() -> list[dict]:
    """Hand-written NL examples for smoke tests without DB."""
    examples = [
        {
            "title": "Kabinet presenteert plannen voor klimaatwet",
            "summary": "Het demissionaire kabinet heeft nieuwe doelen voor CO2-reductie voor 2030 bekendgemaakt.",
        },
        {
            "title": "Oranje wint vriendschappelijke wedstrijd met 2-0",
            "summary": "Het Nederlands elftal versloeg de tegenstander in Amsterdam dankzij twee doelpunten in de tweede helft.",
        },
    ]
    out = []
    for ex in examples:
        body = build_user_content(ex["title"], ex["summary"])
        out.append(
            {
                "instruction": INSTRUCTION,
                "input": body,
                "output": _fallback_label(ex["title"], ex["summary"]),
            }
        )
    return out
