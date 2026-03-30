from __future__ import annotations

import json
import random
from pathlib import Path

from nl_news_lora.db import connect, fetch_labeled, init_db
from nl_news_lora.schema import INSTRUCTION, build_user_content
from nl_news_lora.settings import settings


def row_to_example(row) -> dict:
    title = row["title"] or ""
    summary = row["summary"] or ""
    return {
        "instruction": INSTRUCTION,
        "input": build_user_content(title, summary),
        "output": row["label_json"],
    }


def export_splits(
    *,
    db_path: Path | None = None,
    out_dir: Path | None = None,
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> tuple[int, int, int]:
    """
    Write train.jsonl, val.jsonl, test.jsonl from labeled rows.
    Returns counts (train, val, test).
    """
    db = db_path or (settings.project_root / settings.database_path)
    out = out_dir or (settings.project_root / settings.processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    conn = connect(db)
    init_db(conn)
    rows = fetch_labeled(conn)
    conn.close()

    examples = [row_to_example(r) for r in rows]
    if not examples:
        raise SystemExit("No labeled rows in database. Run: nl-news-lora label")

    rng = random.Random(seed)
    rng.shuffle(examples)
    n = len(examples)
    if n == 1:
        train_e, val_e, test_e = examples, [], []
    elif n == 2:
        train_e, val_e, test_e = [examples[0]], [], [examples[1]]
    else:
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        n_test = n - n_train - n_val
        if n_test < 1:
            n_test = 1
            n_train = max(1, n - n_val - n_test)
        if n_train + n_val + n_test > n:
            n_train = n - n_val - n_test
        train_e = examples[:n_train]
        val_e = examples[n_train : n_train + n_val]
        test_e = examples[n_train + n_val : n_train + n_val + n_test]

    def write(path: Path, items: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    write(out / "train.jsonl", train_e)
    write(out / "val.jsonl", val_e)
    write(out / "test.jsonl", test_e)
    return len(train_e), len(val_e), len(test_e)


def write_seed_jsonl(path: Path) -> int:
    """Write minimal seed JSONL from built-in examples (for smoke train)."""
    from nl_news_lora.label import seed_examples

    path.parent.mkdir(parents=True, exist_ok=True)
    examples = seed_examples()
    with path.open("w", encoding="utf-8") as f:
        for item in examples:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    return len(examples)
