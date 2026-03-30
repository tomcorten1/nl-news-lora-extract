from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nl_news_lora.label import RECOMMENDED_LABEL_LIMIT
from nl_news_lora.settings import settings


def main() -> None:
    parser = argparse.ArgumentParser(prog="nl-news-lora", description="NL RSS → LoRA JSON extraction")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="Fetch RSS feeds into SQLite")
    p_ingest.add_argument("--feeds", type=Path, default=None, help="Path to feeds.yaml")
    p_ingest.add_argument("--db", type=Path, default=None, help="SQLite path")

    p_label = sub.add_parser("label", help="Label unlabeled rows (Ollama or fallback)")
    p_label.add_argument(
        "--limit",
        type=int,
        default=RECOMMENDED_LABEL_LIMIT,
        help=f"Max items to label (default: {RECOMMENDED_LABEL_LIMIT}, aanbevolen voor betere kwaliteit)",
    )
    p_label.add_argument("--no-ollama", action="store_true", help="Use rule-based fallback only")
    p_label.add_argument("--strict", action="store_true", help="Do not fallback on Ollama failure")
    p_label.add_argument("--db", type=Path, default=None)

    p_export = sub.add_parser("export", help="Split labeled rows to train/val/test JSONL")
    p_export.add_argument("--db", type=Path, default=None)
    p_export.add_argument("--out", type=Path, default=None)
    p_export.add_argument("--seed", type=int, default=42)

    p_seed = sub.add_parser("seed-jsonl", help="Write tiny seed JSONL for smoke training")
    p_seed.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path (default: data/processed/train.jsonl)",
    )

    p_train = sub.add_parser("train", help="LoRA SFT (requires pip install -e '.[train]')")
    p_train.add_argument("--train", type=Path, default=None)
    p_train.add_argument("--val", type=Path, default=None)
    p_train.add_argument("--output", type=Path, default=None)
    p_train.add_argument("--epochs", type=float, default=1.0)
    p_train.add_argument("--batch-size", type=int, default=2)

    p_eval = sub.add_parser("eval", help="Evaluate on test.jsonl")
    p_eval.add_argument("--test", type=Path, default=None)
    p_eval.add_argument("--adapter", type=Path, default=None)
    p_eval.add_argument("--limit", type=int, default=None)

    p_serve = sub.add_parser("serve", help="FastAPI inference on :8010")
    p_serve.add_argument("--port", type=int, default=8010)

    args = parser.parse_args()

    if args.cmd == "ingest":
        from nl_news_lora.ingest import run_ingest

        ins, _ = run_ingest(feeds_yaml=args.feeds, db_path=args.db)
        print(f"Inserted {ins} new items")

    elif args.cmd == "label":
        from nl_news_lora.label import label_unlabeled

        ok, fail = label_unlabeled(
            limit=args.limit,
            use_ollama=not args.no_ollama,
            fallback=not args.strict,
            db_path=args.db,
        )
        print(f"Labeled {ok}, failed {fail}")

    elif args.cmd == "export":
        from nl_news_lora.export_jsonl import export_splits

        tr, va, te = export_splits(
            db_path=args.db,
            out_dir=args.out,
            seed=args.seed,
        )
        print(f"Wrote train={tr}, val={va}, test={te}")

    elif args.cmd == "seed-jsonl":
        from nl_news_lora.export_jsonl import write_seed_jsonl

        out = args.out or (settings.project_root / settings.processed_dir / "train.jsonl")
        n = write_seed_jsonl(out)
        # duplicate to val/test minimal for trainer
        import shutil

        processed = out.parent
        shutil.copy(out, processed / "val.jsonl")
        shutil.copy(out, processed / "test.jsonl")
        print(f"Wrote {n} lines to {out} (and copied to val/test for smoke)")

    elif args.cmd == "train":
        from nl_news_lora.train_sft import run_train

        run_train(
            train_path=args.train,
            val_path=args.val,
            output_dir=args.output,
            epochs=args.epochs,
            batch_size=args.batch_size,
        )

    elif args.cmd == "eval":
        from nl_news_lora.eval_run import run_eval

        run_eval(test_path=args.test, adapter_path=args.adapter, limit=args.limit)

    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run(
            "nl_news_lora.api:app",
            host="127.0.0.1",
            port=args.port,
            reload=False,
        )
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
