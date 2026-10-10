# NL news → LoRA JSON extraction (hobby POC)

Open **RSS feeds** (default: NOS + NU.nl) are fetched, stored in **SQLite**, labelled against a fixed **JSON schema** (Dutch), then used for a **LoRA fine-tune** (Hugging Face + PEFT + TRL) of a small instruction model, with **evaluation** on a test set and **FastAPI** inference. If no adapter can be loaded, `POST /extract` returns **503**.

## Status

The full pipeline (ingest, labelling, export, LoRA training, evaluation, API) is implemented. **Evaluation results are a TODO:** no metrics from a full-size run have been recorded in this repository yet. `nl-news-lora eval` prints the JSON parse rate, schema key match rate and per-field overlap scores; these will be added here once a run on a properly sized labelled dataset is done.

## Requirements

- Python 3.11+
- Optional: **Ollama** for higher-quality labels (`nl-news-lora label`); without Ollama a simple rule-based fallback is used.
- Training: `pip install -e ".[train]"` (PyTorch, transformers, peft, trl). On **Apple Silicon**, **MPS** is used when available.

## Installation

```bash
cd nl-news-lora-extract
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[train]"
```

Optional: `export HF_TOKEN=...` for higher Hugging Face rate limits when downloading models.

## Feed config

[`config/feeds.yaml`](config/feeds.yaml) contains the default RSS URLs. Update it if a feed changes (see "feed health" in your own checks).

## Workflow

### 1. Ingest (RSS → SQLite)

```bash
nl-news-lora ingest
```

Writes to `data/news.db` (table `items`, deduplicated on `url`).

### 2. Labelling

With **Ollama** (recommended for trainable quality; falls back on parse errors):

```bash
ollama pull llama3.2   # one-off; a heavier model (e.g. llama3.1:8b) often gives better labels if your RAM allows
nl-news-lora label     # default: up to 400 unlabelled items (see below)
```

The default `--limit` is **400**: this is the configured **minimum size** for a noticeable improvement in LoRA quality compared to a smoke run. More is fine (`--limit 600`), as long as you have enough rows in the database.

Rule-based labels only (lower quality, no language model):

```bash
nl-news-lora label --no-ollama --limit 400
```

### 3. JSONL export (train / val / test)

```bash
nl-news-lora export
```

Writes `data/processed/train.jsonl`, `val.jsonl`, `test.jsonl`.

**Quick smoke run without a DB:** built-in mini examples only:

```bash
nl-news-lora seed-jsonl
```

### 4. Training (LoRA)

```bash
nl-news-lora train --epochs 2 --batch-size 2
```

With a larger dataset, **2–3 epochs** and a slightly larger batch (if memory allows) is a good starting point; lower `epochs` if you see overfitting.

The adapter and tokenizer are saved under `artifacts/lora_adapter/`. Default base model: `Qwen/Qwen2.5-0.5B-Instruct` (override via env `BASE_MODEL` in `.env`).

### 5. Evaluation

```bash
nl-news-lora eval
```

Reports, among other things, the JSON parse rate and simple field overlap with the gold labels in `test.jsonl`.

### 6. API

```bash
nl-news-lora serve --port 8010
```

- `GET http://127.0.0.1:8010/health`
- `POST http://127.0.0.1:8010/extract` with body `{"text": "Titel: ...\n\nSamenvatting: ..."}` (or free text).

If `artifacts/lora_adapter/` is missing or fails to load: **503** with an explanation in `detail`.

## JSON schema

See [`src/nl_news_lora/schema.py`](src/nl_news_lora/schema.py): fields include `onderwerp` (topic), `locatie` (location), `datum_iso` (ISO date), `actoren` (actors), `kern_feiten` (key facts), `categorie` (category).

## Improving quality

**Why:** a LoRA adapter learns from your **training labels**. The two synthetic examples (`seed-jsonl`) are only for smoke tests; for noticeably better output you need **many examples** and **good JSON labels**.

| Guideline | Advice |
|-----------|--------|
| Dataset size | **At least ~400** labelled articles (default `label --limit`); **500–800** is a stronger range if you have the time and compute. |
| Labels | Use **Ollama** with a capable model (`OLLAMA_MODEL`, e.g. `llama3.2` or larger). The labelling prompt is in [`schema.py`](src/nl_news_lora/schema.py) (`OLLAMA_LABEL_SYSTEM_PROMPT`). |
| Feed dates | `published_at` from the RSS feed is passed along so that `datum_iso` can be filled in more reliably. |
| Not enough items? | Run `ingest` more often (new headlines appear in the feeds) or add feeds in `config/feeds.yaml`. |

### Commands (test the full pipeline)

From the project directory, with the venv activated and Ollama running:

```bash
# 1) Fetch data (repeat later for more items)
nl-news-lora ingest

# 2) Label with a language model (400 items, or --limit 600)
nl-news-lora label

# 3) Train/val/test JSONL
nl-news-lora export

# 4) Train LoRA
nl-news-lora train --epochs 2 --batch-size 2

# 5) Metrics on the test set
nl-news-lora eval

# 6) API
nl-news-lora serve --port 8010
```

**Quick test after training** (same article structure as used at inference):

```bash
curl -s -X POST http://127.0.0.1:8010/extract \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Titel: Voorbeeld\\n\\nSamenvatting: Korte tekst.\"}"
```

## Legal / usage

RSS content remains the property of the publishers; this project is intended for **research and portfolio** purposes. Do not use the feeds in production without respecting their terms.

## Testing (short)

1. `pip install -e ".[train]"`
2. `nl-news-lora seed-jsonl`
3. `nl-news-lora train --epochs 1 --batch-size 1`
4. `nl-news-lora eval --limit 2`
5. `nl-news-lora serve` and `curl -s -X POST http://127.0.0.1:8010/extract -H "Content-Type: application/json" -d '{"text":"Titel: Test\n\nSamenvatting: Korte test."}'` — the response contains `extracted` (JSON) and `raw`.

## License

MIT (code). Third parties (news sources, models) are under their own licenses.
