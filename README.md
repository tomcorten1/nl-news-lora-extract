# NL news → LoRA JSON extraction (hobby POC)

Open **RSS-feeds** (default: NOS + NU.nl) worden opgehaald, in **SQLite** gezet, gelabeld naar een vast **JSON-schema** (Nederlands), vervolgens **LoRA fine-tune** (Hugging Face + PEFT + TRL) op een klein instructiemodel, met **evaluatie** op een testset en **FastAPI**-inference. Als er geen adapter geladen kan worden, geeft `POST /extract` **503** terug.

## Vereisten

- Python 3.11+
- Optioneel: **Ollama** voor kwalitatieve labels (`nl-news-lora label`); zonder Ollama wordt een eenvoudige rule-based fallback gebruikt.
- Training: `pip install -e ".[train]"` (PyTorch, transformers, peft, trl). Op **Apple Silicon** wordt **MPS** gebruikt als beschikbaar.

## Installatie

```bash
cd nl-news-lora-extract
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[train]"
```

Optioneel: `export HF_TOKEN=...` voor hogere Hugging Face rate limits bij model-download.

## Feed-config

[`config/feeds.yaml`](config/feeds.yaml) bevat de standaard RSS-URL’s. Pas aan indien een feed wijzigt (zie “feed health” in je eigen checks).

## Workflow

### 1. Ingest (RSS → SQLite)

```bash
nl-news-lora ingest
```

Schrijft naar `data/news.db` (tabel `items`, dedupe op `url`).

### 2. Labelen

Met **Ollama** (aanbevolen voor trainbare kwaliteit; fallback bij parse-fout):

```bash
ollama pull llama3.2   # eenmalig; zwaarder model (bv. llama3.1:8b) geeft vaak betere labels als je RAM toelaat
nl-news-lora label     # standaard: tot 400 ongelabelde items (zie onder)
```

Standaard is `--limit` **400**: dat is de ingestelde **minimumgrootte** om de LoRA-kwaliteit merkbaar te verbeteren ten opzichte van een smoke-run. Meer mag (`--limit 600`), mits je genoeg rijen in de database hebt.

Alleen regel-gebaseerde labels (lager kwaliteit, geen taalmodel):

```bash
nl-news-lora label --no-ollama --limit 400
```

### 3. JSONL-export (train / val / test)

```bash
nl-news-lora export
```

Schrijft `data/processed/train.jsonl`, `val.jsonl`, `test.jsonl`.

**Snelle smoke-run zonder DB:** alleen ingebouwde minivoorbeelden:

```bash
nl-news-lora seed-jsonl
```

### 4. Training (LoRA)

```bash
nl-news-lora train --epochs 2 --batch-size 2
```

Na een grotere dataset: **2–3 epochs** en iets grotere batch (indien geheugen het toelaat) is een goed startpunt; bij overfitting `epochs` verlagen.

Adapter en tokenizer worden opgeslagen onder `artifacts/lora_adapter/`. Standaard basismodel: `Qwen/Qwen2.5-0.5B-Instruct` (via env `BASE_MODEL` te overschrijven in `.env`).

### 5. Evaluatie

```bash
nl-news-lora eval
```

Rapporteert o.a. JSON-parse rate en eenvoudige veld-overlap met de gold labels in `test.jsonl`.

### 6. API

```bash
nl-news-lora serve --port 8010
```

- `GET http://127.0.0.1:8010/health`
- `POST http://127.0.0.1:8010/extract` met body `{"text": "Titel: ...\n\nSamenvatting: ..."}` (of vrije tekst).

Als `artifacts/lora_adapter/` ontbreekt of laden faalt: **503** met uitleg in `detail`.

## JSON-schema

Zie [`src/nl_news_lora/schema.py`](src/nl_news_lora/schema.py): o.a. `onderwerp`, `locatie`, `datum_iso`, `actoren`, `kern_feiten`, `categorie`.

## Kwaliteit verbeteren

**Waarom:** een LoRA-adapter leert van je **trainingslabels**. Twee synthetische voorbeelden (`seed-jsonl`) zijn alleen voor rooktests; voor merkbaar betere output heb je **veel voorbeelden** en **goede JSON-labels** nodig.

| Richtlijn | Advies |
|-----------|--------|
| Datasetgrootte | **Minimaal ~400** gelabelde artikelen (standaard `label --limit`); **500–800** is een sterkere band als je tijd en rekenkracht hebben. |
| Labels | Gebruik **Ollama** met een capabel model (`OLLAMA_MODEL`, bv. `llama3.2` of groter). Het label-prompt staat in [`schema.py`](src/nl_news_lora/schema.py) (`OLLAMA_LABEL_SYSTEM_PROMPT`). |
| Feed-datums | `published_at` uit de RSS wordt meegegeven zodat `datum_iso` beter gevuld kan worden. |
| Niet genoeg items? | Draai `ingest` vaker (nieuwe koppen in de feeds) of voeg feeds toe in `config/feeds.yaml`. |

### Commando’s (volledige pijplijn testen)

Vanuit de projectmap, met venv geactiveerd en Ollama draaiend:

```bash
# 1) Data binnenhalen (herhaal later voor meer items)
nl-news-lora ingest

# 2) Labelen met taalmodel (400 stuks, of --limit 600)
nl-news-lora label

# 3) Train/val/test JSONL
nl-news-lora export

# 4) LoRA trainen
nl-news-lora train --epochs 2 --batch-size 2

# 5) Metrieken op testset
nl-news-lora eval

# 6) API
nl-news-lora serve --port 8010
```

**Snel testen na trainen** (zelfde artikelstructuur als bij inferentie):

```bash
curl -s -X POST http://127.0.0.1:8010/extract \
  -H "Content-Type: application/json" \
  -d "{\"text\":\"Titel: Voorbeeld\\n\\nSamenvatting: Korte tekst.\"}"
```

## Juridisch / gebruik

RSS-inhoud blijft eigendom van de uitgevers; dit project is bedoeld voor **onderzoek en portfolio**. Gebruik geen feeds voor productie zonder hun voorwaarden te respecteren.

## Testen (kort)

1. `pip install -e ".[train]"`
2. `nl-news-lora seed-jsonl`
3. `nl-news-lora train --epochs 1 --batch-size 1`
4. `nl-news-lora eval --limit 2`
5. `nl-news-lora serve` en `curl -s -X POST http://127.0.0.1:8010/extract -H "Content-Type: application/json" -d '{"text":"Titel: Test\n\nSamenvatting: Korte test."}'` — antwoord bevat `extracted` (JSON) en `raw`.

## Licentie

MIT (code). Derde partijen (nieuwsbronnen, modellen) onder hun eigen licenties.
