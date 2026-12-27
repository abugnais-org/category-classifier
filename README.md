# Category Classifier API

A FastAPI-based microservice that classifies text queries (e.g., user search terms) into high-level categories — clothes, electronics, books, furniture, food — using local sentence embeddings (`all-MiniLM-L6-v2`). The query is embedded and compared (cosine similarity) against a short description embedding for each category.

## Run Locally

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --reload
```

The embedding model is loaded once at startup (downloaded on first run), not at import time.

## Run with Docker

```bash
docker build -t category-classifier .
docker run -p 8000:8000 -v classifier-data:/app/data category-classifier
```

The `/app/data` volume holds the SQLite database so seeded taxonomy and logged queries survive container restarts.

The image pre-downloads the embedding model at build time and runs as a non-root user.

## API Endpoints

- `GET /health` — `{"status": "ok", "model_loaded": true}` once the model is ready
- `GET /categories` — list of category names
- `POST /classify` — single query
- `POST /classify/batch` — multiple queries (max 100)

### Example

```bash
curl -X POST http://localhost:8000/classify -H "Content-Type: application/json" -d '{"query": "red hoodie", "top_n": 2}'
# [{"category": "clothes", "score": 0.52}, {"category": "furniture", "score": 0.17}]

curl -X POST http://localhost:8000/classify/batch -H "Content-Type: application/json" -d '{"queries": ["laptop", "banana bread"]}'
```

Scores are cosine similarities in `[-1, 1]`, sorted descending. `top_n` must be between 1 and the number of categories (5); blank queries are rejected with `422`. If the best score is below the confidence threshold (0.20), a single `unknown` result is returned instead of a forced category.

## Database

SQLite via SQLAlchemy (`DATABASE_URL` env var, default `sqlite:///./category_classifier.db`).
Tables:

- `categories` / `category_exemplars` — the taxonomy. Seeded from `app/categories.py` when the table is empty and loaded at startup; after seeding, edits to `categories.py` have no effect until the database is reset. There is no admin API yet — manage rows via SQL.
- `query_logs` — one row per classified query (batch requests share a `batch_id`): query text, top_n, threshold, model name, latency, and the returned results as JSON. Disable with `QUERY_LOG_ENABLED=false` (note: query text is stored as-is — treat the DB accordingly).
- `eval_examples` — the golden evaluation set, seeded from `evaluation/dataset.jsonl` when empty.

## Tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests use a fake encoder and dependency overrides, so they run without downloading the model or installing torch.

## Evaluation

`evaluation/dataset.jsonl` is a golden set of 151 in-scope queries (30 per category) plus 20 out-of-scope queries that should be rejected as `unknown`. Run it with the real model:

```bash
pip install -r requirements.txt
python -m evaluation.evaluate --verbose
```

It exits non-zero if overall accuracy drops below 0.85, any category below 0.70, or unknown-rejection below 0.70. Add `--from-db` to load the taxonomy and examples from the database instead of code/JSONL. CI runs it as a separate job (against a throwaway seeded SQLite DB). Latest measured results (threshold 0.20): **94.7% overall** (books 96.7%, clothes 100%, electronics 90.3%, food 100%, furniture 86.7%) and **90% unknown rejection**.

Each category is described by several exemplar phrases in `app/categories.py`; a query's category score is its best cosine similarity over that category's exemplars.

## Powered by

- [FastAPI](https://fastapi.tiangolo.com/)
- [SentenceTransformers](https://www.sbert.net/)
