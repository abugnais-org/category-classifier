import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from sqlalchemy.orm import Session

from app.categories import CATEGORIES
from app.database import SessionLocal, get_session, init_db, load_taxonomy, log_classification
from app.classifier import CategoryClassifier
from app.models import BatchRequest, MatchResponse, QueryRequest

logger = logging.getLogger(__name__)


def get_classifier(request: Request) -> CategoryClassifier:
    return request.app.state.classifier


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create/seed the database, then load the taxonomy from it (the
    # categories.py constants are only the initial seed values) and build
    # the classifier once for the process lifetime.
    init_db()
    with SessionLocal() as session:
        taxonomy = load_taxonomy(session)
    app.state.classifier = CategoryClassifier(taxonomy)
    yield


app = FastAPI(title="Category Classifier API", lifespan=lifespan)


def _log_queries(session, queries, top_n, batch_results, latency_ms, classifier, batch_id=None):
    if os.environ.get("QUERY_LOG_ENABLED", "true").lower() == "false":
        return
    try:
        for query, result in zip(queries, batch_results):
            log_classification(
                session,
                query=query,
                top_n=top_n,
                threshold=float(getattr(classifier, "threshold", 0.0)),
                model_name=str(getattr(classifier, "model_name", "unknown")),
                latency_ms=latency_ms,
                results=[{"category": cat, "score": score} for cat, score in result],
                batch_id=batch_id,
            )
    except Exception:
        session.rollback()
        logger.exception("Failed to write query log")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_loaded": hasattr(request.app.state, "classifier")}


@app.get("/categories")
def list_categories(request: Request):
    # Category names come from the taxonomy loaded at startup; before the
    # lifespan runs (e.g. in tests) fall back to the seed constants.
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is not None:
        return classifier.category_names
    return list(CATEGORIES.keys())


@app.post("/classify", response_model=list[MatchResponse])
def classify_query(
    payload: QueryRequest,
    classifier: CategoryClassifier = Depends(get_classifier),
    session: Session = Depends(get_session),
):
    start = time.perf_counter()
    matches = classifier.classify(payload.query, payload.top_n)
    latency_ms = (time.perf_counter() - start) * 1000
    results = [{"category": cat, "score": score} for cat, score in matches]
    _log_queries(session, [payload.query], payload.top_n, [matches], latency_ms, classifier)
    return results


@app.post("/classify/batch", response_model=list[list[MatchResponse]])
def classify_batch(
    payload: BatchRequest,
    classifier: CategoryClassifier = Depends(get_classifier),
    session: Session = Depends(get_session),
):
    start = time.perf_counter()
    batch_results = classifier.classify_batch(payload.queries, payload.top_n)
    latency_ms = (time.perf_counter() - start) * 1000
    results = [
        [{"category": cat, "score": score} for cat, score in result]
        for result in batch_results
    ]
    _log_queries(
        session,
        payload.queries,
        payload.top_n,
        batch_results,
        latency_ms,
        classifier,
        batch_id=uuid.uuid4().hex,
    )
    return results
