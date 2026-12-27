import json

import pytest

from app.database import (Category, EvalExample, QueryLog, init_db,
                          load_taxonomy, log_classification, make_engine,
                          make_session_factory)


@pytest.fixture
def session_factory(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        "\n".join(json.dumps(row) for row in [
            {"query": "red hoodie", "expected": "clothes"},
            {"query": "what is the weather", "expected": "unknown"},
        ]),
        encoding="utf-8",
    )
    engine = make_engine("sqlite://")
    factory = make_session_factory(engine)
    init_db(factory, dataset_path=dataset)
    return factory


def test_init_db_seeds_categories_and_eval_examples(session_factory):
    with session_factory() as session:
        taxonomy = load_taxonomy(session)
        assert list(taxonomy.keys()) == [c.name for c in session.query(Category).order_by(Category.id).all()]
        assert all(len(exemplars) >= 1 for exemplars in taxonomy.values())
        assert "food" in taxonomy

        examples = session.query(EvalExample).order_by(EvalExample.id).all()
        assert [(e.query, e.expected) for e in examples] == [
            ("red hoodie", "clothes"),
            ("what is the weather", "unknown"),
        ]


def test_init_db_is_idempotent(session_factory):
    # A second init (e.g. next startup) must not duplicate seed data, and
    # must not replace an already-seeded eval table.
    init_db(session_factory)
    init_db(session_factory)

    with session_factory() as session:
        assert session.query(Category).count() == len(
            __import__("app.categories", fromlist=["CATEGORIES"]).CATEGORIES
        )
        assert session.query(EvalExample).count() == 2


def test_init_db_seeds_default_dataset():
    factory = make_session_factory(make_engine("sqlite://"))
    init_db(factory)

    with factory() as session:
        assert session.query(EvalExample).count() == 171


def test_log_classification_persists_row(session_factory):
    with session_factory() as session:
        log_classification(
            session,
            query="red hoodie",
            top_n=2,
            threshold=0.2,
            model_name="fake-model",
            latency_ms=12.5,
            results=[{"category": "clothes", "score": 0.52}],
            batch_id="batch-1",
        )
        rows = session.query(QueryLog).all()

    assert len(rows) == 1
    row = rows[0]
    assert row.query == "red hoodie"
    assert row.top_n == 2
    assert row.model_name == "fake-model"
    assert row.batch_id == "batch-1"
    assert row.results == [{"category": "clothes", "score": 0.52}]
    assert row.created_at is not None
