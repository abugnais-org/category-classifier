import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.database import QueryLog, make_engine, make_session_factory
from app.main import app, get_classifier, get_session


class FakeClassifier:
    model_name = "fake-model"
    threshold = 0.2

    def classify(self, query, top_n=1):
        return [("clothes", 0.91), ("food", 0.42)][:top_n]

    def classify_batch(self, queries, top_n=1):
        return [[("electronics", 0.88)][:top_n] for _ in queries]


@pytest.fixture
def test_session():
    engine = make_engine("sqlite://")
    factory = make_session_factory(engine)
    from app.database import Base

    Base.metadata.create_all(engine)
    session = factory()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def override_dependencies(test_session):
    fake = FakeClassifier()
    app.dependency_overrides[get_classifier] = lambda: fake

    def override_get_session():
        yield test_session

    app.dependency_overrides[get_session] = override_get_session
    yield
    app.dependency_overrides.pop(get_classifier, None)
    app.dependency_overrides.pop(get_session, None)


@pytest.fixture
def client():
    return TestClient(app)


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": False}


def test_categories_listing(client):
    response = client.get("/categories")
    assert response.status_code == 200
    categories = response.json()
    assert categories == list(main_module.CATEGORIES.keys())
    assert "food" in categories
    assert all(name == name.lower() for name in categories)


def test_classify_endpoint(client):
    response = client.post("/classify", json={"query": "red hoodie", "top_n": 2})
    assert response.status_code == 200
    assert response.json() == [
        {"category": "clothes", "score": 0.91},
        {"category": "food", "score": 0.42},
    ]


def test_classify_batch_endpoint(client):
    response = client.post("/classify/batch", json={"queries": ["laptop", "tv"]})
    assert response.status_code == 200
    assert response.json() == [[{"category": "electronics", "score": 0.88}]] * 2


def test_classify_logs_query(client, test_session):
    response = client.post("/classify", json={"query": "red hoodie", "top_n": 2})
    assert response.status_code == 200

    rows = test_session.query(QueryLog).all()
    assert len(rows) == 1
    assert rows[0].query == "red hoodie"
    assert rows[0].top_n == 2
    assert rows[0].model_name == "fake-model"
    assert rows[0].results == response.json()
    assert rows[0].latency_ms is not None


def test_batch_logs_one_row_per_query(client, test_session):
    response = client.post("/classify/batch", json={"queries": ["laptop", "tv"]})
    assert response.status_code == 200

    rows = test_session.query(QueryLog).order_by(QueryLog.id).all()
    assert [row.query for row in rows] == ["laptop", "tv"]
    assert rows[0].batch_id is not None
    assert rows[0].batch_id == rows[1].batch_id


@pytest.mark.parametrize("payload", [
    {"query": "red hoodie", "top_n": 0},
    {"query": "red hoodie", "top_n": 99},
    {"query": "   "},
    {"query": ""},
    {},
])
def test_classify_validation(client, payload):
    response = client.post("/classify", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("payload", [
    {"queries": []},
    {"queries": ["laptop", "  "]},
    {"queries": ["laptop"], "top_n": 0},
    {},
])
def test_batch_validation(client, payload):
    response = client.post("/classify/batch", json=payload)
    assert response.status_code == 422
