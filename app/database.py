import json
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, String, Text, create_engine, event
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

from app.categories import CATEGORIES

DATABASE_URL = os.environ.get("DATABASE_URL", "sqlite:///./category_classifier.db")
DEFAULT_DATASET_PATH = Path(__file__).resolve().parent.parent / "evaluation" / "dataset.jsonl"


class Base(DeclarativeBase):
    pass


def _utcnow():
    return datetime.now(timezone.utc)


class Category(Base):
    __tablename__ = "categories"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    exemplars: Mapped[list["CategoryExemplar"]] = relationship(
        back_populates="category", cascade="all, delete-orphan", order_by="CategoryExemplar.position"
    )


class CategoryExemplar(Base):
    __tablename__ = "category_exemplars"

    id: Mapped[int] = mapped_column(primary_key=True)
    category_id: Mapped[int] = mapped_column(
        ForeignKey("categories.id", ondelete="CASCADE"), index=True
    )
    text: Mapped[str] = mapped_column(Text)
    position: Mapped[int] = mapped_column(default=0)

    category: Mapped["Category"] = relationship(back_populates="exemplars")


class QueryLog(Base):
    __tablename__ = "query_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    query: Mapped[str] = mapped_column(Text)
    top_n: Mapped[int] = mapped_column()
    threshold: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(128))
    latency_ms: Mapped[float] = mapped_column(Float)
    batch_id: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    results: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class EvalExample(Base):
    __tablename__ = "eval_examples"

    id: Mapped[int] = mapped_column(primary_key=True)
    query: Mapped[str] = mapped_column(Text)
    expected: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(32), default="golden")


def make_engine(database_url: str):
    kwargs = {}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if database_url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
    engine = create_engine(database_url, **kwargs)
    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    return engine


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False)


engine = make_engine(DATABASE_URL)
SessionLocal = make_session_factory(engine)


def get_session():
    with SessionLocal() as session:
        yield session


def seed_database(session: Session, dataset_path=DEFAULT_DATASET_PATH) -> bool:
    changed = False

    if session.query(Category).count() == 0:
        for name, exemplars in CATEGORIES.items():
            category = Category(name=name)
            for position, text in enumerate(exemplars):
                category.exemplars.append(CategoryExemplar(text=text, position=position))
            session.add(category)
        changed = True

    if session.query(EvalExample).count() == 0 and Path(dataset_path).exists():
        with open(dataset_path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    session.add(EvalExample(query=row["query"], expected=row["expected"]))
        changed = True

    if changed:
        session.commit()
    return changed


def load_taxonomy(session: Session) -> dict[str, list[str]]:
    categories = session.query(Category).filter_by(active=True).order_by(Category.id).all()
    taxonomy = {}
    for category in categories:
        exemplars = [e.text for e in sorted(category.exemplars, key=lambda e: e.position)]
        if exemplars:
            taxonomy[category.name] = exemplars
    return taxonomy


def init_db(session_factory=None, dataset_path=None) -> None:
    factory = session_factory or SessionLocal
    with factory() as session:
        Base.metadata.create_all(session.get_bind())
        seed_database(session, dataset_path=dataset_path or DEFAULT_DATASET_PATH)


def log_classification(
    session: Session,
    *,
    query: str,
    top_n: int,
    threshold: float,
    model_name: str,
    latency_ms: float,
    results: list,
    batch_id: str | None = None,
) -> QueryLog:
    row = QueryLog(
        query=query,
        top_n=top_n,
        threshold=threshold,
        model_name=model_name,
        latency_ms=latency_ms,
        batch_id=batch_id,
        results=results,
    )
    session.add(row)
    session.commit()
    return row
