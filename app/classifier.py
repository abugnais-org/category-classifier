from collections.abc import Iterable
from typing import Protocol

import numpy as np


class Encoder(Protocol):
    def encode(self, texts: list[str], **kwargs) -> np.ndarray:
        ...


def _load_sentence_transformer(model_name: str) -> Encoder:
    # Imported lazily so tests (and lightweight deployments) can inject a fake
    # encoder without pulling in sentence-transformers/torch.
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


class CategoryClassifier:
    def __init__(
        self,
        categories: dict[str, str | Iterable[str]],
        model: Encoder | None = None,
        model_name: str = "all-MiniLM-L6-v2",
        # Calibrated on evaluation/dataset.jsonl: 0.20 gave 94.7% in-scope
        # accuracy with 90% of out-of-scope queries rejected as unknown.
        threshold: float = 0.20,
    ):
        if not categories:
            raise ValueError("at least one category is required")
        if isinstance(threshold, bool) or not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.model_name = model_name
        self.threshold = threshold
        self.model = model if model is not None else _load_sentence_transformer(model_name)
        self.category_names = list(categories.keys())

        # Each category is represented by several exemplar phrases; a query's
        # score for a category is its best (maximum) cosine similarity over
        # that category's exemplars. Best-exemplar scoring avoids the dilution
        # a centroid causes when a category spans varied phrases (e.g. drinks
        # vs. cooked meals within food).
        exemplar_lists = [
            [value] if isinstance(value, str) else list(value)
            for value in categories.values()
        ]
        if any(len(exemplars) == 0 for exemplars in exemplar_lists):
            raise ValueError("each category needs at least one exemplar phrase")
        flat_exemplars = [phrase for exemplars in exemplar_lists for phrase in exemplars]
        embeddings = np.asarray(self.model.encode(flat_exemplars), dtype=float)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(flat_exemplars):
            raise ValueError("encoder returned embeddings with an unexpected shape")

        self.exemplar_embeddings = self._normalize(embeddings)
        self._category_slices = []
        offset = 0
        for exemplars in exemplar_lists:
            self._category_slices.append(slice(offset, offset + len(exemplars)))
            offset += len(exemplars)

    def classify(self, query: str, top_n: int = 1) -> list[tuple[str, float]]:
        self._validate_query(query)
        self._validate_top_n(top_n)
        return self.classify_batch([query], top_n=top_n)[0]

    def classify_batch(self, queries: list[str], top_n: int = 1) -> list[list[tuple[str, float]]]:
        for query in queries:
            self._validate_query(query)
        self._validate_top_n(top_n)
        if not queries:
            return []

        query_embeddings = self._normalize(
            np.asarray(self.model.encode(list(queries)), dtype=float)
        )
        exemplar_similarities = query_embeddings @ self.exemplar_embeddings.T
        similarities = np.column_stack([
            exemplar_similarities[:, category_slice].max(axis=1)
            for category_slice in self._category_slices
        ])
        # Stable argsort so tied scores keep the configured category order.
        top_indices = np.argsort(-similarities, axis=1, kind="stable")[:, :top_n]

        results = []
        for row in range(len(queries)):
            matches = [
                (self.category_names[i], float(max(-1.0, min(1.0, similarities[row, i]))))
                for i in top_indices[row]
            ]
            if matches and matches[0][1] < self.threshold:
                matches = [("unknown", matches[0][1])]
            results.append(matches)
        return results

    def _validate_query(self, query: str) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be blank")

    def _validate_top_n(self, top_n: int) -> None:
        if not isinstance(top_n, int) or isinstance(top_n, bool) or not 1 <= top_n <= len(self.category_names):
            raise ValueError(f"top_n must be between 1 and {len(self.category_names)}")

    @staticmethod
    def _normalize(embeddings: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return embeddings / norms
