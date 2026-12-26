from evaluation.evaluate import evaluate


class StubClassifier:
    PREDICTIONS = {
        "a hoodie": "clothes",
        "a novel": "books",
        "something unrelated": "unknown",
        "another unrelated thing": "food",  # false positive for unknown
    }

    def classify(self, query, top_n=1):
        return [(self.PREDICTIONS[query], 0.9)]


EXAMPLES = [
    {"query": "a hoodie", "expected": "clothes"},
    {"query": "a novel", "expected": "books"},
    {"query": "something unrelated", "expected": "unknown"},
    {"query": "another unrelated thing", "expected": "unknown"},
]


def test_evaluate_computes_accuracy_metrics():
    metrics = evaluate(StubClassifier(), EXAMPLES)

    assert metrics["in_scope_accuracy"] == 1.0
    assert metrics["per_category"] == {"clothes": 1.0, "books": 1.0}
    assert metrics["unknown_accuracy"] == 0.5
    assert metrics["misses"] == [
        {"query": "another unrelated thing", "expected": "unknown", "predicted": "food"}
    ]
