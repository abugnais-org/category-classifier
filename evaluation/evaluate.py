"""Golden-set evaluation for the category classifier.

Loads labelled queries (JSONL: {"query": ..., "expected": <category|unknown>}),
runs the real classifier, and reports accuracy. Exits non-zero when any
accuracy gate is missed, so CI can enforce a minimum quality bar.

Usage:
    python -m evaluation.evaluate [--dataset PATH] [--threshold FLOAT]
        [--min-accuracy FLOAT] [--min-category-accuracy FLOAT]
        [--min-unknown-accuracy FLOAT] [--verbose]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from app.categories import CATEGORIES
from app.classifier import CategoryClassifier

UNKNOWN = "unknown"
DEFAULT_DATASET = Path(__file__).with_name("dataset.jsonl")


def load_dataset(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(classifier, examples):
    in_scope = [e for e in examples if e["expected"] != UNKNOWN]
    out_of_scope = [e for e in examples if e["expected"] == UNKNOWN]

    per_category_total = Counter()
    per_category_correct = Counter()
    misses = []
    in_scope_correct = 0
    for example in in_scope:
        predicted = classifier.classify(example["query"], top_n=1)[0][0]
        per_category_total[example["expected"]] += 1
        if predicted == example["expected"]:
            in_scope_correct += 1
            per_category_correct[example["expected"]] += 1
        else:
            misses.append({**example, "predicted": predicted})

    unknown_correct = 0
    for example in out_of_scope:
        predicted = classifier.classify(example["query"], top_n=1)[0][0]
        if predicted == UNKNOWN:
            unknown_correct += 1
        else:
            misses.append({**example, "predicted": predicted})

    return {
        "in_scope_accuracy": in_scope_correct / len(in_scope) if in_scope else 0.0,
        "per_category": {
            category: per_category_correct[category] / total
            for category, total in sorted(per_category_total.items())
        },
        "unknown_accuracy": unknown_correct / len(out_of_scope) if out_of_scope else 1.0,
        "misses": misses,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--threshold", type=float, default=None,
                        help="confidence threshold (default: classifier default)")
    parser.add_argument("--min-accuracy", type=float, default=0.85)
    parser.add_argument("--min-category-accuracy", type=float, default=0.70)
    parser.add_argument("--min-unknown-accuracy", type=float, default=0.70)
    parser.add_argument("--verbose", action="store_true", help="list every miss")
    parser.add_argument("--from-db", action="store_true",
                        help="load taxonomy and examples from the database (seeding it first) instead of code/JSONL")
    args = parser.parse_args(argv)

    if args.from_db:
        from app.database import EvalExample, SessionLocal, init_db, load_taxonomy

        init_db()
        with SessionLocal() as session:
            taxonomy = load_taxonomy(session)
            examples = [
                {"query": row.query, "expected": row.expected}
                for row in session.query(EvalExample).order_by(EvalExample.id).all()
            ]
    else:
        taxonomy = CATEGORIES
        examples = load_dataset(args.dataset)

    if args.threshold is None:
        classifier = CategoryClassifier(taxonomy)
    else:
        classifier = CategoryClassifier(taxonomy, threshold=args.threshold)
    metrics = evaluate(classifier, examples)

    print(f"in-scope accuracy:  {metrics['in_scope_accuracy']:.3f} (gate {args.min_accuracy})")
    for category, accuracy in metrics["per_category"].items():
        print(f"  {category:<12} {accuracy:.3f}")
    print(f"unknown accuracy:   {metrics['unknown_accuracy']:.3f} (gate {args.min_unknown_accuracy})")

    if args.verbose and metrics["misses"]:
        print("\nmisses:")
        for miss in metrics["misses"]:
            print(f"  {miss['query']!r}: expected {miss['expected']}, predicted {miss['predicted']}")

    failures = []
    if metrics["in_scope_accuracy"] < args.min_accuracy:
        failures.append(
            f"overall accuracy {metrics['in_scope_accuracy']:.3f} < {args.min_accuracy}")
    for category, accuracy in metrics["per_category"].items():
        if accuracy < args.min_category_accuracy:
            failures.append(
                f"category {category!r} accuracy {accuracy:.3f} < {args.min_category_accuracy}")
    if metrics["unknown_accuracy"] < args.min_unknown_accuracy:
        failures.append(
            f"unknown accuracy {metrics['unknown_accuracy']:.3f} < {args.min_unknown_accuracy}")

    if failures:
        print("\nEVALUATION FAILED:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("\nEVALUATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
