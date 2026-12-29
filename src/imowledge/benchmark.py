"""Extraction accuracy metrics for labelled benchmark rows (#7).

A benchmark row pairs one image with the extraction a human wrote for it
(gold) and the extraction a model produced (predicted), both in the
`Extraction` shape. Metrics are computed per row and averaged, so every
image counts once regardless of how many entities it contains.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .models import Entity, Extraction, Relation


def _entity_key(entity: Entity) -> tuple[str, str]:
    return (entity.name.strip().casefold(), entity.type.strip().casefold())


def _relation_key(relation: Relation) -> tuple[str, str, str]:
    return (
        relation.source.strip().casefold(),
        relation.relation.strip().casefold(),
        relation.target.strip().casefold(),
    )


@dataclass(frozen=True)
class Scores:
    precision: float
    recall: float
    f1: float


def _scores(true_positive: int, predicted: int, gold: int) -> Scores:
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / gold if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Scores(precision=precision, recall=recall, f1=f1)


def _multiset_scores(predicted: list, gold: list) -> Scores:
    predicted_counts = Counter(predicted)
    gold_counts = Counter(gold)
    true_positive = sum((predicted_counts & gold_counts).values())
    return _scores(true_positive, len(predicted), len(gold))


def character_error_rate(predicted_text: str, gold_text: str) -> float:
    """Levenshtein distance over characters, normalised by the gold length."""
    if not gold_text:
        return 0.0 if not predicted_text else 1.0
    if predicted_text == gold_text:
        return 0.0
    previous = list(range(len(gold_text) + 1))
    for p_char in predicted_text:
        current = [previous[0] + 1]
        for j, g_char in enumerate(gold_text, 1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (p_char != g_char),
                )
            )
        previous = current
    return previous[-1] / len(gold_text)


def score_extraction(predicted: Extraction, gold: Extraction) -> dict:
    entities = _multiset_scores(
        [_entity_key(e) for e in predicted.entities],
        [_entity_key(e) for e in gold.entities],
    )
    relations = _multiset_scores(
        [_relation_key(r) for r in predicted.relations],
        [_relation_key(r) for r in gold.relations],
    )
    return {
        "entity_precision": entities.precision,
        "entity_recall": entities.recall,
        "entity_f1": entities.f1,
        "relation_precision": relations.precision,
        "relation_recall": relations.recall,
        "relation_f1": relations.f1,
        "text_cer": character_error_rate(predicted.text, gold.text),
    }


def score_benchmark(rows: list[tuple[Extraction, Extraction]]) -> dict:
    """Average per-row scores over (predicted, gold) pairs."""
    if not rows:
        return {
            "images": 0,
            "entity_precision": 0.0,
            "entity_recall": 0.0,
            "entity_f1": 0.0,
            "relation_precision": 0.0,
            "relation_recall": 0.0,
            "relation_f1": 0.0,
            "text_cer": 0.0,
        }
    totals: dict[str, float] = {}
    for predicted, gold in rows:
        for key, value in score_extraction(predicted, gold).items():
            totals[key] = totals.get(key, 0.0) + value
    averaged = {key: value / len(rows) for key, value in totals.items()}
    averaged["images"] = len(rows)
    return averaged


def to_markdown(scores: dict) -> str:
    lines = [
        "| Metric | Value |",
        "| --- | --- |",
        f"| Images | {scores['images']} |",
        f"| Entity precision | {scores['entity_precision']:.3f} |",
        f"| Entity recall | {scores['entity_recall']:.3f} |",
        f"| Entity F1 | {scores['entity_f1']:.3f} |",
        f"| Relation precision | {scores['relation_precision']:.3f} |",
        f"| Relation recall | {scores['relation_recall']:.3f} |",
        f"| Relation F1 | {scores['relation_f1']:.3f} |",
        f"| Text character error rate | {scores['text_cer']:.3f} |",
    ]
    return "\n".join(lines) + "\n"
