"""Model performance and knowledge base statistics."""

from __future__ import annotations

import math
import statistics
from collections import Counter


def build_report(runs: list[dict], records: list, graph) -> dict:
    models = {}
    for name in sorted({r["model"] for r in runs}):
        mine = [r for r in runs if r["model"] == name]
        ok = [r for r in mine if r["status"] == "ok"]
        seconds = sorted(r["seconds"] for r in ok)
        total = sum(seconds)
        stored = [r for r in records if r.model == name]
        output = sum(r["output_tokens"] for r in ok)

        def mean(key, ok=ok):
            return round(statistics.fmean(r[key] for r in ok), 2) if ok else 0

        models[name] = {
            "attempts": len(mine),
            "processed": len(ok),
            "failed": len(mine) - len(ok),
            "success_rate_pct": round(100 * len(ok) / len(mine), 1),
            "avg_seconds": mean("seconds"),
            "median_seconds": round(statistics.median(seconds), 2) if seconds else 0,
            "p95_seconds": round(seconds[math.ceil(0.95 * len(seconds)) - 1], 2) if seconds else 0,
            "total_seconds": round(total, 1),
            "images_per_hour": round(3600 * len(ok) / total) if total else 0,
            "valid_first_try_pct":
                round(100 * sum(not r["retries"] for r in ok) / len(ok), 1) if ok else 0,
            "avg_entities": mean("entities"),
            "avg_relations": mean("relations"),
            "input_tokens": sum(r["input_tokens"] for r in ok),
            "output_tokens": output,
            "output_tokens_per_second": round(output / total, 1) if total else 0,
            "corrected_by_user_pct":
                round(100 * sum(r.corrected for r in stored) / len(stored), 1) if stored else 0,
        }
    shared = [d for _, d in graph.nodes(data=True) if len(d["images"]) > 1]
    return {
        "totals": {
            "images": len(records),
            "entities": graph.number_of_nodes(),
            "relations": graph.number_of_edges(),
            "shared_entities": len(shared),
            "linked_images": len({i for d in shared for i in d["images"]}),
            "kinds": dict(Counter(r.data.get("kind", "other") for r in records)),
        },
        "models": models,
    }


def to_markdown(report: dict) -> str:
    lines = ["# Imowledge report", "", "## Knowledge base", ""]
    lines += [f"- {k.replace('_', ' ')}: {v}" for k, v in report["totals"].items()]
    for name, metrics in report["models"].items():
        lines += ["", f"## {name}", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k.replace('_', ' ')} | {v} |" for k, v in metrics.items()]
    return "\n".join(lines) + "\n"
