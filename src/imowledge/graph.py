"""Build a NetworkX graph from stored records.

The graph is derived data. User rules (rename, merge, delete) are applied while
building, so they never destroy what was extracted and survive re-processing.
Each entity is one node and each relation one edge, listing every source image.
"""

from __future__ import annotations

import re
from collections import Counter

import networkx as nx

from .models import Extraction, ImageRecord
from .text import normalize

SYNONYMS = {
    "CONNECTS": "CONNECTS_TO", "CONNECTED_TO": "CONNECTS_TO", "USE": "USES", "USING": "USES",
    "CONTAIN": "CONTAINS", "INCLUDES": "CONTAINS", "IS_PART_OF": "PART_OF",
    "DEPENDS": "DEPENDS_ON", "CALL": "CALLS",
}


def canonical(name: str) -> str:
    """'Postgre-SQL', 'postgre sql' and 'PostgreSQL' give the same key."""
    return re.sub(r"(?<=[^\W\d])[\s_\-]+(?=[^\W\d])", "", normalize(name))


def relation_name(text: str) -> str:
    name = "_".join(normalize(text).split()).upper() or "RELATED_TO"
    return SYNONYMS.get(name, name)


def apply_rules(name: str, rules: dict[str, str | None]) -> tuple[str | None, bool]:
    """Return (final name or None if deleted, whether a rule applied)."""
    changed, seen = False, set()
    while (key := canonical(name)) in rules and key not in seen:
        seen.add(key)
        if rules[key] is None:
            return None, True
        name, changed = rules[key], True
    return name, changed


def build_graph(records: list[ImageRecord], rules: dict | None = None) -> nx.MultiDiGraph:
    rules = rules or {}
    graph = nx.MultiDiGraph()
    for record in records:
        data = Extraction.model_validate(record.data)
        local: dict[str, str | None] = {}

        def add(
            raw, type_="object", attributes=None, identifiable=False, aliases=(),
            record=record, local=local,
        ):
            name, ruled = apply_rules(raw, rules)
            if name is None:
                local[canonical(raw)] = None
                return None
            key = canonical(name)
            node = key
            if not (identifiable or ruled):
                base = node = f"{key}@{record.id[:12]}"
                n = 2
                while node in graph:  # two generic objects with one name stay separate
                    node, n = f"{base}#{n}", n + 1
            if node not in graph:
                graph.add_node(
                    node, names=Counter(), types=Counter(), attributes={}, images=[],
                    aliases=set(), identifiable=identifiable or ruled, label=None,
                )
            item = graph.nodes[node]
            item["names"][name] += 1
            item["types"][normalize(type_) or "object"] += 1
            if ruled:
                item["label"] = name
            if canonical(raw) != key:
                item["aliases"].add(raw)
            item["aliases"].update(aliases)
            for k, v in (attributes or {}).items():  # keep conflicting values visible
                values = item["attributes"].setdefault(k, [])
                if v not in values:
                    values.append(v)
            if record.id not in item["images"]:
                item["images"].append(record.id)
            local.setdefault(canonical(raw), node)
            return node

        for e in data.entities:
            if canonical(e.name):
                add(e.name, e.type, e.attributes, e.identifiable, e.aliases)
        for r in data.relations:
            ends = []
            for name in (r.source, r.target):
                key = canonical(name)
                ends.append((local[key] if key in local else add(name)) if key else None)
            source, target = ends
            if source is None or target is None or source == target:
                continue
            relation = relation_name(r.relation)
            if not graph.has_edge(source, target, key=relation):
                graph.add_edge(source, target, key=relation, relation=relation, images=[])
            images = graph.edges[source, target, relation]["images"]
            if record.id not in images:
                images.append(record.id)

    for _, item in graph.nodes(data=True):
        names, types = item.pop("names"), item.pop("types")
        item["name"] = item.pop("label") or names.most_common(1)[0][0]
        specific = [t for t, _ in types.most_common() if t != "object"]
        item["type"] = specific[0] if specific else "object"
        item["aliases"] = sorted(item["aliases"] - {item["name"]})
        item["attributes"] = {k: "; ".join(v) for k, v in item["attributes"].items()}
    return graph
