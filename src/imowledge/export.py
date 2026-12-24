"""Graph data for the viewer, and file exports."""

from __future__ import annotations

import base64
import csv
import io
import json
import zipfile
from collections.abc import Callable
from pathlib import Path

import networkx as nx
from PIL import Image, ImageOps

from .graph import build_graph
from .models import ImageRecord

STATIC = Path(__file__).parent / "static"


def thumbnail_url(record: ImageRecord) -> str:
    with Image.open(record.image_path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((900, 900))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def graph_data(
    records: list[ImageRecord], url: Callable[[ImageRecord], str], rules: dict | None = None
) -> dict:
    graph = build_graph(records, rules)
    return {
        "nodes": [{"id": n, **d} for n, d in graph.nodes(data=True)],
        "links": [{"source": a, "target": b, **d} for a, b, d in graph.edges(data=True)],
        "images": {
            r.id: {
                "title": r.data.get("title") or Path(r.source).name,
                "summary": r.data.get("summary", ""),
                "text": r.data.get("text", ""),
                "kind": r.data.get("kind", "other"),
                "source": r.source,
                "url": url(r),
            }
            for r in records
        },
    }


def viewer_html(data: dict | None) -> str:
    """Self-contained page (works offline). With data=None it loads from the API."""
    html = (STATIC / "viewer.html").read_text(encoding="utf-8")
    for name in ("force-graph.min.js", "3d-force-graph.min.js"):
        script = (STATIC / name).read_text(encoding="utf-8").replace("</script", "<\\/script")
        html = html.replace(f"/*{name}*/", script)
    # Data goes in last, so text read from images is never treated as a placeholder.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    return html.replace("__DATA__", payload)


FORMATS = ("html", "json", "jsonl", "csv", "md", "graphml", "cypher")


def _cell(value) -> str:
    """Stop spreadsheet programs from running text read from an image as a formula."""
    text = str(value)
    return "'" + text if text.startswith(("=", "+", "-", "@", "\t", "\r")) else text


def _table(header: list[str], rows) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows([[_cell(v) for v in row] for row in rows])
    return buffer.getvalue()


def _csv_zip(records, graph, path: Path) -> None:
    names = {n: d["name"] for n, d in graph.nodes(data=True)}
    tables = {
        "entities.csv": _table(
            ["name", "type", "attributes", "aliases", "images"],
            [[d["name"], d["type"], json.dumps(d["attributes"], ensure_ascii=False),
              "; ".join(d["aliases"]), " ".join(d["images"])]
             for _, d in graph.nodes(data=True)],
        ),
        "relations.csv": _table(
            ["source", "relation", "target", "images"],
            [[names[a], d["relation"], names[b], " ".join(d["images"])]
             for a, b, d in graph.edges(data=True)],
        ),
        "images.csv": _table(
            ["id", "title", "kind", "summary", "text", "source"],
            [[r.id, r.data.get("title", ""), r.data.get("kind", ""), r.data.get("summary", ""),
              r.data.get("text", ""), r.source] for r in records],
        ),
    }
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in tables.items():
            archive.writestr(name, content.encode("utf-8-sig"))  # Excel reads Persian


def _markdown(records, graph) -> str:
    lines = ["# Imowledge export", ""]
    for r in records:
        d = r.data
        lines += [f"## {d.get('title') or Path(r.source).name}", "",
                  f"- Source: `{r.source}`", f"- Kind: {d.get('kind', 'other')}", "",
                  d.get("summary", ""), ""]
        if d.get("text"):
            lines += ["\n".join("> " + line for line in d["text"].splitlines()), ""]
    lines += ["## Relations", ""]
    lines += [f"- {graph.nodes[a]['name']} **{d['relation']}** {graph.nodes[b]['name']}"
              for a, b, d in graph.edges(data=True)]
    return "\n".join(lines) + "\n"


def _cypher(graph) -> str:
    """Statements for Neo4j."""
    def q(value):
        return json.dumps(value, ensure_ascii=False)

    lines = [
        f"MERGE (n:Entity {{id: {q(n)}}}) SET n.name = {q(d['name'])}, n.type = {q(d['type'])};"
        for n, d in graph.nodes(data=True)
    ]
    for a, b, d in graph.edges(data=True):
        relation = d["relation"].replace("`", "").replace("\\", "")
        lines.append(
            f"MATCH (a:Entity {{id: {q(a)}}}), (b:Entity {{id: {q(b)}}}) "
            f"MERGE (a)-[r:`{relation}`]->(b) SET r.images = {q(d['images'])};"
        )
    return "\n".join(lines) + "\n"


def export(
    records: list[ImageRecord], path: str | Path, rules: dict | None = None,
    fmt: str | None = None,
) -> Path:
    """Format comes from the file suffix; 'csv' writes a .zip with three tables."""
    path = Path(path)
    fmt = fmt or ("csv" if path.suffix.lower() == ".zip" else path.suffix.lower().lstrip("."))
    if fmt not in FORMATS:
        raise ValueError(f"Unknown format {fmt!r}. Use one of: {', '.join(FORMATS)}")
    graph = build_graph(records, rules)

    def write(text: str):
        path.write_text(text, encoding="utf-8")

    if fmt == "html":
        write(viewer_html(graph_data(records, thumbnail_url, rules)))
    elif fmt == "json":
        payload = {
            "images": [r.model_dump(mode="json") for r in records],
            "entities": [{"id": n, **d} for n, d in graph.nodes(data=True)],
            "relations": [{"source": a, "target": b, **d} for a, b, d in graph.edges(data=True)],
        }
        write(json.dumps(payload, ensure_ascii=False, indent=2))
    elif fmt == "jsonl":
        write("".join(
            json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n" for r in records
        ))
    elif fmt == "csv":
        _csv_zip(records, graph, path)
    elif fmt == "md":
        write(_markdown(records, graph))
    elif fmt == "cypher":
        write(_cypher(graph))
    else:
        for _, data in graph.nodes(data=True):  # GraphML only takes scalar values
            data["attributes"] = json.dumps(data["attributes"], ensure_ascii=False)
            data["images"] = ",".join(data["images"])
            data["aliases"] = ", ".join(data["aliases"])
        for _, _, data in graph.edges(data=True):
            data["images"] = ",".join(data["images"])
        nx.write_graphml(graph, path)
    return path
