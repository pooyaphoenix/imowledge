"""Command line interface."""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markup import escape
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from .benchmark import score_benchmark
from .benchmark import to_markdown as benchmark_markdown
from .core import Imowledge
from .export import FORMATS
from .export import export as export_graph
from .logs import setup_logging
from .models import Extraction
from .providers import provider_table
from .report import to_markdown

HELP = """Turn images into a searchable knowledge graph.

Choose a model with --model or IMOWLEDGE_MODEL as <provider>:<model>,
for example ollama:gemma3:12b. Run `imowledge providers` for all providers.
Global options go BEFORE the command: imowledge --model ollama:gemma3:12b add ./images
"""

app = typer.Typer(help=HELP, no_args_is_help=True, pretty_exceptions_enable=False)
entity_app = typer.Typer(help="Rename, merge, delete or restore entities.", no_args_is_help=True)
app.add_typer(entity_app, name="entity")
console = Console()
state: dict = {}
options: dict = {}


@app.callback()
def main(
    data: Annotated[str, typer.Option(envvar="IMOWLEDGE_DATA", help="Storage folder")]
    = "./imowledge_data",
    model: Annotated[str | None, typer.Option(help="<provider>:<model> (IMOWLEDGE_MODEL)")]
    = None,
    embed_model: Annotated[str | None, typer.Option(help="Enables semantic search")] = None,
    schema: Annotated[str | None, typer.Option(envvar="IMOWLEDGE_SCHEMA", help="module:Class")]
    = None,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Show debug logs")] = False,
):
    state.clear()
    state.update(storage=data, model=model, embedder=embed_model)
    options["verbose"] = verbose
    if schema:
        module, _, name = schema.partition(":")
        sys.path.insert(0, os.getcwd())
        state["schema"] = getattr(importlib.import_module(module), name or "", Extraction)
        if state["schema"] is Extraction:
            raise typer.BadParameter(f"Class not found in {schema!r}", param_hint="--schema")


def kb() -> Imowledge:
    setup_logging(state["storage"], console, options["verbose"])
    return Imowledge(**state)


def emit(items) -> None:
    """Plain JSON on stdout, safe to pipe."""
    typer.echo(json.dumps([i.model_dump(mode="json") for i in items], ensure_ascii=False, indent=2))


def table(columns: list[str], rows) -> None:
    result = Table(*columns)
    for row in rows:
        result.add_row(*[escape(str(v)) for v in row])
    console.print(result)


@app.command()
def add(
    path: str,
    force: bool = typer.Option(False, help="Process stored images again"),
    verify: bool = typer.Option(False, help="Second checking pass: more accurate, slower"),
    link: bool = typer.Option(True, help="Tell the model which names already exist"),
):
    """Add an image or a folder, with a progress bar and live log."""
    base = kb()
    columns = (TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(),
               TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("Processing", total=None)

        def update(done, total, file, status):
            progress.update(task, total=total, completed=done,
                            description=escape(file.name[:40]))

        report = base.add(path, force, on_progress=update, verify=verify, link=link)
    console.print(
        f"Added {len(report.added)}, skipped {len(report.skipped)}, failed {len(report.failed)}"
    )
    console.print(f"Log file: {escape(str(base.store.root / 'imowledge.log'))}")
    if report.failed:
        raise typer.Exit(1)


@app.command()
def search(query: str, kind: str | None = None, limit: int = 10,
           as_json: bool = typer.Option(False, "--json")):
    """Search images."""
    hits = kb().search(query, kind, limit)
    if as_json:
        return emit(hits)
    table(["Id", "Title", "Kind", "Source image"],
          [(h.record.id[:10], h.record.data.get("title", ""), h.record.data.get("kind", ""),
            h.record.source) for h in hits])


@app.command()
def entities(query: str = typer.Argument(""), type: str | None = None,
             as_json: bool = typer.Option(False, "--json")):
    """Search graph entities."""
    hits = kb().entities(query, type)
    if as_json:
        return emit(hits)
    table(["Entity", "Type", "Source images"],
          [(h.name, h.type, "\n".join(r.source for r in h.sources)) for h in hits])


@app.command("list")
def list_images():
    """List stored images."""
    table(["Id", "Title", "Kind", "Edited", "Source"],
          [(r.id[:10], r.data.get("title", ""), r.data.get("kind", ""),
            "yes" if r.corrected else "", r.source) for r in kb().images()])


@app.command()
def show(image_id: str):
    """Show everything stored for one image (an id prefix is enough)."""
    typer.echo(kb().get(image_id).model_dump_json(indent=2))


@app.command()
def edit(
    image_id: str,
    title: str | None = None,
    summary: str | None = None,
    kind: str | None = None,
    text: str | None = None,
    from_file: str | None = typer.Option(
        None, "--from-file", help="JSON file with the fields to replace (entities, relations...)"
    ),
):
    """Edit one image. Edits survive re-processing."""
    changes = json.loads(Path(from_file).read_text(encoding="utf-8-sig")) if from_file else {}
    given = {"title": title, "summary": summary, "kind": kind, "text": text}
    changes.update({k: v for k, v in given.items() if v is not None})
    if not changes:
        raise typer.BadParameter("Nothing to change")
    kb().correct(image_id, changes)


@app.command()
def remove(image_id: str, yes: bool = typer.Option(False, "--yes", "-y")):
    """Delete one image from the knowledge base (your original file is kept)."""
    base = kb()
    record = base.get(image_id)
    if not yes:
        typer.confirm(f"Delete {record.source}?", abort=True)
    base.remove(record.id)


@entity_app.command()
def rename(name: str, new_name: str):
    """Rename an entity."""
    kb().rename_entity(name, new_name)


@entity_app.command()
def merge(source: str, target: str):
    """Merge SOURCE into TARGET."""
    kb().merge_entities(source, target)


@entity_app.command()
def delete(name: str):
    """Hide an entity and its relations."""
    kb().delete_entity(name)


@entity_app.command()
def restore(name: str):
    """Undo a rename, merge or delete of NAME."""
    console.print("Restored" if kb().restore_entity(name) else "No change was stored for it")


@app.command()
def duplicates():
    """Suggest entities that may be the same thing."""
    table(["Entity", "Possibly the same as"], kb().duplicates())


@app.command()
def related(image_id: str):
    """Images sharing entities with this one."""
    table(["Id", "Source", "Shared entities"],
          [(r.id[:10], r.source, ", ".join(n)) for r, n in kb().related(image_id)])


@app.command()
def ask(question: str):
    """Ask a question; prints the answer and its sources."""
    answer = kb().ask(question)
    console.print(escape(answer.text))
    for n, record in enumerate(answer.sources, 1):
        console.print(escape(f"[{n}] {record.source}  (stored: {record.image_path})"))


@app.command()
def report(out: str | None = typer.Option(None, help="Save as .json or .md")):
    """Model performance and knowledge base statistics."""
    data = kb().report()
    if out:
        markdown = out.endswith(".md")
        content = to_markdown(data) if markdown else json.dumps(data, ensure_ascii=False, indent=2)
        Path(out).write_text(content, encoding="utf-8")
        return console.print(f"Wrote {escape(out)}")
    table(["Knowledge base", "Value"], data["totals"].items())
    for name, metrics in data["models"].items():
        table([name, "Value"], metrics.items())


@app.command()
def export(
    path: str = typer.Argument("graph.html"),
    format: str | None = typer.Option(None, help=", ".join(FORMATS)),
):
    """Export (format from the suffix): html, json, jsonl, csv (.zip), md, graphml, cypher."""
    base = kb()
    result = export_graph(base.images(), path, base.store.rules(), format)
    console.print(f"Wrote {escape(str(result))}")


@app.command()
def benchmark(path: str, out: str | None = typer.Option(None, help="Save the Markdown table here")):
    """Score predicted extractions against gold ones in a JSONL file.

    Each line is {"predicted": {...}, "gold": {...}} in Extraction shape.
    Prints precision, recall and F1 for entities and relations, plus the
    text character error rate, as a Markdown table.
    """
    rows = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        try:
            predicted = Extraction.model_validate(record["predicted"])
            gold = Extraction.model_validate(record["gold"])
        except (KeyError, ValueError) as error:
            raise typer.BadParameter(f"{path}:{line_number}: {error}") from error
        rows.append((predicted, gold))
    scores = score_benchmark(rows)
    content = benchmark_markdown(scores)
    if out:
        Path(out).write_text(content, encoding="utf-8")
        console.print(f"Wrote {escape(out)}")
    else:
        typer.echo(content, nl=False)


@app.command()
def providers():
    """List model providers and how to call them."""
    table(["--model value", "Environment variables"], provider_table())
    console.print('Example: imowledge --model openrouter:<model> add ./images', markup=False)


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8000):
    """Run the web dashboard and API."""
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(kb()), host=host, port=port)


def run():
    """Entry point: show expected errors as one line instead of a traceback."""
    try:
        app()
    except (RuntimeError, ValueError, KeyError, OSError, ImportError) as error:
        console.print(f"[red]Error:[/] {escape(str(error))}")
        raise SystemExit(1) from error
