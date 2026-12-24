# Imowledge

**Image → knowledge.** Point it at diagrams, slides, tables, documents or photos and get a
searchable knowledge graph. Every result links back to the original image.

- Works with local Ollama models or any OpenAI-compatible API
- Keyword search (Persian aware) and optional semantic search
- 2D / 3D dashboard that works offline, with upload, edit, delete and reports
- One node per entity across images, so related images are connected
- Progress bar and detailed log; export to JSON, JSONL, CSV, Markdown, GraphML, Cypher, HTML
- Your own Pydantic schemas, and corrections that survive re-processing
- One folder of storage (SQLite + image copies), no database server

## Quick start

Needs Python 3.11+ and a vision model. With [Ollama](https://ollama.com):

```bash
ollama pull gemma4
pip install -e ".[server]"        # from this folder; after PyPI release: pip install "imowledge[server]"
export IMOWLEDGE_MODEL=ollama:gemma4

imowledge add ./my_images
imowledge search "authentication"
imowledge ask "Which services use Redis?"
imowledge serve              # open http://localhost:8000
```

### Docker

Put images in `./images`, then:

```bash
docker compose --profile ollama up -d --build
docker compose exec ollama ollama pull gemma4
docker compose exec imowledge imowledge add /images
```

Open http://localhost:8000. To use Ollama already running on your machine, leave out the
profile and set `OLLAMA_HOST=http://host.docker.internal:11434` (on Linux, Ollama must also
listen on an address the container can reach).

## Choose a model

Use `IMOWLEDGE_MODEL` or `--model`, as `<provider>:<model>`. The model must accept images.
Global options go **before** the command. `imowledge providers` prints this list.

| Value | Set first | Example |
|---|---|---|
| `ollama:<model>` | `OLLAMA_HOST` (optional) | `imowledge --model ollama:gemma3:12b add ./images` |
| `openai:<model>` | `OPENAI_API_KEY` | `imowledge --model openai:<model> add ./images` |
| `anthropic:<model>` | `ANTHROPIC_API_KEY` | `imowledge --model anthropic:<model> add ./images` |
| `gemini:<model>` | `GEMINI_API_KEY` | `imowledge --model gemini:<model> add ./images` |
| `openrouter:<model>` | `OPENROUTER_API_KEY` | `imowledge --model openrouter:<model> add ./images` |
| `groq:<model>` | `GROQ_API_KEY` | `imowledge --model groq:<model> add ./images` |
| `mistral:<model>` | `MISTRAL_API_KEY` | `imowledge --model mistral:<model> add ./images` |
| `lmstudio:<model>` | `LMSTUDIO_BASE_URL` (optional) | `imowledge --model lmstudio:<model> add ./images` |
| `vllm:<model>` | `VLLM_BASE_URL` (optional) | `imowledge --model vllm:<model> serve --port 8080` |

Set a variable with `export NAME=value` (Linux/macOS) or `$env:NAME = "value"` (PowerShell).
With a cloud provider your images, and the known entity names, are sent to it
(`add --no-link` keeps names out). Semantic search: `--embed-model ollama:bge-m3`
(not available with `anthropic` or `groq`).

## Commands

```bash
imowledge add ./images --verify      # progress bar, live log, second accuracy pass
imowledge list
imowledge show <id>
imowledge edit <id> --title "New title"
imowledge edit <id> --from-file fix.json   # {"entities": [...], "relations": [...]}
imowledge remove <id>
imowledge entities redis --json
imowledge entity rename "Redis" "Redis Cache"
imowledge entity merge "Postgres" "PostgreSQL"
imowledge entity delete "Logo"
imowledge entity restore "Logo"      # undo rename / merge / delete
imowledge duplicates                 # merge suggestions
imowledge related <id>               # images sharing entities
imowledge search "login" --json
imowledge ask "Which services use Redis?"
imowledge report --out report.md
imowledge export data.json           # .jsonl .md .graphml .cypher .html .zip (CSV)
imowledge -v add ./images            # debug log on screen
imowledge --help                     # and: imowledge <command> --help
```

The full log is in `imowledge_data/imowledge.log`.

## Report metrics

Per model: processed and failed images, success rate, average / median / p95 seconds,
images per hour, valid-on-first-try rate, entities and relations per image, token use and
speed, and share of records you had to correct. These measure speed and reliability.
**They are not accuracy**: that needs hand-labelled images.

## Python

```python
from imowledge import Imowledge

kb = Imowledge("./knowledge", model="ollama:gemma4")
kb.add("./images")

for hit in kb.search("login"):
    print(hit.record.data["title"], hit.record.source, hit.record.image_path)

kb.entities("redis")                              # graph nodes with source images
kb.query(source="service", relationship="connects to", target="Redis")
kb.correct("<image id>", {"title": "Better title"})
kb.remove("<image id>")
kb.merge_entities("Postgres", "PostgreSQL")        # also rename_entity
kb.delete_entity("Logo"); kb.restore_entity("Logo")
kb.duplicates(); kb.related("<image id>"); kb.report()

from imowledge.export import export
export(kb.images(), "graph.html")                 # also .json, .graphml
```

## Your own schema

```python
from imowledge import Extraction

class Invoice(Extraction):
    vendor: str = ""
    total: float | None = None

kb = Imowledge(model="ollama:gemma4", schema=Invoice, instructions="Amounts are in euros.")
```

CLI: `imowledge --schema examples.invoice_schema:Invoice add ./invoices`

## How information is linked

- Each distinct image is stored once (by content hash).
- Named things (`identifiable`) become one node across images, ignoring case, spaces,
  hyphens and Persian/Arabic letter variants. Generic objects ("laptop") stay separate.
- A repeated relation is one edge that lists all its source images.
- New images are read with the known names as a hint, so spelling stays consistent.
- Renames, merges and deletions are reversible rules: extracted data is not destroyed.
  They apply by name, to every entity with that name.

## Limitations

- Accuracy depends on the model. Check numbers and arrow directions.
- Different names for one thing are only suggested (`duplicates`), not merged.
- Semantic search and graph building are in memory: meant for thousands of images, not millions.
- Images already stored are skipped; use `--force` after changing model or schema.
- Multi-page TIFF: first page only.
- The web service has **no authentication**. Keep it on localhost. Set
  `IMOWLEDGE_ALLOWED_HOSTS` if you serve it under another host name.

## Development

```bash
pip install -e ".[dev]"
ruff check . && pytest
IMOWLEDGE_TEST_MODEL=ollama:gemma4 pytest   # also test a real model
```

## Publishing

See [PUBLISHING.md](PUBLISHING.md).

## License

Apache-2.0. The bundled `force-graph` and `3d-force-graph` are MIT licensed.
