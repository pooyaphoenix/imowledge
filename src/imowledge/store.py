"""SQLite storage. The database and image copies live in one folder."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .models import ImageRecord
from .text import normalize, tokens

_COLUMNS = "id, source, file, data, model, schema_name, created, corrected"


def flatten(value) -> str:
    if isinstance(value, dict):
        return " ".join(flatten(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(flatten(v) for v in value)
    return "" if value is None or isinstance(value, bool) else str(value)


class SQLiteStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.images_dir = self.root / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS images (id TEXT PRIMARY KEY, source TEXT, file TEXT,"
                " data TEXT, model TEXT, schema_name TEXT, created TEXT, corrected INTEGER,"
                " embedder TEXT, vector TEXT)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (ts TEXT, model TEXT, image_id TEXT, file TEXT,"
                " status TEXT, seconds REAL, input_tokens INTEGER, output_tokens INTEGER,"
                " retries INTEGER, entities INTEGER, relations INTEGER, error TEXT)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS rules (key TEXT PRIMARY KEY, target TEXT)")
            db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts USING fts5(id UNINDEXED, body)")

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.root / "imowledge.db", timeout=30)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _record(self, row) -> ImageRecord:
        return ImageRecord(
            id=row[0], source=row[1], image_path=self.images_dir / row[2],
            data=json.loads(row[3]), model=row[4], schema_name=row[5], created=row[6],
            corrected=bool(row[7]),
        )

    def save(self, record: ImageRecord, embedder: str | None = None, vector=None) -> None:
        values = (
            record.id, record.source, record.image_path.name,
            json.dumps(record.data, ensure_ascii=False), record.model, record.schema_name,
            record.created, int(record.corrected), embedder,
            json.dumps(vector) if vector else None,
        )
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO images VALUES (?,?,?,?,?,?,?,?,?,?)", values)
            db.execute("DELETE FROM fts WHERE id = ?", (record.id,))
            body = normalize(flatten(record.data) + " " + Path(record.source).stem)
            db.execute("INSERT INTO fts VALUES (?, ?)", (record.id, body))

    def get(self, image_id: str) -> ImageRecord | None:
        with self._db() as db:
            row = db.execute(
                f"SELECT {_COLUMNS} FROM images WHERE id = ?", (image_id,)
            ).fetchone()
        return self._record(row) if row else None

    def all(self) -> list[ImageRecord]:
        with self._db() as db:
            rows = db.execute(f"SELECT {_COLUMNS} FROM images ORDER BY created, id").fetchall()
        return [self._record(r) for r in rows]

    def delete(self, image_id: str) -> bool:
        record = self.get(image_id)
        if not record:
            return False
        with self._db() as db:
            db.execute("DELETE FROM images WHERE id = ?", (image_id,))
            db.execute("DELETE FROM fts WHERE id = ?", (image_id,))
        record.image_path.unlink(missing_ok=True)
        return True

    def text_search(self, query: str) -> list[str]:
        """Ids ranked by BM25. All words must match; falls back to any word."""
        terms = [f'"{t}"*' for t in tokens(query)]
        if not terms:
            return []
        sql = "SELECT id FROM fts WHERE fts MATCH ? ORDER BY rank"
        with self._db() as db:
            rows = db.execute(sql, (" AND ".join(terms),)).fetchall()
            if not rows:
                rows = db.execute(sql, (" OR ".join(terms),)).fetchall()
        return [r[0] for r in rows]

    def vectors(self, embedder: str) -> dict[str, list[float]]:
        with self._db() as db:
            rows = db.execute(
                "SELECT id, vector FROM images WHERE embedder = ? AND vector IS NOT NULL",
                (embedder,),
            ).fetchall()
        return {i: json.loads(v) for i, v in rows}

    def add_run(self, **run) -> None:
        columns = ", ".join(run)
        marks = ", ".join("?" * len(run))
        with self._db() as db:
            db.execute(f"INSERT INTO runs ({columns}) VALUES ({marks})", tuple(run.values()))

    def runs(self) -> list[dict]:
        with self._db() as db:
            db.row_factory = sqlite3.Row
            return [dict(r) for r in db.execute("SELECT * FROM runs ORDER BY ts")]

    def rules(self) -> dict[str, str | None]:
        with self._db() as db:
            return dict(db.execute("SELECT key, target FROM rules"))

    def set_rule(self, key: str, target: str | None) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO rules VALUES (?, ?)", (key, target))

    def drop_rule(self, key: str) -> bool:
        with self._db() as db:
            return db.execute("DELETE FROM rules WHERE key = ?", (key,)).rowcount > 0
