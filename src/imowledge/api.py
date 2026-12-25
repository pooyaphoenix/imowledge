"""FastAPI web service and graph viewer."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
)
from pydantic import BaseModel, ValidationError

from .core import SUFFIXES, Imowledge
from .export import FORMATS, export, graph_data, viewer_html
from .logs import log
from .report import to_markdown

MAX_UPLOAD = 25 * 1024 * 1024


class Rename(BaseModel):
    source: str
    target: str


def create_app(kb: Imowledge) -> FastAPI:
    """The service has no authentication: keep it on localhost or behind a proxy."""
    app = FastAPI(title="Imowledge", version="0.1.2")
    hosts = os.getenv("IMOWLEDGE_ALLOWED_HOSTS", "localhost,127.0.0.1")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts.split(","))

    @app.middleware("http")
    async def same_origin(request: Request, call_next):
        origin = request.headers.get("origin")
        if origin and request.method not in ("GET", "HEAD"):
            if urlsplit(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail": "Cross-origin request refused"}, 403)
        return await call_next(request)

    def record(image_id: str):
        try:
            return kb.get(image_id)
        except KeyError as error:
            raise HTTPException(404, "Image not found") from error

    @app.get("/", response_class=HTMLResponse)
    def viewer():
        return viewer_html(None)

    @app.get("/graph")
    def graph():
        return graph_data(kb.images(), lambda r: f"images/{r.id}/file", kb.store.rules())

    @app.post("/images")
    def add(file: UploadFile):
        name = Path(file.filename or "upload").name
        suffix = Path(name).suffix.lower()
        if suffix not in SUFFIXES:
            raise HTTPException(415, "Unsupported image type")
        content = file.file.read(MAX_UPLOAD + 1)
        if len(content) > MAX_UPLOAD:
            raise HTTPException(413, "Image is larger than 25 MB")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / f"upload{suffix}"
            path.write_bytes(content)
            try:
                report = kb.add(path, source=name)
            except RuntimeError as error:
                raise HTTPException(503, str(error)) from error
        if report.failed:
            raise HTTPException(422, next(iter(report.failed.values())))
        return report

    @app.get("/images")
    def images():
        return kb.images()

    @app.get("/images/{image_id}")
    def image(image_id: str):
        return record(image_id)

    @app.get("/images/{image_id}/file")
    def image_file(image_id: str):
        return FileResponse(record(image_id).image_path)

    @app.patch("/images/{image_id}")
    def correct(image_id: str, changes: dict):
        record(image_id)
        try:
            return kb.correct(image_id, changes)
        except ValidationError as error:
            raise HTTPException(422, str(error)) from error

    @app.delete("/images/{image_id}")
    def remove(image_id: str):
        record(image_id)
        return {"removed": kb.remove(image_id)}

    @app.get("/search")
    def search(q: str, kind: str | None = None, limit: int = 10):
        return kb.search(q, kind, max(1, min(limit, 100)))

    @app.get("/entities")
    def entities(q: str = "", type: str | None = None):
        return kb.entities(q, type)

    @app.get("/ask")
    def ask(q: str):
        try:
            return kb.ask(q)
        except RuntimeError as error:
            raise HTTPException(503, str(error)) from error

    @app.get("/images/{image_id}/related")
    def related(image_id: str):
        record(image_id)
        return [{"id": r.id, "title": r.data.get("title") or r.source, "shared": names}
                for r, names in kb.related(image_id)]

    def entity_action(action, *args):
        try:
            action(*args)
        except (KeyError, ValueError) as error:
            raise HTTPException(404, str(error)) from error
        return {"ok": True}

    @app.post("/entities/rename")
    def rename(body: Rename):
        return entity_action(kb.merge_entities, body.source, body.target)

    @app.delete("/entities")
    def delete_entity(name: str):
        return entity_action(kb.delete_entity, name)

    @app.post("/entities/restore")
    def restore_entity(name: str):
        return {"restored": kb.restore_entity(name)}

    @app.get("/duplicates")
    def duplicates():
        return kb.duplicates()

    @app.get("/report")
    def report(format: str = "json"):
        data = kb.report()
        if format == "md":
            return PlainTextResponse(to_markdown(data))
        return data

    @app.get("/export/{fmt}")
    def download(fmt: str):
        if fmt not in FORMATS:
            raise HTTPException(404, "Unknown format")
        name = f"imowledge.{'zip' if fmt == 'csv' else fmt}"
        with tempfile.TemporaryDirectory() as folder:
            path = export(kb.images(), Path(folder) / name, kb.store.rules(), fmt)
            content = path.read_bytes()
        headers = {"Content-Disposition": f'attachment; filename="{name}"'}
        return Response(content, media_type="application/octet-stream", headers=headers)

    @app.get("/logs", response_class=PlainTextResponse)
    def logs(lines: int = 200):
        path = kb.store.root / "imowledge.log"
        if not path.exists():
            return ""
        text = path.read_text(encoding="utf-8", errors="replace")
        return "\n".join(text.splitlines()[-max(1, min(lines, 2000)):])

    log.debug("Web service ready")
    return app
