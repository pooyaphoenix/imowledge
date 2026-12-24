"""Pydantic models. Subclass `Extraction` to extract your own fields."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Entity(BaseModel):
    name: str
    type: str = "object"
    attributes: dict[str, str] = Field(default_factory=dict)
    aliases: list[str] = Field(default_factory=list, description="Other names shown for it")
    identifiable: bool = Field(
        False,
        description="True only if the name points to one specific thing wherever it appears "
        "(a product, service, person named in text, invoice number). "
        "False for generic objects such as 'laptop' or 'box'.",
    )

    @field_validator("attributes", mode="before")
    @classmethod
    def _stringify(cls, value: Any) -> Any:
        if value is None:
            return {}
        if isinstance(value, dict):
            return {str(k): str(v) for k, v in value.items() if v is not None}
        return value


class Relation(BaseModel):
    source: str = Field(description="Name of an entity in `entities`")
    relation: str = Field(description="Short verb phrase in English, e.g. CONNECTS_TO, USES")
    target: str = Field(description="Name of an entity in `entities`")


class Extraction(BaseModel):
    """Default schema. Custom schemas must inherit from this class."""

    kind: str = Field("other", description="diagram, slide, table, chart, document, photo, other")
    title: str = ""
    summary: str = ""
    text: str = Field("", description="All readable text, in its original language")
    tags: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)


class ImageRecord(BaseModel):
    id: str
    source: str
    image_path: Path
    data: dict[str, Any]
    model: str
    schema_name: str
    created: str
    corrected: bool = False


class SearchHit(BaseModel):
    record: ImageRecord
    score: float
    matched_entities: list[str] = Field(default_factory=list)


class EntityHit(BaseModel):
    id: str
    name: str
    type: str
    attributes: dict[str, str]
    sources: list[ImageRecord]


class Fact(BaseModel):
    source: str
    relation: str
    target: str
    images: list[ImageRecord]


class AddReport(BaseModel):
    added: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    failed: dict[str, str] = Field(default_factory=dict)


class Answer(BaseModel):
    text: str
    sources: list[ImageRecord]
