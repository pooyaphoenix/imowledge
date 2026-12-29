import json
import os

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imowledge import Extraction, Imowledge
from imowledge.api import create_app
from imowledge.export import export

REPLY = {
    "kind": "diagram",
    "title": "Auth architecture",
    "summary": "معماری سرويس ورود",
    "text": "API -> Redis </script>",
    "entities": [
        {"name": "API", "type": "service", "identifiable": True},
        {"name": "Redis", "type": "database", "identifiable": True, "attributes": {"port": 6379}},
        {"name": "laptop", "type": "device"},
    ],
    "relations": [{"source": "API", "relation": "connects to", "target": "Redis"}],
}


class Fake:
    name = "fake:model"

    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, prompt, image=None, schema=None):
        if image is None:
            return "Redis [1]"
        return self.replies.pop(0) if self.replies else json.dumps(REPLY)


@pytest.fixture
def images(tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    Image.new("RGB", (40, 40), "red").save(folder / "a.png")
    Image.new("RGB", (40, 40), "blue").save(folder / "b.tiff")
    Image.new("RGB", (40, 40), "red").save(folder / "copy.png")
    return folder


@pytest.fixture
def kb(tmp_path, images):
    kb = Imowledge(tmp_path / "data", model=Fake())
    report = kb.add(images)
    assert (len(report.added), len(report.skipped), report.failed) == (2, 1, {})
    return kb


def test_incremental_and_merging(kb, images):
    assert len(kb.add(images).skipped) == 3
    assert len(kb.entities("redis")) == 1  # identifiable: merged
    assert len(kb.entities("redis")[0].sources) == 2
    assert len(kb.entities("laptop")) == 2  # generic: kept apart


def test_search_and_query(kb):
    hit = kb.search("سرویس")[0]  # Persian yeh matches Arabic yeh
    assert hit.record.image_path.exists()
    assert kb.search("redis", kind="table") == []
    assert kb.search('"; DROP') == []
    fact, = kb.query("service", "connected to", "Redis")
    assert len(fact.images) == 2  # one edge, two sources
    assert kb.entities(attributes={"port": 6379})[0].name == "Redis"
    assert kb.ask("redis?").sources


def test_correction_survives_force(kb, images):
    image_id = kb.images()[0].id
    kb.correct(image_id[:12], {"title": "Fixed"})
    kb.add(images, force=True)
    assert kb.get(image_id).data["title"] == "Fixed"
    assert kb.remove(image_id)
    assert len(kb.images()) == 1


def test_custom_schema_retry_and_bad_file(tmp_path, images):
    class Invoice(Extraction):
        total: float

    good = json.dumps({**REPLY, "total": 42})
    kb = Imowledge(tmp_path / "d", model=Fake("not json", good), schema=Invoice)
    assert kb.add(images / "a.png").added
    assert kb.search("42")[0].record.data["total"] == 42
    (images / "broken.png").write_bytes(b"nope")
    assert kb.add(images / "broken.png").failed


def test_exports(kb, tmp_path):
    for name in ("g.html", "g.json", "g.graphml"):
        assert export(kb.images(), tmp_path / name).stat().st_size > 0
    assert "API -> Redis </script>" not in (tmp_path / "g.html").read_text()


def test_api(kb, images):
    client = TestClient(create_app(kb), base_url="http://localhost")
    assert client.get("/").status_code == 200
    assert len(client.get("/graph").json()["images"]) == 2
    image_id = client.get("/search", params={"q": "redis"}).json()[0]["record"]["id"]
    assert client.get(f"/images/{image_id}/file").status_code == 200
    with (images / "a.png").open("rb") as f:
        assert client.post("/images", files={"file": ("a.png", f)}).status_code == 200
    evil = {"origin": "https://evil.example"}
    assert client.delete(f"/images/{image_id}", headers=evil).status_code == 403
    assert client.get("/images/missing").status_code == 404


def test_empty_env_means_unset(tmp_path, monkeypatch):
    monkeypatch.setenv("IMOWLEDGE_MODEL", "")
    monkeypatch.setenv("IMOWLEDGE_EMBED_MODEL", "")
    kb = Imowledge(tmp_path / "e")
    assert kb.model is None and kb.embedder is None


@pytest.mark.skipif(not os.getenv("IMOWLEDGE_TEST_MODEL"), reason="set IMOWLEDGE_TEST_MODEL")
def test_real_model(tmp_path, images):
    kb = Imowledge(tmp_path / "real", model=os.environ["IMOWLEDGE_TEST_MODEL"])
    assert kb.add(images / "a.png").added


def test_entity_rules_linking_and_report(kb, images):
    kb.rename_entity("Redis", "Redis Cache")
    assert kb.entities("redis")[0].name == "Redis Cache"
    kb.add(images, force=True)  # rules survive re-processing
    assert kb.entities("redis")[0].name == "Redis Cache"
    assert kb.restore_entity("Redis")
    kb.delete_entity("Redis")
    assert not kb.entities("redis") and not kb.query(target="Redis")
    kb.restore_entity("redis")
    first, second = kb.images()
    assert kb.related(first.id)[0][0].id == second.id
    report = kb.report()
    assert report["totals"]["shared_entities"] == 2
    assert report["models"]["fake:model"]["success_rate_pct"] == 100


def test_spelling_variants_become_one_node(tmp_path, images):
    def reply(name):
        entity = {"name": name, "type": "database", "identifiable": True}
        return json.dumps({"entities": [entity]})

    model = Fake(reply("PostgreSQL"), reply("postgre-sql"))
    kb = Imowledge(tmp_path / "v", model=model)
    kb.add(images)
    node, = kb.entities()
    assert len(node.sources) == 2


@pytest.mark.parametrize("fmt", ["html", "json", "jsonl", "csv", "md", "graphml", "cypher"])
def test_download_formats(kb, fmt):
    client = TestClient(create_app(kb), base_url="http://localhost")
    assert client.get(f"/export/{fmt}").content
    assert client.get("/report").json()["totals"]["images"] == 2


def test_benchmark_scores_known_rows():
    from imowledge.benchmark import (
        character_error_rate,
        score_benchmark,
        score_extraction,
        to_markdown,
    )
    from imowledge.models import Entity, Extraction, Relation

    gold = Extraction(
        text="API uses Redis",
        entities=[
            Entity(name="API", type="service"),
            Entity(name="Redis", type="database"),
            Entity(name="Cache", type="database"),
        ],
        relations=[Relation(source="API", relation="USES", target="Redis")],
    )
    predicted = Extraction(
        text="API use Redis",
        entities=[
            Entity(name="api", type="service"),
            Entity(name="Redis", type="database"),
            Entity(name="Queue", type="service"),
        ],
        relations=[Relation(source="api", relation="uses", target="Redis")],
    )
    scores = score_extraction(predicted, gold)
    assert scores["entity_precision"] == pytest.approx(2 / 3)
    assert scores["entity_recall"] == pytest.approx(2 / 3)
    assert scores["entity_f1"] == pytest.approx(2 / 3)
    assert scores["relation_f1"] == 1.0
    assert scores["text_cer"] == pytest.approx(1 / 14)

    assert character_error_rate("", "") == 0.0
    assert character_error_rate("x", "") == 1.0
    assert character_error_rate("abc", "abc") == 0.0
    assert character_error_rate("abc", "adc") == pytest.approx(1 / 3)

    averaged = score_benchmark([(predicted, gold), (gold, gold)])
    assert averaged["images"] == 2
    assert averaged["entity_f1"] == pytest.approx(5 / 6)
    assert averaged["text_cer"] == pytest.approx(1 / 28)
    assert "| Entity F1 | 0.833 |" in to_markdown(averaged)
    assert score_benchmark([])["images"] == 0


def test_provider_specs():
    from imowledge.providers import get_provider

    for spec in ("ollama:gemma3:12b", "anthropic:m", "gemini:m", "openrouter:a/b", "lmstudio:m"):
        assert get_provider(spec).name == spec
    with pytest.raises(ValueError):
        get_provider("nope:m")
