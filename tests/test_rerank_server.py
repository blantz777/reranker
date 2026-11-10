"""Unit tests for rerank_server: the cross-encoder is replaced by a fake, so no model is loaded."""

import importlib
import sys
import types

import pytest
from fastapi.testclient import TestClient


class FakeScores(list):
    def tolist(self):
        return list(self)


class FakeCrossEncoder:
    """Scores a (query, text) pair by how many query words the text contains."""

    instances = []

    def __init__(self, name, device):
        self.name, self.device = name, device
        self.fail = False
        FakeCrossEncoder.instances.append(self)

    def predict(self, pairs):
        if self.fail:
            raise RuntimeError("boom")
        return FakeScores(
            sum(word in text for word in query.split()) / 10 for query, text in pairs
        )


@pytest.fixture(scope="module")
def server():
    fake = types.ModuleType("sentence_transformers")
    fake.CrossEncoder = FakeCrossEncoder
    saved = sys.modules.get("sentence_transformers")
    sys.modules["sentence_transformers"] = fake
    argv = sys.argv
    sys.argv = ["rerank_server.py", "--model", "test-model", "--device", "cpu"]
    try:
        sys.modules.pop("rerank_server", None)
        module = importlib.import_module("rerank_server")
    finally:
        sys.argv = argv
    yield module
    if saved is not None:
        sys.modules["sentence_transformers"] = saved


@pytest.fixture
def client(server):
    server.model.fail = False
    return TestClient(server.app)


def test_model_is_loaded_with_the_requested_name_and_device(server):
    assert server.model.name == "test-model"
    assert server.model.device == "cpu"


def test_health_reports_the_model(client):
    assert client.get("/health").json() == {"status": "ok", "model": "test-model"}


def test_rerank_sorts_by_score_and_keeps_original_indexes(client):
    body = {"query": "borg queen", "texts": ["nothing", "the borg queen", "borg cube"]}
    result = client.post("/rerank", json=body).json()
    assert [r["index"] for r in result] == [1, 2, 0]
    assert result[0]["score"] == pytest.approx(0.2)
    assert result == sorted(result, key=lambda r: r["score"], reverse=True)


def test_empty_texts_return_an_empty_list(client):
    assert client.post("/rerank", json={"query": "q", "texts": []}).json() == []


def test_scoring_error_returns_500_with_the_message(server, client):
    server.model.fail = True
    response = client.post("/rerank", json={"query": "q", "texts": ["a"]})
    assert response.status_code == 500
    assert response.json() == {"detail": "boom"}


def test_invalid_request_is_rejected(client):
    assert client.post("/rerank", json={"texts": ["a"]}).status_code == 422
