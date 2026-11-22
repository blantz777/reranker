"""Unit tests for rerank_server: the cross-encoder is replaced by a fake, so no model is loaded."""

import contextlib
import importlib
import sys
import threading
import time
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


# ---------------------------------------------------------------------------
# Model lock
# ---------------------------------------------------------------------------


class ConcurrencyProbe:
    """A fake model whose predict takes a while and records how many calls overlapped."""

    def __init__(self):
        self.active = 0
        self.max_active = 0
        self.calls = 0
        self.guard = threading.Lock()

    def predict(self, pairs):
        with self.guard:
            self.active += 1
            self.calls += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.05)
        with self.guard:
            self.active -= 1
        return FakeScores(0.5 for _ in pairs)


def call_concurrently(server, n):
    request = server.RerankRequest(query="q", texts=["a", "b"])
    start = threading.Barrier(n)
    results = []

    def worker():
        start.wait()
        results.append(server.rerank(request))

    threads = [threading.Thread(target=worker) for _ in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def test_concurrent_predict_calls_are_serialized(server, monkeypatch):
    probe = ConcurrencyProbe()
    monkeypatch.setattr(server, "model", probe)
    results = call_concurrently(server, 6)
    assert probe.calls == 6
    assert probe.max_active == 1
    assert len(results) == 6


def test_without_the_lock_the_probe_sees_overlap(server, monkeypatch):
    """Control for the test above: shows the probe would notice concurrent calls."""
    probe = ConcurrencyProbe()
    monkeypatch.setattr(server, "model", probe)
    monkeypatch.setattr(server, "model_lock", contextlib.nullcontext())
    call_concurrently(server, 6)
    assert probe.max_active > 1


def test_lock_is_released_after_a_scoring_error(server, client):
    server.model.fail = True
    assert client.post("/rerank", json={"query": "q", "texts": ["a"]}).status_code == 500
    assert not server.model_lock.locked()


# ---------------------------------------------------------------------------
# Caps and truncate
# ---------------------------------------------------------------------------


class RecordingModel:
    def __init__(self):
        self.pairs = None

    def predict(self, pairs):
        self.pairs = pairs
        return FakeScores(0.1 for _ in pairs)


@pytest.fixture
def small_caps(server, monkeypatch):
    monkeypatch.setattr(server, "MAX_TEXTS", 3)
    monkeypatch.setattr(server, "MAX_TEXT_CHARS", 5)
    recorder = RecordingModel()
    monkeypatch.setattr(server, "model", recorder)
    return recorder


def test_defaults_are_256_texts_and_8000_chars(server):
    assert server.MAX_TEXTS == 256
    assert server.MAX_TEXT_CHARS == 8000


def test_texts_at_the_cap_are_accepted(client, small_caps):
    response = client.post("/rerank", json={"query": "q", "texts": ["a", "b", "c"]})
    assert response.status_code == 200
    assert len(response.json()) == 3


def test_too_many_texts_are_refused_with_413(client, small_caps):
    response = client.post("/rerank", json={"query": "q", "texts": ["a"] * 4})
    assert response.status_code == 413
    assert "4 texts" in response.json()["detail"]
    assert small_caps.pairs is None


def test_too_many_texts_are_refused_even_with_truncate(client, small_caps):
    body = {"query": "q", "texts": ["a"] * 4, "truncate": True}
    assert client.post("/rerank", json=body).status_code == 413


def test_truncate_true_cuts_long_texts_and_query(client, small_caps):
    body = {"query": "query!!", "texts": ["short", "much too long"], "truncate": True}
    response = client.post("/rerank", json=body)
    assert response.status_code == 200
    assert small_caps.pairs == [("query", "short"), ("query", "much ")]


def test_truncate_defaults_to_true(client, small_caps):
    response = client.post("/rerank", json={"query": "q", "texts": ["much too long"]})
    assert response.status_code == 200
    assert small_caps.pairs == [("q", "much ")]


def test_truncate_null_counts_as_true(client, small_caps):
    body = {"query": "q", "texts": ["much too long"], "truncate": None}
    assert client.post("/rerank", json=body).status_code == 200
    assert small_caps.pairs == [("q", "much ")]


def test_truncate_false_refuses_a_long_text_with_413(client, small_caps):
    body = {"query": "q", "texts": ["ok", "much too long"], "truncate": False}
    response = client.post("/rerank", json=body)
    assert response.status_code == 413
    assert "texts[1]" in response.json()["detail"]
    assert small_caps.pairs is None


def test_truncate_false_refuses_a_long_query_with_413(client, small_caps):
    body = {"query": "much too long", "texts": ["ok"], "truncate": False}
    response = client.post("/rerank", json=body)
    assert response.status_code == 413
    assert "query" in response.json()["detail"]


def test_truncate_false_accepts_texts_within_the_cap(client, small_caps):
    body = {"query": "q", "texts": ["12345"], "truncate": False}
    assert client.post("/rerank", json=body).status_code == 200
    assert small_caps.pairs == [("q", "12345")]


# ---------------------------------------------------------------------------
# Environment configuration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [(None, 7), ("", 7), ("  ", 7), ("12", 12), ("abc", 7), ("0", 7), ("-3", 7)],
)
def test_env_int(server, monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("RERANKER_TEST_INT", raising=False)
    else:
        monkeypatch.setenv("RERANKER_TEST_INT", raw)
    assert server.env_int("RERANKER_TEST_INT", 7) == expected
