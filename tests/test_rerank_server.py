# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Brian Lantz

"""Unit tests for rerank_server: the cross-encoder is replaced by a fake, so no model is loaded."""

import contextlib
import importlib
import sys
import threading
import time
import types

import pytest
from fastapi.testclient import TestClient


THIS_MACHINE = ("127.0.0.1", 50000)
ANOTHER_MACHINE = ("10.0.1.253", 50000)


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


class FakeVectors(list):
    """What encode returns: one row per input."""


class FakeSentenceTransformer:
    """Embeds a text as [length, number of words, 1 when normalized else 0]."""

    def __init__(self, name, device):
        self.name, self.device = name, device
        self.max_seq_length = None
        self.fail = False
        self.calls = []

    def encode(self, texts, normalize_embeddings=True, show_progress_bar=True):
        assert show_progress_bar is False
        if self.fail:
            raise RuntimeError("embed boom")
        self.calls.append((list(texts), normalize_embeddings))
        return FakeVectors([len(t), len(t.split()), 1 if normalize_embeddings else 0] for t in texts)


def load_server(*extra, key_file=None):
    fake = types.ModuleType("sentence_transformers")
    fake.CrossEncoder = FakeCrossEncoder
    fake.SentenceTransformer = FakeSentenceTransformer
    saved = sys.modules.get("sentence_transformers")
    sys.modules["sentence_transformers"] = fake
    argv = sys.argv
    key = ["--api-key-file", str(key_file)] if key_file is not None else []
    sys.argv = ["rerank_server.py", "--model", "test-model", "--device", "cpu", *key, *extra]
    try:
        sys.modules.pop("rerank_server", None)
        module = importlib.import_module("rerank_server")
    finally:
        sys.argv = argv
        if saved is not None:
            sys.modules["sentence_transformers"] = saved
    return module


@pytest.fixture(scope="module")
def server():
    return load_server()


@pytest.fixture(scope="module")
def embed_server():
    return load_server("--embed-model", "test-embed", "--embed-max-tokens", "512")


@pytest.fixture
def embed_client(embed_server):
    embed_server.embedder.fail = False
    embed_server.embedder.calls.clear()
    return TestClient(embed_server.app, client=THIS_MACHINE)


@pytest.fixture
def client(server):
    server.model.fail = False
    return TestClient(server.app, client=THIS_MACHINE)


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


# ---------------------------------------------------------------------------
# /embed
# ---------------------------------------------------------------------------


def test_without_an_embed_model_embed_answers_404(client):
    response = client.post("/embed", json={"inputs": ["a"]})
    assert response.status_code == 404
    assert "--embed-model" in response.json()["detail"]


def test_health_without_an_embed_model_names_none(client):
    assert "embed_model" not in client.get("/health").json()


def test_embed_model_is_loaded_warmed_and_capped(embed_server):
    model = embed_server.embedder
    assert (model.name, model.device, model.max_seq_length) == ("test-embed", "cpu", 512)


def test_health_names_the_embed_model(embed_client):
    assert embed_client.get("/health").json() == {
        "status": "ok", "model": "test-model", "embed_model": "test-embed"}


def test_embed_returns_one_vector_per_input_in_order(embed_server, embed_client):
    response = embed_client.post("/embed", json={"inputs": ["one two", "three"]})
    assert response.status_code == 200
    assert response.json() == [[7.0, 2.0, 1.0], [5.0, 1.0, 1.0]]
    assert embed_server.embedder.calls == [(["one two", "three"], True)]


def test_embed_accepts_a_single_string(embed_client):
    assert embed_client.post("/embed", json={"inputs": "hi"}).json() == [[2.0, 1.0, 1.0]]


def test_embed_can_skip_normalizing(embed_client):
    body = {"inputs": ["hi"], "normalize": False}
    assert embed_client.post("/embed", json=body).json() == [[2.0, 1.0, 0.0]]


def test_embed_of_nothing_is_an_empty_list(embed_server, embed_client):
    assert embed_client.post("/embed", json={"inputs": []}).json() == []
    assert embed_server.embedder.calls == []


def test_embed_error_returns_500(embed_server, embed_client):
    embed_server.embedder.fail = True
    response = embed_client.post("/embed", json={"inputs": ["a"]})
    assert response.status_code == 500
    assert response.json() == {"detail": "embed boom"}
    assert not embed_server.embed_lock.locked()


def test_embed_caps_inputs_and_cuts_long_ones(embed_server, embed_client, monkeypatch):
    monkeypatch.setattr(embed_server, "MAX_TEXTS", 2)
    monkeypatch.setattr(embed_server, "MAX_TEXT_CHARS", 3)
    assert embed_client.post("/embed", json={"inputs": ["a", "b", "c"]}).status_code == 413
    assert embed_client.post("/embed", json={"inputs": ["abcdef"]}).json() == [[3.0, 1.0, 1.0]]
    refused = embed_client.post("/embed", json={"inputs": ["abcdef"], "truncate": False})
    assert refused.status_code == 413
    assert "inputs[0]" in refused.json()["detail"]


# ---------------------------------------------------------------------------
# GPU cache (reranker#3)
# ---------------------------------------------------------------------------


class FakeMps:
    def __init__(self):
        self.emptied = 0

    def empty_cache(self):
        self.emptied += 1

    def driver_allocated_memory(self):
        return 3 * 2**30

    def current_allocated_memory(self):
        return 1 * 2**30


@pytest.fixture
def fake_mps(monkeypatch):
    mps = FakeMps()
    torch = types.ModuleType("torch")
    torch.mps = mps
    monkeypatch.setitem(sys.modules, "torch", torch)
    return mps


@pytest.fixture
def on_mps(server, embed_server, monkeypatch, fake_mps):
    monkeypatch.setattr(server.args, "device", "mps")
    monkeypatch.setattr(embed_server.args, "device", "mps")
    return fake_mps


def test_on_cpu_nothing_is_released_and_health_has_no_gpu_memory(server, client, fake_mps):
    assert client.post("/rerank", json={"query": "q", "texts": ["a"]}).status_code == 200
    assert fake_mps.emptied == 0
    assert "gpu_memory" not in client.get("/health").json()


def test_on_mps_a_rerank_releases_the_cache(client, on_mps):
    assert client.post("/rerank", json={"query": "q", "texts": ["a", "b"]}).status_code == 200
    assert on_mps.emptied == 1


def test_on_mps_a_failed_rerank_still_releases_the_cache(server, client, on_mps):
    server.model.fail = True
    assert client.post("/rerank", json={"query": "q", "texts": ["a"]}).status_code == 500
    assert on_mps.emptied == 1


def test_on_mps_an_embed_releases_the_cache(embed_client, on_mps):
    assert embed_client.post("/embed", json={"inputs": ["a"]}).status_code == 200
    assert on_mps.emptied == 1


def test_on_mps_a_failed_embed_still_releases_the_cache(embed_server, embed_client, on_mps):
    embed_server.embedder.fail = True
    assert embed_client.post("/embed", json={"inputs": ["a"]}).status_code == 500
    assert on_mps.emptied == 1


def test_on_mps_health_reports_gpu_memory(client, on_mps):
    assert client.get("/health").json()["gpu_memory"] == {"driver_mb": 3072, "current_mb": 1024}


def test_the_log_separates_waiting_from_scoring(client, caplog):
    with caplog.at_level("INFO"):
        client.post("/rerank", json={"query": "q", "texts": ["a"]})
    assert any("Reranked 1 chunks in" in r.message and "waited" in r.message for r in caplog.records)


# --- who may call (reranker#4) -------------------------------------------------------------------

@pytest.fixture(scope="module")
def keyed(tmp_path_factory):
    path = tmp_path_factory.mktemp("keys") / "reranker.api-key"
    path.write_text("s3cret-key\n", encoding="utf-8")
    return load_server("--embed-model", "test-embed", key_file=path)


def from_elsewhere(module):
    return TestClient(module.app, client=ANOTHER_MACHINE)


def test_a_caller_on_this_machine_needs_no_key(keyed):
    here = TestClient(keyed.app, client=THIS_MACHINE)
    assert here.get("/health").status_code == 200
    assert here.post("/rerank", json={"query": "q", "texts": ["a"]}).status_code == 200


@pytest.mark.parametrize("address", ["::1", "127.0.0.2", "::ffff:127.0.0.1"])
def test_every_loopback_form_counts_as_this_machine(keyed, address):
    assert TestClient(keyed.app, client=(address, 1)).get("/health").status_code == 200


def test_another_machine_without_a_key_gets_401(keyed):
    response = from_elsewhere(keyed).post("/embed", json={"inputs": ["a"]})
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_another_machine_with_the_wrong_key_gets_401(keyed):
    response = from_elsewhere(keyed).get("/health", headers={"Authorization": "Bearer nope"})
    assert response.status_code == 401


def test_a_key_without_the_word_bearer_gets_401(keyed):
    response = from_elsewhere(keyed).get("/health", headers={"Authorization": "s3cret-key"})
    assert response.status_code == 401


def test_another_machine_with_the_key_is_answered(keyed):
    other = from_elsewhere(keyed)
    headers = {"Authorization": "Bearer s3cret-key"}
    assert other.get("/health", headers=headers).status_code == 200
    assert other.post("/embed", json={"inputs": ["a b"]}, headers=headers).json() == [[3, 2, 1]]


def test_the_key_file_may_have_trailing_spaces_and_more_lines(tmp_path):
    path = tmp_path / "key"
    path.write_text("  abc  \nignored\n", encoding="utf-8")
    assert load_server(key_file=path).API_KEY == "abc"


def test_without_a_key_file_another_machine_is_always_refused(server):
    assert server.API_KEY == ""
    other = from_elsewhere(server)
    assert other.get("/health").status_code == 401
    assert other.get("/health", headers={"Authorization": "Bearer "}).status_code == 401


def test_an_unreadable_key_file_refuses_other_machines_and_says_so(tmp_path, caplog):
    with caplog.at_level("ERROR"):
        module = load_server(key_file=tmp_path / "missing")
    assert module.API_KEY == ""
    assert any("Can't read the API key file" in r.message for r in caplog.records)
    assert from_elsewhere(module).get("/health").status_code == 401


def test_a_client_with_no_address_is_not_this_machine(server):
    assert server.from_this_machine(None) is False
    assert server.from_this_machine("not-an-address") is False
