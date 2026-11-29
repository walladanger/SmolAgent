import threading
from pathlib import Path

import pytest
import requests

from app import (NO_TOOLS_WARNING, SEARCH_FALLBACK, ModelError, Models,
                 parse_library_search)

FIXTURE = Path(__file__).parent / "fixtures" / "ollama_search_qwen.html"


def test_parse_real_search_page():
    ms = parse_library_search(FIXTURE.read_text(encoding="utf-8"))
    names = [m.name for m in ms]
    assert "qwen3" in names and all("tools" in m.capabilities for m in ms)
    assert "8b" in next(m for m in ms if m.name == "qwen3").sizes
    q = next(m for m in ms if m.name == "qwen3")
    assert q.description and "tools" in q.capabilities and "8b" not in q.capabilities
    assert len(names) == len(set(names))


def test_parse_garbage_returns_empty():
    assert parse_library_search("<html><body>nothing</body></html>") == []
    assert parse_library_search("") == []


def test_pull_streams_progress_then_installed(fake_ollama_url):
    m = Models(fake_ollama_url)
    steps = list(m.pull("qwen3:8b"))
    assert steps[-1].status == "success" and any(s.total > 0 for s in steps)
    assert [i.name for i in m.installed()] == ["qwen3:8b"] and m.installed()[0].tools is True
    assert m.capabilities("qwen3:8b") == ["completion", "tools"]


def test_model_without_tools_flagged(fake_ollama_url):
    m = Models(fake_ollama_url)
    list(m.pull("notools:1b"))
    assert next(i for i in m.installed() if i.name == "notools:1b").tools is False


def test_delete_removes(fake_ollama_url):
    m = Models(fake_ollama_url)
    list(m.pull("qwen3:8b"))
    m.delete("qwen3:8b")
    assert m.installed() == []


def test_search_network_failure_is_empty(monkeypatch):
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError()))
    assert Models("http://x").search_library("qwen") == []


def test_search_uses_url_and_parses(monkeypatch):
    seen = {}

    class R:
        text = FIXTURE.read_text(encoding="utf-8")

        def raise_for_status(self):
            pass

    def fake_get(url, **kw):
        seen.update(url=url, **kw)
        return R()

    monkeypatch.setattr(requests, "get", fake_get)
    out = Models("http://x").search_library("qwen", timeout=3)
    assert out and seen["url"] == "https://ollama.com/search"
    assert seen["params"] == {"q": "qwen", "c": "tools"} and seen["timeout"] == 3
    assert "Mozilla" in seen["headers"]["User-Agent"]


def test_pull_cancel_stops_without_raising(fake_ollama_url):
    m = Models(fake_ollama_url)
    ev = threading.Event()
    ev.set()
    steps = list(m.pull("qwen3:8b", cancel=ev))
    assert steps[-1].status == "cancelled"
    assert not any(s.status == "success" for s in steps)


def test_pull_error_line_raises(monkeypatch):
    class R:
        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield b'{"status":"pulling","completed":1,"total":2}'
            yield b'{"error":"pull model manifest: file does not exist"}'

        def close(self):
            pass

    monkeypatch.setattr(requests, "post", lambda *a, **k: R())
    got = []
    with pytest.raises(ModelError, match="file does not exist"):
        for p in Models("http://x").pull("nope:1b"):
            got.append(p)
    assert len(got) == 1


def test_installed_survives_failing_show(fake_ollama_url, monkeypatch):
    m = Models(fake_ollama_url)
    list(m.pull("qwen3:8b"))
    monkeypatch.setattr(Models, "capabilities", lambda self, n: (_ for _ in ()).throw(requests.ConnectionError()))
    assert m.installed()[0].tools is None


def test_messages():
    assert "can't call tools" in NO_TOOLS_WARNING and "Type a model name" in SEARCH_FALLBACK
