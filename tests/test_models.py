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


# ---- load / unload / role slots (Task 4) ----
from app import Ensure, Loaded, RoleSlots  # noqa: E402


def _cfg(url, **body):
    requests.post(url + "/_config", json=body, timeout=5).raise_for_status()


def _reqs(url):
    return requests.get(url + "/_requests", timeout=5).json()["requests"]


def _last(url, path="/api/generate"):
    return requests.get(url + "/_last", params={"path": path}, timeout=5).json()


def _seed(url, vram=None, **extra):
    models = {"big": {"size": 3000}, "small": {"size": 1000}}
    for k, v in extra.items():
        models[k] = {**models.get(k, {}), **v}
    body = {"models": models}
    if vram is not None:
        body["vram"] = vram
    _cfg(url, **body)


def _gens(url):
    return [tuple(g) for g in requests.get(url + "/_generates", timeout=5).json()["generates"]]


def _gen_posts(url):
    return [r for r in _reqs(url) if r == "POST /api/generate"]


def test_preload_sends_num_ctx(fake_ollama_url):
    _seed(fake_ollama_url, **{"a:1": {"size": 100}})
    assert Models(fake_ollama_url).load("a:1", 32768) == 1.0
    assert _last(fake_ollama_url) == {"model": "a:1", "keep_alive": -1, "options": {"num_ctx": 32768}}


def test_unload_and_loaded(fake_ollama_url):
    _seed(fake_ollama_url)
    m = Models(fake_ollama_url)
    m.load("big", 4096)
    assert m.loaded() == [Loaded("big", 3000, 3000)]
    m.unload("big")
    assert m.loaded() == []
    assert _last(fake_ollama_url) == {"model": "big", "keep_alive": 0}


def test_load_error_raises(fake_ollama_url):
    with pytest.raises(ModelError):
        Models(fake_ollama_url).load("ghost", 4096)


def test_preload_both_fit(fake_ollama_url):
    _seed(fake_ollama_url)
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload("big", "small", swapping=True)
    assert rep.both_fit is True and rep.resident == ["big", "small"]
    assert set(rep.load_s) == {"big", "small"} and rep.notices == []


def test_preload_same_model(fake_ollama_url):
    _seed(fake_ollama_url)
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload("big", "big", swapping=True)
    assert rep.both_fit is True and rep.resident == ["big"]
    assert len(_gen_posts(fake_ollama_url)) == 1


def _tight(url, swapping):
    _seed(url, vram=3500)
    m = Models(url)
    return m, RoleSlots(m, 4096, True).preload("big", "small", swapping=swapping)


def test_preload_swap_when_not_fit(fake_ollama_url):
    m, rep = _tight(fake_ollama_url, True)
    assert rep.both_fit is False and rep.resident == ["big"] and rep.notices == []
    assert m.loaded() == [Loaded("big", 3000, 3000)]
    assert _gens(fake_ollama_url) == [("big", -1), ("small", -1), ("big", 0), ("small", 0), ("big", -1)]


def test_preload_no_swap_notice(fake_ollama_url):
    m, rep = _tight(fake_ollama_url, False)
    assert rep.both_fit is False and rep.resident == ["big"]
    assert len(rep.notices) == 1
    assert "swapping is off" in rep.notices[0] and "preset A or C" in rep.notices[0]
    assert m.loaded() == [Loaded("big", 3000, 3000)]


def test_preload_slow_load_hint(fake_ollama_url):
    _seed(fake_ollama_url, big={"load_ns": 25_000_000_000})
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload("big", "small", swapping=True)
    assert len(rep.notices) == 1
    assert "slow drive" in rep.notices[0] and "Model swapping" in rep.notices[0]
    assert rep.load_s["big"] == 25.0
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload("big", "small", swapping=False)
    assert rep.notices == []


def test_preload_cloud_role(fake_ollama_url):
    _seed(fake_ollama_url)
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload("big", None, True)
    assert rep.both_fit is True and rep.resident == ["big"] and set(rep.load_s) == {"big"}
    assert len(_gen_posts(fake_ollama_url)) == 1


def test_ensure_swaps(fake_ollama_url):
    _seed(fake_ollama_url, vram=3500)
    m = Models(fake_ollama_url)
    s = RoleSlots(m, 4096, True)
    rep = s.preload("big", "small", True)
    assert s.ensure("small", "big", True, rep.both_fit) == Ensure("small", 1.0, False)
    assert m.loaded() == [Loaded("small", 1000, 1000)]
    assert _gens(fake_ollama_url)[-2:] == [("big", 0), ("small", -1)]  # unload before load


def test_ensure_no_swap_falls_back(fake_ollama_url):
    _seed(fake_ollama_url, vram=3500)
    m = Models(fake_ollama_url)
    m.load("big", 4096)
    n = len(_reqs(fake_ollama_url))
    assert RoleSlots(m, 4096, True).ensure("small", "big", False, False) == Ensure("big", None, True)
    assert [r for r in _reqs(fake_ollama_url)[n:] if "generate" in r] == []


def test_ensure_resident_or_empty(fake_ollama_url):
    _seed(fake_ollama_url)
    m = Models(fake_ollama_url)
    s = RoleSlots(m, 4096, True)
    assert s.ensure("big", None, False, True) == Ensure("big", None, False)  # nothing resident
    m.load("big", 4096)
    n = len(_gen_posts(fake_ollama_url))
    assert s.ensure("big", "small", True, False) == Ensure("big", None, False)
    assert len(_gen_posts(fake_ollama_url)) == n


def test_ensure_cpu_mode(fake_ollama_url):
    _seed(fake_ollama_url, vram=0)
    m = Models(fake_ollama_url)
    m.load("big", 4096)
    assert m.loaded() == [Loaded("big", 3000, 0)]
    n = len(_gen_posts(fake_ollama_url))
    assert RoleSlots(m, 4096, False).ensure("big", None, False, True) == Ensure("big", None, False)
    assert len(_gen_posts(fake_ollama_url)) == n


def test_preload_single_model_not_fitting(fake_ollama_url):
    _seed(fake_ollama_url, vram=2000)  # big (3000) can't be fully on the GPU
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload("big", "big", swapping=False)
    assert rep.both_fit is True and rep.resident == ["big"] and rep.notices == []
    assert _gens(fake_ollama_url) == [("big", -1)]


def test_preload_cloud_thorough_quick_not_fitting(fake_ollama_url):
    _seed(fake_ollama_url, vram=500)
    rep = RoleSlots(Models(fake_ollama_url), 4096, True).preload(None, "small", False)
    assert rep.both_fit is True and rep.resident == ["small"] and rep.notices == []
    assert _gens(fake_ollama_url) == [("small", -1)]


def test_load_without_load_duration_uses_wall_clock(fake_ollama_url):
    _seed(fake_ollama_url, big={"no_load_duration": True})
    m = Models(fake_ollama_url)
    s = m.load("big", 4096)
    assert 0 < s < 10
    assert m.load("small", 4096) == 1.0
