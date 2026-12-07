import json
import threading
import re

import pytest
import requests

import app
from app import (CLOUD_PROVIDERS, CloudError, ListManualsTool, ReadPageTool, SearchManualsTool, Settings,
                 SYSTEM_PROMPT, build_agent, build_model, cloud_key, find_citations, list_cloud_models,
                 set_cloud_key)
from conftest import ScriptedModel


def test_find_citations_handles_parens_case_and_bounds():
    pc = {"Bentley (2014) Brakes.pdf": 300, "sample.pdf": 2}
    a = "Do X (Bentley (2014) Brakes.pdf, p.12). Then (SAMPLE.PDF, page 2) and (sample.pdf, p.9) (sample.pdf, p.2)"
    assert find_citations(a, pc) == [("Bentley (2014) Brakes.pdf", 12), ("sample.pdf", 2)]


def test_find_citations_matches_basename_returns_full_key():
    assert find_citations("(x.pdf, p.3)", {"sub/x.pdf": 5}) == [("sub/x.pdf", 3)]


def test_read_page_unknown_file_is_message_not_error(lib_with_sample):
    out = ReadPageTool(lib_with_sample).forward(file="nope.pdf", page=1)
    assert out.startswith('No page 1 in "nope.pdf"') and "sample.pdf" in out


def test_read_page_basename_case_insensitive(lib_with_sample):
    assert "caliper" in ReadPageTool(lib_with_sample).forward(file="SAMPLE.pdf", page=1)


def test_read_page_includes_diagram_text(lib_with_sample):
    out = ReadPageTool(lib_with_sample).forward(file="sample.pdf", page=2)
    assert out.startswith("(sample.pdf, p.2)\n") and "[Diagram text]" in out and "RELAY 167" in out


def test_search_and_list_tools(lib_with_sample):
    out = SearchManualsTool(lib_with_sample).forward(query="remove caliper")
    assert out.startswith("[1] (sample.pdf, p.") and "caliper" in out.lower()
    first = out.splitlines()[0]
    assert re.match(r"^\[1\] \(sample\.pdf, p\.[12]\) \[(text|diagram)\] \S", first), first
    assert ListManualsTool(lib_with_sample).forward() == "sample.pdf (2 pages)"


def test_search_no_matches(tmp_home, embedder):
    from app import Library
    out = SearchManualsTool(Library(tmp_home, embedder)).forward(query="anything")
    assert out == 'No matches for "anything".'


def _answer(loop, model, q="how to remove caliper"):
    evs = list(loop.run(model, [{"role": "user", "content": q}]))
    return evs[-1]


def test_agent_flow_with_scripted_model(lib_with_sample):
    ans = _answer(build_agent(lib_with_sample, ScriptedModel()), ScriptedModel())
    assert ans.kind == "answer" and find_citations(ans.text, lib_with_sample.page_counts()) == [("sample.pdf", 1)]


def test_agent_config(lib_with_sample):
    ag = build_agent(lib_with_sample)
    assert ag.system == SYSTEM_PROMPT and ag.check is not None and isinstance(ag, app.OwnLoop)
    assert {"search", "read_page", "list_sources", "open"} <= set(ag.tools)
    assert {"search_manuals", "list_manuals"} <= set(ag.alias)  # v0.3 names still work
    assert build_agent(lib_with_sample, structured=True).system == SYSTEM_PROMPT + app.ANSWER_STYLE_PROMPT  # D2: Markdown


def test_completion_check_wants_opened_pages(lib_with_sample):
    check = app.answer_check(lib_with_sample, structured=False)
    ctx = app.LoopContext(stop=threading.Event())
    assert "open these pages" in check("Undo the bolts (sample.pdf, p.1).", ctx)[0]
    ctx.read.add(("sample.pdf", 1))
    assert check("Undo the bolts (sample.pdf, p.1).", ctx) == []
    assert check("Undo the bolts.", ctx) == ["cite the manual pages you used, as (File.pdf, p.N)"]
    sc = app.answer_check(lib_with_sample, structured=True)
    blob = json.dumps({"kind": "look", "steps": [{"title": "x", "text": "y", "page": {"file": "sample.pdf", "page": 2}}]})
    assert "sample.pdf p.2" in sc(blob, ctx)[0] and sc("not json yet", ctx) == []


def test_build_model_engine_uses_engine_url():
    m = build_model(Settings(provider="engine", thorough_model="qwen3:8b"), "thorough", "http://127.0.0.1:11435")
    assert m.model == "qwen3:8b" and isinstance(m.backend, app.OllamaBackend) and "11435" in m.backend.base


def test_build_model_ollama_url():
    m = build_model(Settings(provider="ollama", thorough_model="llama3.1", ollama_url="http://localhost:11434"),
                    "thorough")
    assert m.model == "llama3.1" and m.backend.base == "http://localhost:11434"


@pytest.mark.parametrize("provider", ["engine", "ollama"])
def test_local_role_model_kwargs(provider):
    s = Settings(provider=provider, thorough_model="big:1", quick_model="small:1", quick_think=False)
    url = "http://127.0.0.1:11435"
    m = build_model(s, "thorough", url)
    assert m.model == "big:1" and m.role == "thorough"
    assert m.backend.num_ctx == s.num_ctx and m.backend.keep_alive == -1
    assert m.think is True
    q = build_model(s, "quick", url)
    assert q.model == "small:1" and q.think is False
    n = build_model(s, "thorough", url, can_think=False, vision=True)
    assert n.think is None and n.vision is True  # no think switch for a model that can't think


def test_cloud_role_model(monkeypatch):
    store = {("SmolAgent", "anthropic_api_key"): "sk"}
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: store.get((s, u)))
    s = Settings(thorough_provider="anthropic", thorough_model="claude-x")
    m = build_model(s, "thorough")
    assert m.model == "claude-x" and isinstance(m.backend, app.AnthropicBackend) and m.backend.key == "sk"
    assert m.think is None and m.vision is True
    store.clear()
    with pytest.raises(CloudError) as e:
        build_model(s, "thorough")
    assert "Anthropic (Claude)" in str(e.value) and "API key" in str(e.value)


def test_cloud_key_helpers(monkeypatch):
    store = {}
    monkeypatch.setattr(app.keyring, "set_password", lambda s, u, k: store.__setitem__((s, u), k))
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: store.get((s, u)))
    set_cloud_key("openai", "sk-o")
    assert store == {("SmolAgent", "openai_api_key"): "sk-o"} and cloud_key("openai") == "sk-o"

    def boom(s, u):
        raise RuntimeError("no backend")
    monkeypatch.setattr(app.keyring, "get_password", boom)
    assert cloud_key("openai") is None
    assert set(CLOUD_PROVIDERS) == {"anthropic", "openai", "gemini"}


class _Resp:
    def __init__(self, data, status=200):
        self._d, self.status_code = data, status

    def json(self):
        return self._d

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error")


def _fake_get(data, calls, status=200):
    def get(url, headers=None, params=None, timeout=None):
        calls.append((url, headers, params))
        return _Resp(data, status)
    return get


def test_list_cloud_models():
    calls = []
    out = list_cloud_models("anthropic", "sk", _fake_get({"data": [{"id": "b"}, {"id": "a"}, {"id": "a"}]}, calls))
    assert out == ["a", "b"]
    assert calls[0][0].startswith("https://api.anthropic.com/v1/models")
    assert calls[0][1]["x-api-key"] == "sk" and calls[0][1]["anthropic-version"] == "2023-06-01"

    calls = []
    ids = ["gpt-x", "text-embedding-3-small", "tts-1", "whisper-1", "dall-e-3", "omni-moderation-latest",
           "gpt-x-realtime", "gpt-x-transcribe", "o4"]
    out = list_cloud_models("openai", "sk", _fake_get({"data": [{"id": i} for i in ids]}, calls))
    assert out == ["gpt-x", "o4"]
    assert calls[0][0].startswith("https://api.openai.com/v1/models")
    assert calls[0][1]["Authorization"] == "Bearer sk"

    calls = []
    data = {"models": [{"name": "models/gemini-x", "supportedGenerationMethods": ["generateContent"]},
                       {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]}]}
    out = list_cloud_models("gemini", "sk", _fake_get(data, calls))
    assert out == ["gemini-x"]
    assert calls[0][0].startswith("https://generativelanguage.googleapis.com/v1beta/models")
    assert calls[0][1]["x-goog-api-key"] == "sk"


def test_list_cloud_models_errors():
    with pytest.raises(CloudError, match="rejected"):
        list_cloud_models("openai", "bad", _fake_get({}, [], status=401))

    def down(url, **kw):
        raise requests.ConnectionError("refused")
    with pytest.raises(CloudError, match="Couldn't reach"):
        list_cloud_models("openai", "sk", down)


# ---- final fix wave: I4 (citation parsing) ----
def test_citation_prefers_longest_file_name():
    pc = {"Rear Brakes.pdf": 10, "Brakes.pdf": 10}
    assert find_citations("Bleed it (Rear Brakes.pdf, p.2).", pc) == [("Rear Brakes.pdf", 2)]
    assert find_citations("See (Brakes.pdf, p.3).", pc) == [("Brakes.pdf", 3)]


def test_citation_needs_a_name_boundary():
    pc = {"Brakes.pdf": 10}
    assert find_citations("(FrontBrakes.pdf, p.2) (Front-Brakes.pdf, p.2) (old/Brakes.pdf, p.2)", pc) == []


def test_citation_same_basename_in_two_folders():
    pc = {"a/x.pdf": 5, "b/x.pdf": 5}
    assert find_citations("(x.pdf, p.3)", pc) == []  # ambiguous: no guess
    assert find_citations("(b/x.pdf, p.3) and (a\\x.pdf, p.4)", pc) == [("b/x.pdf", 3), ("a/x.pdf", 4)]


def test_citation_separators_and_page_forms():
    pc = {"Engine_Mgmt.pdf": 300}
    for text in ("(Engine_Mgmt.pdf p.212)", "(Engine_Mgmt.pdf — p.212)", "(Engine_Mgmt.pdf – p 212)",
                 "(Engine_Mgmt.pdf: page 212)", "(Engine_Mgmt.pdf, pp. 212-213)", "(Engine_Mgmt.pdf; pages 212–214)",
                 "[1] (Engine_Mgmt.pdf, p.212) [diagram] relay"):
        assert find_citations(text, pc) == [("Engine_Mgmt.pdf", 212)], text


def test_citation_finds_every_page_in_a_list():
    pc = {"Engine_Mgmt.pdf": 300}
    assert find_citations("(Engine_Mgmt.pdf, p.212; p.215)", pc) == [("Engine_Mgmt.pdf", 212), ("Engine_Mgmt.pdf", 215)]
    assert find_citations("(Engine_Mgmt.pdf, p.212, p.299, p.999)", pc) == [("Engine_Mgmt.pdf", 212),
                                                                          ("Engine_Mgmt.pdf", 299)]


# ---- M5: read_page output is capped ----
def test_read_page_output_capped(lib_with_sample, monkeypatch):
    monkeypatch.setattr(lib_with_sample, "page_text", lambda f, p: ("x" * 10_000, "y" * 100))
    out = ReadPageTool(lib_with_sample).forward(file="sample.pdf", page=1)
    assert len(out) <= 6_000 + len("\n[…truncated]") and out.endswith("\n[…truncated]")
    assert out.startswith("(sample.pdf, p.1)\n")


# ---- I5: built-in engine mode never sends anything to 11434 ----
import http.server  # noqa: E402
import os  # noqa: E402
import threading  # noqa: E402

import requests  # noqa: E402


class _Spy(http.server.BaseHTTPRequestHandler):
    hits: list = []

    def log_message(self, *a):
        pass

    def _record(self):
        _Spy.hits.append(f"{self.command} {self.path}")
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    do_GET = do_POST = _record


def _spy_on_11434():
    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 11434), _Spy)
    except OSError:
        return None  # a real Ollama is running here: rely on the fake engine's request log instead
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_engine_mode_model_requests_go_to_the_engine(fake_ollama_url, lib_with_sample):
    _Spy.hits = []
    spy = _spy_on_11434()
    try:
        from app import Models
        list(Models(fake_ollama_url).pull("tiny:1b"))
        model = build_model(Settings(provider="engine", thorough_model="tiny:1b"), "thorough", fake_ollama_url)
        ans = _answer(build_agent(lib_with_sample), model, "How do I remove the caliper?")
        assert ans.kind == "answer" and "sample.pdf" in ans.text
        reqs = requests.get(fake_ollama_url + "/_requests", timeout=5).json()["requests"]
        assert "POST /api/chat" in reqs
        assert _Spy.hits == []  # nothing reaches the user's own Ollama on 11434
    finally:
        if spy is not None:
            spy.shutdown()
            spy.server_close()


# ---- final fix wave (v0.2): M5 ----
def test_cloud_role_model_has_a_request_timeout(monkeypatch):
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: "sk")
    seen = []
    for provider in ("anthropic", "openai", "gemini"):
        m = build_model(Settings(quick_provider=provider, quick_model="m"), "quick")
        m.backend._post = lambda url, **kw: seen.append(kw["timeout"]) or (_ for _ in ()).throw(
            requests.ConnectionError("x"))
        m.backend._sleep = lambda s: None
        with pytest.raises(app.BackendError):
            m.complete("hi")
    assert set(seen) == {app.CLOUD_TIMEOUT_S}
