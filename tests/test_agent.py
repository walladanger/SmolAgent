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


def test_agent_flow_with_scripted_model(lib_with_sample):
    ans = build_agent(lib_with_sample, ScriptedModel()).run("how to remove caliper")
    assert find_citations(str(ans), lib_with_sample.page_counts()) == [("sample.pdf", 1)]


def test_agent_config(lib_with_sample):
    ag = build_agent(lib_with_sample, ScriptedModel())
    assert ag.max_steps == 6 and ag.instructions == SYSTEM_PROMPT
    assert {"search_manuals", "read_page", "list_manuals"} <= set(ag.tools)


def test_build_model_engine_uses_engine_url():
    m = build_model(Settings(provider="engine", thorough_model="qwen3:8b"), "thorough", "http://127.0.0.1:11435")
    assert m.model_id == "ollama_chat/qwen3:8b" and "11435" in str(m.api_base)


def test_build_model_ollama_url():
    m = build_model(Settings(provider="ollama", thorough_model="llama3.1", ollama_url="http://localhost:11434"),
                    "thorough")
    assert m.model_id == "ollama_chat/llama3.1" and "11434" in str(m.api_base)


@pytest.mark.parametrize("provider", ["engine", "ollama"])
def test_local_role_model_kwargs(provider):
    s = Settings(provider=provider, thorough_model="big:1", quick_model="small:1", quick_think=False)
    url = "http://127.0.0.1:11435"
    m = build_model(s, "thorough", url)
    assert m.model_id == "ollama_chat/big:1"
    assert m.kwargs["num_ctx"] == s.num_ctx and m.kwargs["keep_alive"] == -1
    assert m.kwargs["reasoning_effort"] == "high"
    q = build_model(s, "quick", url)
    assert q.model_id == "ollama_chat/small:1" and q.kwargs["reasoning_effort"] == "none"
    n = build_model(s, "thorough", url, can_think=False)
    assert "reasoning_effort" not in n.kwargs and n.kwargs["keep_alive"] == -1


def test_cloud_role_model(monkeypatch):
    store = {("SmolAgent", "anthropic_api_key"): "sk"}
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: store.get((s, u)))
    s = Settings(thorough_provider="anthropic", thorough_model="claude-x")
    m = build_model(s, "thorough")
    assert m.model_id == "anthropic/claude-x" and m.api_key == "sk"
    assert "reasoning_effort" not in m.kwargs and "num_ctx" not in m.kwargs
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


def test_engine_mode_model_lookups_go_to_the_engine(fake_ollama_url, lib_with_sample, monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "")
    monkeypatch.delenv("OLLAMA_API_BASE")  # unset, and restored after the test
    _Spy.hits = []
    spy = _spy_on_11434()
    try:
        from app import Models
        list(Models(fake_ollama_url).pull("tiny:1b"))
        model = build_model(Settings(provider="engine", thorough_model="tiny:1b"), "thorough", fake_ollama_url)
        answer = build_agent(lib_with_sample, model).run("How do I remove the caliper?")
        assert "sample.pdf" in str(answer)
        reqs = requests.get(fake_ollama_url + "/_requests", timeout=5).json()["requests"]
        assert "POST /api/chat" in reqs
        assert reqs.count("POST /api/show") >= 1, reqs  # LiteLLM's model-info lookups reach the engine
        assert _Spy.hits == []
        assert os.environ["OLLAMA_API_BASE"] == fake_ollama_url
    finally:
        if spy is not None:
            spy.shutdown()
            spy.server_close()


def test_build_model_ollama_sets_api_base_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_API_BASE", "")
    build_model(Settings(provider="ollama", ollama_url="http://10.0.0.5:11434"), "thorough")
    assert os.environ["OLLAMA_API_BASE"] == "http://10.0.0.5:11434"


# ---- M4: LiteLLM uses its bundled cost map (no network fetch at import) ----
def test_litellm_local_cost_map_env():
    assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP") == "True"


# ---- final fix wave (v0.2): M5 ----
def test_cloud_role_model_has_a_request_timeout(monkeypatch):
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: "sk")
    for provider in ("anthropic", "openai", "gemini"):
        m = build_model(Settings(quick_provider=provider, quick_model="m"), "quick")
        assert m.kwargs["timeout"] == 120, provider
