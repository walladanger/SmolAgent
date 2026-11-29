from app import (ListManualsTool, ReadPageTool, SearchManualsTool, Settings, SYSTEM_PROMPT,
                 build_agent, build_model, find_citations)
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
    assert out.startswith("sample.pdf — p.2\n") and "[Diagram text]" in out and "RELAY 167" in out


def test_search_and_list_tools(lib_with_sample):
    out = SearchManualsTool(lib_with_sample).forward(query="remove caliper")
    assert out.startswith("[1] sample.pdf — p.") and "caliper" in out.lower()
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
    m = build_model(Settings(provider="engine", engine_model="qwen3:8b"), engine_url="http://127.0.0.1:11435")
    assert m.model_id == "ollama_chat/qwen3:8b" and "11435" in str(m.api_base)


def test_build_model_ollama_and_cloud(monkeypatch):
    m = build_model(Settings(provider="ollama", ollama_model="llama3.1", ollama_url="http://localhost:11434"))
    assert m.model_id == "ollama_chat/llama3.1" and "11434" in str(m.api_base)
    import keyring
    monkeypatch.setattr(keyring, "get_password", lambda s, u: "sk-test" if (s, u) == ("SmolAgent", "cloud_api_key") else None)
    c = build_model(Settings(provider="cloud", cloud_model="gpt-4o"))
    assert c.model_id == "gpt-4o" and c.api_key == "sk-test"
