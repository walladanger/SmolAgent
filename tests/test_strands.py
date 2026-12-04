"""Stage 2 step 5: the Strands challenger adapter behind the same AgentLoop contract as the own loop."""
import threading

import pytest
import requests

import app
from conftest import ScriptedModel

pytest.importorskip("strands")

ANSWER = "Loosen the guide bolts (sample.pdf, p.1)."


def _run(loop, model, q="how do I remove the caliper?", **kw):
    msgs = [{"role": "user", "content": q}]
    return list(loop.run(model, msgs, **kw)), msgs


def _loop(lib, harness="strands", structured=False):
    return app.build_agent(lib, structured=structured, harness=harness)


def test_messages_round_trip_through_strands_format():
    png = b"\x89PNG\r\n\x1a\nxx"
    neutral = [
        {"role": "user", "content": "q", "images": [png]},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "search", "arguments": {"query": "x"}},
                                                             {"id": "c2", "name": "read_page", "arguments": {"page": 1}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "search", "content": "hits", "images": []},
        {"role": "tool", "tool_call_id": "c2", "name": "read_page", "content": "page", "images": [png]},
        {"role": "user", "content": "[System reminder] cite pages", "images": []},
        {"role": "assistant", "content": "done", "tool_calls": []},
    ]
    s = app.to_strands_messages([{"role": "system", "content": "sys"}] + neutral)
    assert [m["role"] for m in s] == ["user", "assistant", "user", "assistant"]  # tool results + reminder merged
    assert s[0]["content"][1]["image"]["format"] == "png"
    assert [b.get("toolResult", {}).get("toolUseId") for b in s[2]["content"][:2]] == ["c1", "c2"]
    back = app.from_strands_messages(s)
    assert back == neutral


def test_strands_loop_runs_the_tools_and_answers(lib_with_sample):
    m = ScriptedModel()
    m.script = [("search", {"query": "caliper"}), ("read_page", {"file": "sample.pdf", "page": 1}),
                ("final_answer", {"answer": ANSWER})]
    evs, msgs = _run(_loop(lib_with_sample), m)
    kinds = [e.kind for e in evs]
    assert [e.text for e in evs if e.kind == "tool_start"] == ["search", "read_page"]
    assert [e.text for e in evs if e.kind == "tool_end"] == ["search", "read_page"]
    assert kinds[-2:] == ["stats", "answer"] and evs[-1].text == ANSWER
    assert ("sample.pdf", 1) in evs[-1].data["read"] and not evs[-1].data["problems"]
    stats = evs[-2].data
    assert stats["adapter"] == "strands" and stats["tool_calls"] == 2 and stats["requests"] == 3
    # the session keeps the turn in the app's own message format
    assert msgs[0]["role"] == "system" and msgs[1] == {"role": "user", "content": "how do I remove the caliper?"}
    assert [x["role"] for x in msgs[2:]] == ["assistant", "tool", "assistant", "tool", "assistant"]
    assert msgs[3]["name"] == "search" and msgs[-1]["content"] == ANSWER


def test_old_tool_names_still_work_through_strands(lib_with_sample):
    m = ScriptedModel(answer=ANSWER)  # its script calls search_manuals (v0.3 name) first
    m.script.insert(1, ("read_page", {"file": "sample.pdf", "page": 1}))
    evs, _ = _run(_loop(lib_with_sample), m)
    ends = [e for e in evs if e.kind == "tool_end"]
    assert ends[0].text == "search_manuals" and ends[0].data["ok"] and "Unknown tool" not in ends[0].data["preview"]
    assert evs[-1].kind == "answer" and evs[-1].text == ANSWER


def test_completion_check_sends_the_model_back(lib_with_sample):
    m = ScriptedModel()
    m.script = [("final_answer", {"answer": ANSWER}),  # cites a page it never opened
                ("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": ANSWER})]
    evs, msgs = _run(_loop(lib_with_sample), m)
    notes = [e.text for e in evs if e.kind == "notice"]
    assert len(notes) == 1 and "open these pages" in notes[0]
    assert evs[-1].kind == "answer" and not evs[-1].data["problems"]
    assert any(x["role"] == "user" and "Before finishing" in x["content"] for x in msgs)


def test_budget_turns_tools_off_and_asks_for_a_write_up(lib_with_sample):
    m = ScriptedModel()
    m.script = [("search", {"query": f"q{i}"}) for i in range(6)] + [("final_answer", {"answer": "Found: x."})]
    evs, _ = _run(_loop(lib_with_sample), m, budget=app.Budget(max_tool_calls=2))
    assert [e.kind for e in evs].count("budget") == 1
    assert len([e for e in evs if e.kind == "tool_end"]) == 2
    assert evs[-1].kind == "answer" and evs[-1].data["budget_hit"] is True


def test_budget_reminders_ride_on_tool_results(lib_with_sample):
    m = ScriptedModel()
    m.script = [("search", {"query": f"q{i}"}) for i in range(3)] + [("final_answer", {"answer": "x"})]
    evs, msgs = _run(_loop(lib_with_sample), m, budget=app.Budget(max_tool_calls=4))
    tool_texts = [x["content"] for x in msgs if x["role"] == "tool"]
    assert "Budget: 50 %" in tool_texts[1] and "Budget: 80 %" not in tool_texts[1]
    # a reminder never lands between a call and its result: every tool message follows its assistant call
    for i, x in enumerate(msgs):
        if x["role"] == "tool":
            assert msgs[i - 1]["role"] in ("assistant", "tool")


def test_stop_before_start_ends_at_once(lib_with_sample):
    stop = threading.Event()
    stop.set()
    evs, _ = _run(_loop(lib_with_sample), ScriptedModel(), stop=stop)
    assert evs[-1].kind == "answer" and evs[-1].data.get("stopped")


def test_model_error_is_a_loop_error(lib_with_sample):
    from conftest import RaisingModel
    evs, _ = _run(_loop(lib_with_sample), RaisingModel(app.BackendError("HTTP 500: boom", 500)))
    assert evs[-1].kind == "error" and "boom" in evs[-1].text
    assert isinstance(evs[-1].data["exception"], app.BackendError)


def test_native_ollama_sends_think_and_num_ctx_on_the_wire(lib_with_sample, fake_ollama_url):
    model = app.ChatModel(app.OllamaBackend(fake_ollama_url, num_ctx=12345), "qwen3:8b", "thorough", think=True)
    sm, native = app.strands_model(model)
    assert native and isinstance(sm, app._strands_kit().ThinkingOllama)
    evs, _ = _run(_loop(lib_with_sample), model)
    assert evs[-1].kind == "answer" and "sample.pdf" in evs[-1].text
    body = requests.get(fake_ollama_url + "/_chat_bodies", timeout=5).json()["bodies"][-1]
    assert body["think"] is True and body["options"]["num_ctx"] == 12345 and body["keep_alive"] == -1
    assert body["model"] == "qwen3:8b" and {t["function"]["name"] for t in body["tools"]} >= {"search", "read_page"}
    use = [e.data for e in evs if e.kind == "usage"]
    assert use and use[0]["tokens_in"] == 10 and use[0]["tokens_out"] == 5


def test_strands_app_backends_variant_uses_chatmodel(lib_with_sample, fake_ollama_url):
    model = app.ChatModel(app.OllamaBackend(fake_ollama_url, num_ctx=4096), "qwen3:8b", "thorough", think=False)
    evs, _ = _run(_loop(lib_with_sample, "strands-app"), model)
    assert evs[-1].kind == "answer"
    body = requests.get(fake_ollama_url + "/_chat_bodies", timeout=5).json()["bodies"][-1]
    assert body["think"] is False and body["options"]["num_ctx"] == 4096  # the app's own OllamaBackend request


def test_cloud_models_map_to_strands_providers():
    pytest.importorskip("anthropic")
    k = app._strands_kit()
    m = app.ChatModel(app.AnthropicBackend("sk"), "claude-x", "thorough")
    sm, native = app.strands_model(m)
    assert native and type(sm).__name__ == "AnthropicModel" and sm.get_config()["model_id"] == "claude-x"
    sm2, native2 = app.strands_model(m, native=False)
    assert not native2 and isinstance(sm2, k.AppModel)


def test_harness_setting_picks_the_loop(lib_with_sample):
    assert isinstance(app.build_agent(lib_with_sample), app.OwnLoop)
    assert isinstance(app.build_agent(lib_with_sample, harness="strands"), app.StrandsLoop)
    a = app.build_agent(lib_with_sample, harness="strands-app")
    assert isinstance(a, app.StrandsLoop) and a.native is False
    s = app.Settings()
    assert s.harness == "own"
    assert app.apply_settings_patch(s, {"harness": "strands"}).harness == "strands"
    with pytest.raises(ValueError):
        app.apply_settings_patch(s, {"harness": "bogus"})


def test_core_answers_through_the_strands_loop(tmp_home, lib_with_sample):
    m = ScriptedModel()
    m.script = [("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": ANSWER})]
    core = app.Core(home=tmp_home, model=m)
    core.library = lib_with_sample
    core.settings = app.replace(core.settings, harness="strands")
    sess = app.ChatSession()
    evs = list(core.ask("how do I remove the caliper?", sess))
    assert evs[-1].kind == "answer" and "sample.pdf" in evs[-1].text
    assert any(e.kind == "step" and "read sample.pdf p.1" in e.text for e in evs)


def test_native_requests_go_to_the_models_log(lib_with_sample, fake_ollama_url, tmp_path, monkeypatch):
    from test_logs import _lines, _start
    tel = app.Telemetry()
    monkeypatch.setattr(app, "TELEMETRY", tel)
    folder = _start(tel, tmp_path, models="normal")
    model = app.ChatModel(app.OllamaBackend(fake_ollama_url, num_ctx=8192), "qwen3:8b", "quick", think=False)
    evs, _ = _run(_loop(lib_with_sample), model)
    assert evs[-1].kind == "answer"
    d = [r for r in _lines(folder, "models") if r["cat"] == "request"][-1]["data"]
    assert d["adapter"] == "strands" and d["model"] == "qwen3:8b" and d["role"] == "quick"
    assert d["tokens_in"] == 10 and d["tokens_out"] == 5 and "sample.pdf" in d["reply_preview"]
    tel.stop()
