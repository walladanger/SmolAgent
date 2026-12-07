"""Stage 12: context meter (engine token counts, summarising at 85 %) and live GPU telemetry."""
import json
import subprocess

import pytest
import requests
from conftest import TokenUsage  # noqa: E402

import app
from conftest import ScriptedModel

ANS = json.dumps({"kind": "look", "title": "Torque", "value": "30 Nm", "intro": "From the page.",
                  "steps": [{"title": "Guide pin", "text": "30 Nm", "page": {"file": "sample.pdf", "page": 1}}]})


class Counting(ScriptedModel):
    """Reports token usage like Ollama does (prompt_eval_count / eval_count) and records the prompts."""

    def __init__(self, answer=ANS, prompt=1000, reply=50):
        super().__init__(answer)
        self.script = [("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": answer})]
        self.prompt, self.reply, self.seen = prompt, reply, []

    def generate(self, messages, **kw):
        self.seen.append(json.dumps([m["content"] if isinstance(m, dict) else str(m.content) for m in messages], default=str))
        msg = super().generate(messages, **kw)
        if self.calls >= len(self.script):
            self.calls = 0
        msg.token_usage = TokenUsage(input_tokens=self.prompt, output_tokens=self.reply)
        self.prompt += 500
        return msg


def test_answer_carries_the_engine_token_count(tmp_home, lib_with_sample):
    m = Counting()
    core = app.Core(home=tmp_home, model=m)
    core.library = lib_with_sample
    session = app.ChatSession()
    list(core.ask("guide pin torque", session, structured=True))
    assert session.ctx_used == 1500 + 50  # the last call: its prompt + its reply
    assert session.history and session.history[0][1].startswith("Torque")


def test_summarises_when_the_context_is_nearly_full(tmp_home, lib_with_sample):
    m = Counting()
    core = app.Core(home=tmp_home, model=m)
    core.library = lib_with_sample
    core.settings = app.replace(core.settings, num_ctx=4096)
    session = app.ChatSession()
    session.ctx_used = int(0.9 * 4096)
    session.history = [("front pads?", "Pads: replace both sides"), ("caliper bolts?", "Torque: 200 Nm")]
    old = [{"role": "user", "content": "front pads?"}, {"role": "assistant", "content": "Pads: replace both sides"}]
    session.messages = list(old)
    evs = list(core.ask("and the guide pins?", session, structured=True))
    assert evs[0].kind == "step" and "summarised" in evs[0].text
    # the old history is dropped; the new one starts from the summary
    assert session.summary and session.messages[0]["content"].startswith("Earlier in this chat (summary)")
    assert session.messages[:2] != old
    assert "Earlier in this chat (summary)" in "".join(m.seen) and "caliper bolts?" in "".join(m.seen)
    assert any(e.kind == "answer" for e in evs)


def test_no_summary_below_the_threshold(tmp_home, lib_with_sample):
    core = app.Core(home=tmp_home, model=Counting())
    core.library = lib_with_sample
    session = app.ChatSession()
    session.ctx_used, session.history = 100, [("q", "a")]
    evs = list(core.ask("guide pins?", session, structured=True))
    assert not any("summarised" in e.text for e in evs if e.kind == "step") and session.summary == ""


def test_gpu_live_parses_and_caches():
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "GPU-a, 18000, 24576, 93, 66\nGPU-b, [N/A], 24576, 4, 40\n", "")

    t = [100.0]
    app._gpu_live_cache.update(t=0.0, rows=[])
    rows = app.gpu_live(run, now=lambda: t[0])
    assert rows[0] == {"uuid": "GPU-a", "used_mb": 18000.0, "total_mb": 24576.0, "util": 93.0, "temp": 66.0}
    assert rows[1]["used_mb"] == 0.0
    t[0] += 0.5
    app.gpu_live(run, now=lambda: t[0])
    assert len(calls) == 1  # at most once a second
    t[0] += 1.0
    app.gpu_live(lambda *a, **k: (_ for _ in ()).throw(OSError("no nvidia-smi")), now=lambda: t[0])
    assert app._gpu_live_cache["rows"] == []


def test_gpu_endpoint_shows_only_ticked_cards(tmp_path, monkeypatch):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path))
    core = app.Core(home=tmp_path)
    core._gpus = [app.GpuInfo("GPU-a", "compute GPU", 24576, "4", "8", False), app.GpuInfo("GPU-c", "display GPU", 12282, "4", "1", True)]
    core.settings = app.replace(core.settings, gpus=["GPU-a"])
    monkeypatch.setattr(app, "gpu_live", lambda: [{"uuid": "GPU-a", "used_mb": 1.0, "total_mb": 2.0, "util": 0.0, "temp": 30.0},
                                                  {"uuid": "GPU-c", "used_mb": 1.0, "total_mb": 2.0, "util": 0.0, "temp": 30.0}])
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    h = {app.TOKEN_HEADER: srv.token}
    try:
        assert [g["uuid"] for g in requests.get(base + "/api/gpu", headers=h, timeout=10).json()["gpus"]] == ["GPU-a"]
        core.settings = app.replace(core.settings, cpu_only=True)
        assert requests.get(base + "/api/gpu", headers=h, timeout=10).json()["gpus"] == []
    finally:
        srv.stop()
        core.library.close()


def test_token_count_comes_from_ollama(tmp_home, lib_with_sample, fake_ollama_url):
    requests.post(fake_ollama_url + "/_config", json={"models": {"qwen3:8b": {"size": 1000}}}, timeout=5)
    s = app.replace(app.Settings(), provider="ollama", ollama_url=fake_ollama_url, thorough_model="qwen3:8b",
                    quick_model="qwen3:8b", roles_set=True)
    model = app.build_model(s, "quick", fake_ollama_url, can_think=False)
    evs = list(app.build_agent(lib_with_sample).run(model, [{"role": "user", "content": "torque?"}]))
    use = [e.data for e in evs if e.kind == "usage"]
    assert use and use[0]["tokens_in"] + use[0]["tokens_out"] == 15  # the fake's prompt_eval_count 10 + eval_count 5
    stats = next(e.data for e in evs if e.kind == "stats")
    assert stats["tokens_in"] + stats["tokens_out"] == 15 * stats["requests"]
