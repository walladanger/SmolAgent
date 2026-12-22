"""Roadmap v0.4 Stage 3: live answers (text, thinking, tool timeline, budget meter), Stop within 1 s, Keep going,
the answer footer, and the server events the UI draws them from."""
import http.server
import json
import threading
import time

import pytest
import requests

import app
from app import Core, Delta


class LiveBackend(app.Backend):
    """Streams scripted turns: each turn is a list of Deltas, sent `gap` seconds apart; the last turn repeats.
    Honours Stop between deltas like the real backends."""
    provider = "local"

    def __init__(self, turns, gap=0.0):
        super().__init__()
        self.turns, self.gap, self.n = turns, gap, 0
        self.seen: list[list[dict]] = []  # the messages of every request

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        self.seen.append([dict(m) for m in messages])
        turn = self.turns[min(self.n, len(self.turns) - 1)]
        self.n += 1
        for d in turn:
            if stop is not None and stop.is_set():
                return
            if self.gap:
                time.sleep(self.gap)
            if d.kind == "tool_calls" and not tools:
                continue  # tools are off (budget): a real model can't call them either
            yield d


def _read(i=1):
    return Delta("tool_calls", tool_calls=[{"id": f"c{i}", "name": "read_page",
                                            "arguments": {"file": "sample.pdf", "page": 1}}])


def _search(i=1):
    return Delta("tool_calls", tool_calls=[{"id": f"c{i}", "name": "search", "arguments": {"query": "caliper"}}])


DONE = Delta("done", usage={"tokens_in": 100, "tokens_out": 20}, timings={"ttft_s": 0.1, "gen_tps": 40.0, "load_s": 0.2})
ANSWER = "Undo the guide bolts (sample.pdf, p.1)."


def _core(sample_home, turns, gap=0.0):
    model = app.ChatModel(LiveBackend(turns, gap), "live-model")
    return Core(home=sample_home, model=model), model


# ---- Core: live events and the footer ----
def test_ask_streams_thinking_text_tools_and_meter(sample_home):
    core, _ = _core(sample_home, [[Delta("thinking", "Need the "), Delta("thinking", "caliper page."), _read(), DONE],
                                  [Delta("content", "Undo the guide "), Delta("content", "bolts (sample.pdf, p.1)."), DONE]])
    evs = list(core.ask("caliper?", core.new_session()))
    kinds = [e.kind for e in evs]
    assert kinds.index("thinking") < kinds.index("tool") < kinds.index("delta") < kinds.index("answer")
    assert "".join(e.text for e in evs if e.kind == "thinking") == "Need the caliper page."
    assert "".join(e.text for e in evs if e.kind == "delta") == ANSWER
    tools = [e.data for e in evs if e.kind == "tool"]
    assert [t["phase"] for t in tools] == ["start", "end"] and tools[0]["id"] == tools[1]["id"] == "c1"
    assert tools[0]["label"] == "read sample.pdf p.1" and tools[1]["ok"] and tools[1]["summary"].endswith("characters")
    meters = [e.data for e in evs if e.kind == "meter"]
    assert meters[0]["calls"] == 0 and meters[-1]["calls"] == 1 and meters[0]["max_calls"] == app.LOOP_BUDGET_LOCAL
    # old UI lines still come, marked as tool lines so the timeline doesn't show them twice
    assert any(e.kind == "step" and e.data == {"tool": True} for e in evs)
    ans = evs[-1]
    assert ans.kind == "answer" and ans.live["thinking"] == "Need the caliper page." and not ans.live["stopped"]
    st = ans.live["stats"]
    assert st["model"] == "live-model" and st["tool_calls"] == 1 and st["tps"] == 40.0 and st["ttft_s"] is not None
    assert st["requests"] == 2 and st["tokens_out"] == 40 and st["where"]


def test_thinking_is_never_sent_back(sample_home):
    core, model = _core(sample_home, [[Delta("thinking", "secret plan"), Delta("content", ANSWER), DONE]])
    s = core.new_session()
    list(core.ask("caliper?", s))
    list(core.ask("and the torque?", s))
    assert not any("secret plan" in (m.get("content") or "") for m in model.backend.seen[-1])


# ---- Stop ----
def test_stop_keeps_partial_answer_marked_stopped(sample_home):
    words = [Delta("content", f"word{i} ") for i in range(200)]
    core, _ = _core(sample_home, [words + [DONE]], gap=0.02)
    s = core.new_session()
    t0 = time.perf_counter()
    threading.Timer(0.3, s.stop.set).start()
    evs = list(core.ask("caliper?", s))
    took = time.perf_counter() - t0
    assert took < 1.3, took  # Stop at 0.3 s, done well within a second of it
    ans = evs[-1]
    assert ans.kind == "answer" and ans.live["stopped"] and ans.data["stopped"]
    assert ans.data["intro"].startswith("word0 word1") and ans.data["title"] == "Answer"
    assert s.messages[-1]["role"] == "assistant" and s.messages[-1]["content"].endswith("[stopped by the user]")


def test_stop_during_step_card_json_is_not_shown_raw():
    data = app.stopped_answer('{"kind": "howto", "steps": [{"title": "Und', {"sample.pdf": 2}, set())
    assert data["stopped"] and data["intro"] == "Stopped while the model was writing the step cards."
    assert app.stopped_answer("", {}, set())["intro"] == "Stopped before the model wrote an answer."


def test_ask_clears_an_old_stop(sample_home):
    core, _ = _core(sample_home, [[Delta("content", ANSWER), DONE]])
    s = core.new_session()
    s.stop.set()
    ans = list(core.ask("x", s))[-1]
    assert ans.kind == "answer" and not ans.live["stopped"]


class _SlowEngine:
    """A real HTTP server shaped like Ollama's /api/chat: it waits `silent` seconds before answering (model
    loading), then streams one line every `gap` seconds."""

    def __init__(self, silent=0.0, gap=0.2, lines=200):
        outer = self
        self.closed = threading.Event()

        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                time.sleep(silent)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Transfer-Encoding", "chunked")  # as Ollama streams
                    self.end_headers()
                    for i in range(lines):
                        data = (json.dumps({"message": {"role": "assistant", "content": f"t{i} "},
                                            "done": False}) + "\n").encode()
                        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()
                        time.sleep(gap)
                except (BrokenPipeError, ConnectionResetError):
                    outer.closed.set()

            def log_message(self, *a):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _consume(backend, stop, out):
    for d in backend.chat("m", [{"role": "user", "content": "hi"}], stop=stop):
        out.append(d)


@pytest.mark.parametrize("silent,gap,stop_at", [(10.0, 0.2, 0.3),   # Stop while the engine is still loading
                                                (0.0, 5.0, 0.5)])   # Stop while it is between two tokens
def test_backend_stop_within_one_second(monkeypatch, silent, gap, stop_at):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    eng = _SlowEngine(silent=silent, gap=gap)
    try:
        stop, out = threading.Event(), []
        t = threading.Thread(target=_consume, args=(app.OllamaBackend(eng.url), stop, out), daemon=True)
        t.start()
        time.sleep(stop_at)
        deadline = time.perf_counter() + 4
        while not silent and not out and time.perf_counter() < deadline:  # a busy machine can be slow to connect
            time.sleep(0.01)
        t0 = time.perf_counter()
        stop.set()
        t.join(3)
        assert not t.is_alive() and time.perf_counter() - t0 < 1.0
        if not silent:
            assert out and out[0].kind == "content" and out[0].text == "t0 "  # what streamed before Stop is kept
    finally:
        eng.close()


class _WindowsLikeResponse:
    """A stream as Windows can behave: once blocked, the read ignores the socket being cut, and close() waits for
    the read to finish (the buffered reader's lock). Only `release` frees both."""
    status_code = 200
    raw = None

    def __init__(self):
        self.release = threading.Event()

    def iter_lines(self, *a, **kw):
        yield json.dumps({"message": {"role": "assistant", "content": "t0 "}, "done": False}).encode()
        self.release.wait()

    def close(self):
        self.release.wait()


@pytest.mark.parametrize("cls", [app.OllamaBackend])
def test_stop_does_not_wait_on_a_blocked_read(cls):
    resp = _WindowsLikeResponse()
    backend = cls("http://127.0.0.1:1", post=lambda *a, **kw: resp)
    stop, out = threading.Event(), []
    t = threading.Thread(target=_consume, args=(backend, stop, out), daemon=True)
    t.start()
    time.sleep(0.3)
    t0 = time.perf_counter()
    stop.set()
    t.join(2)
    try:
        assert not t.is_alive() and time.perf_counter() - t0 < 1.0
        assert [d.text for d in out if d.kind == "content"] == ["t0 "]
    finally:
        resp.release.set()


def test_sse_backends_stop_on_a_blocked_read():
    class Resp(_WindowsLikeResponse):
        def iter_lines(self, *a, **kw):
            yield 'data: {"choices": [{"delta": {"content": "t0 "}}]}'
            self.release.wait()

    resp = Resp()
    backend = app.OpenAIBackend("sk-test", "http://127.0.0.1:1", post=lambda *a, **kw: resp)
    stop, out = threading.Event(), []
    t = threading.Thread(target=_consume, args=(backend, stop, out), daemon=True)
    t.start()
    time.sleep(0.3)
    t0 = time.perf_counter()
    stop.set()
    t.join(2)
    try:
        assert not t.is_alive() and time.perf_counter() - t0 < 1.0
    finally:
        resp.release.set()


def test_backend_without_stop_still_raises_read_errors():
    class Boom:
        raw = None

        def iter_lines(self):
            raise requests.ConnectionError("cut")

        def close(self):
            pass

    with pytest.raises(requests.ConnectionError):
        with app._stream_guard(Boom(), None) as r:
            list(r.iter_lines())
    stop = threading.Event()
    stop.set()
    with app._stream_guard(Boom(), stop) as r:  # after Stop the same error is just the end of the stream
        assert list(r.iter_lines()) == []
    live = threading.Event()
    with pytest.raises(requests.ConnectionError):  # before Stop it is still an error
        with app._stream_guard(Boom(), live) as r:
            list(r.iter_lines())


# ---- budget meter and Keep going ----
def test_budget_hit_then_keep_going(sample_home, monkeypatch):
    monkeypatch.setattr(app, "LOOP_BUDGET_LOCAL", 2)
    core, model = _core(sample_home, [[_search(1), DONE], [_search(2), DONE],
                                      [Delta("content", "Found the caliper page, torque still to check."), DONE]])
    s = core.new_session()
    evs = list(core.ask("caliper?", s))
    meters = [e.data for e in evs if e.kind == "meter"]
    hit = [m for m in meters if m["hit"]]
    assert hit and hit[0]["calls"] == 2
    assert any(m.get("ctx") for m in meters) and meters[-1]["tokens_out"] >= 20  # the live context bar and tokens
    ans = evs[-1]
    assert ans.kind == "answer" and ans.live["budget_hit"]
    model.backend.turns.append([Delta("content", ANSWER), DONE])
    model.backend.n = 3
    ans2 = list(core.ask("", s, keep_going=True))[-1]
    assert ans2.kind == "answer" and not ans2.live["budget_hit"]
    first = model.backend.seen[3]  # the first request after Keep going
    assert first[-1]["content"] == app.KEEP_GOING_PROMPT
    assert any("torque still to check" in (m.get("content") or "") for m in first)  # it remembers the write-up


def test_keep_going_without_an_answer(sample_home):
    core, _ = _core(sample_home, [[Delta("content", ANSWER), DONE]])
    e = list(core.ask("", core.new_session(), keep_going=True))[-1]
    assert e.kind == "error" and "Ask a question first" in e.text


def test_tool_summary():
    assert app.tool_summary("search", "[1] (a.pdf, p.1) x\n[2] (a.pdf, p.2) y") == "2 hits"
    assert app.tool_summary("search_manuals", '[1] (a.pdf, p.1) x') == "1 hit"
    assert app.tool_summary("search", 'No matches for "x".') == "no matches"
    assert app.tool_summary("read_page", "(a.pdf, p.1)\n" + "x" * 2000) == "2,013 characters"
    assert app.tool_summary("read_page", 'No page 9 in "a.pdf". Known manuals: a.pdf').startswith("No page 9")
    assert app.tool_summary("lookup_dtc", "P0299: underboost") == "P0299: underboost"


# ---- server ----
@pytest.fixture
def live_server(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "h3"))
    answer = json.dumps({"kind": "howto", "title": "Remove caliper", "intro": "Two steps.",
                         "steps": [{"title": "Undo bolts", "text": "Undo the guide bolts.",
                                    "page": {"file": "sample.pdf", "page": 1}}]})
    words = [Delta("content", answer[i:i + 20]) for i in range(0, len(answer), 20)]
    backend = LiveBackend([[Delta("thinking", "plan"), _search(), DONE], words + [DONE]])
    core = app.Core(home=tmp_path / "h3", model=app.ChatModel(backend, "live-model"))
    core.library = lib_with_sample
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base, backend
    srv.stop()


def _sse(base, srv, chat):
    r = requests.get(base + "/api/events", params={"chat": chat, "since": 0, "t": srv.token}, stream=True, timeout=30)
    out = []
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
            if out[-1]["kind"] == "done":
                break
    return out


def test_server_streams_live_events_and_saves_footer(live_server):
    srv, base, _ = live_server
    h = {app.TOKEN_HEADER: srv.token}
    chat = requests.post(base + "/api/ask", json={"question": "caliper"}, headers=h, timeout=10).json()["chat"]
    evs = _sse(base, srv, chat)
    kinds = [e["kind"] for e in evs]
    for k in ("who", "meter", "thinking", "tool", "delta", "answer", "done"):
        assert k in kinds, k
    assert kinds.index("who") < kinds.index("thinking") and evs[kinds.index("who")]["model"] == "live-model"
    assert next(e for e in evs if e["kind"] == "tool")["label"] == 'searched "caliper"'
    ans = next(e for e in evs if e["kind"] == "answer")
    assert ans["thinking"] == "plan" and ans["stats"]["model"] == "live-model" and ans["stats"]["tool_calls"] == 1
    assert ans["stats"]["total_s"] is not None and "stopped" not in ans
    saved = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()["messages"][-1]
    assert saved["thinking"] == "plan" and saved["stats"]["tool_calls"] == 1  # D4: kept in the chat file


def test_server_stop_endpoint(live_server):
    srv, base, backend = live_server
    h = {app.TOKEN_HEADER: srv.token}
    backend.gap = 0.05
    backend.turns = [[Delta("content", f"w{i} ") for i in range(400)] + [DONE]]
    assert requests.post(base + "/api/stop", json={"chat": "nope"}, headers=h, timeout=5).json() == {"stopped": False}
    chat = requests.post(base + "/api/ask", json={"question": "caliper"}, headers=h, timeout=10).json()["chat"]
    time.sleep(0.4)
    t0 = time.perf_counter()
    assert requests.post(base + "/api/stop", json={"chat": chat}, headers=h, timeout=5).json() == {"stopped": True}
    evs = _sse(base, srv, chat)
    assert time.perf_counter() - t0 < 1.5
    ans = next(e for e in evs if e["kind"] == "answer")
    assert ans["stopped"] and ans["data"]["intro"].startswith("w0 w1")
    # the next question is not stopped by the old Stop
    backend.turns, backend.n, backend.gap = [[Delta("content", ANSWER), DONE]], 0, 0.0
    requests.post(base + "/api/ask", json={"question": "again", "chat": chat}, headers=h, timeout=10)
    assert "stopped" not in next(e for e in _sse(base, srv, chat) if e["kind"] == "answer")


def test_server_keep_going(live_server):
    srv, base, backend = live_server
    h = {app.TOKEN_HEADER: srv.token}
    chat = requests.post(base + "/api/ask", json={"question": "caliper"}, headers=h, timeout=10).json()["chat"]
    _sse(base, srv, chat)
    backend.turns, backend.n = [[Delta("content", ANSWER), DONE]], 0
    r = requests.post(base + "/api/ask", json={"keep_going": True, "chat": chat}, headers=h, timeout=10)
    assert r.status_code == 200
    _sse(base, srv, chat)
    msgs = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()["messages"]
    assert msgs[-2] == {"who": "me", "text": "Keep going", "keep_going": True} and msgs[-1]["who"] == "bot"
    agent = [m for m in backend.seen if any(x.get("content") == app.KEEP_GOING_PROMPT for x in m)]
    assert agent  # the agent loop got the Keep going message…
    msgs = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()["messages"]
    assert msgs[-1]["data"]["kind"] == "text" and msgs[-1]["data"]["markdown"] == ANSWER  # one sentence: no cards
