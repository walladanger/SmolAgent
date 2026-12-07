"""Stage 2: the own agent loop (OwnLoop) against a scripted backend: turns, parallel tools, budget reminders and
the limit, completion check, repeat nudge, pruning, spill, text tool calls, Stop."""
import threading
import time

import app


class Turns(app.Backend):
    """A backend that replies with scripted turns: each a dict with content, thinking and calls [(name, args)].
    The last turn repeats. Every request's messages and tools are recorded."""

    def __init__(self, *turns, delay=0.0):
        super().__init__()
        self.turns, self.i, self.seen, self.delay = list(turns), 0, [], delay

    def _stream(self, model, messages, tools, think, fmt, options, stop):
        self.seen.append(([dict(m) for m in messages], [t["name"] for t in tools or []]))
        t = self.turns[min(self.i, len(self.turns) - 1)]
        self.i += 1
        if self.delay:
            time.sleep(self.delay)
        if t.get("thinking"):
            yield app.Delta("thinking", t["thinking"])
        if t.get("content"):
            for word in t["content"].split(" "):
                yield app.Delta("content", word + " ")
        calls = [{"id": f"c{self.i}_{j}", "name": n, "arguments": a} for j, (n, a) in enumerate(t.get("calls", []))]
        if calls and tools:
            yield app.Delta("tool_calls", tool_calls=calls)
        yield app.Delta("done", usage={"tokens_in": 10, "tokens_out": 5}, timings={"ttft_s": 0.01})


def _tool(name, fn, timeout=5, aliases=()):
    return app.AgentTool(name, f"{name} tool", {"type": "object", "properties": {}}, fn, aliases, timeout_s=timeout)


def _run(loop, backend, budget=None, stop=None, vision=False):
    model = app.ChatModel(backend, "scripted", vision=vision)
    msgs = [{"role": "user", "content": "How do I remove the caliper?"}]
    evs = list(loop.run(model, msgs, budget, stop))
    return evs, msgs


def test_tool_turn_then_answer_with_events():
    calls = []
    lookup = _tool("search", lambda a, ctx: calls.append(a) or app.ToolResult(f"hit for {a['query']}",
                                                                                refs=[{"file": "B.pdf", "page": 4}]),
                   aliases=("search_manuals",))
    b = Turns({"thinking": "look it up", "calls": [("search_manuals", {"query": "caliper"})]},
              {"content": "Undo the guide bolts (B.pdf, p.4)."})
    evs, msgs = _run(app.OwnLoop([lookup], system="SYS"), b)
    kinds = [e.kind for e in evs]
    assert kinds[0] == "thinking" and "tool_start" in kinds and "tool_end" in kinds and kinds[-2:] == ["stats", "answer"]
    ans = evs[-1]
    assert ans.text.strip() == "Undo the guide bolts (B.pdf, p.4)." and ans.data["read"] == {("B.pdf", 4)}
    assert calls == [{"query": "caliper"}]  # the alias ran the real tool
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert b.seen[0][1] == ["search", "read_more"]  # aliases aren't offered
    stats = evs[-2].data
    assert stats["requests"] == 2 and stats["tool_calls"] == 1 and stats["tokens_out"] == 10


def test_tools_run_in_parallel_and_settle_in_order():
    def slow(a, ctx):
        time.sleep(0.4)
        return app.ToolResult(a["n"])
    b = Turns({"calls": [("slow", {"n": "1"}), ("slow", {"n": "2"}), ("slow", {"n": "3"}), ("slow", {"n": "4"})]},
              {"content": "done"})
    t0 = time.perf_counter()
    evs, msgs = _run(app.OwnLoop([_tool("slow", slow)]), b)
    assert time.perf_counter() - t0 < 1.2  # four 0.4 s tools in parallel
    assert [m["content"] for m in msgs if m["role"] == "tool"] == ["1", "2", "3", "4"]


def test_tool_timeout_and_errors_are_results():
    def hang(a, ctx):
        time.sleep(3)
        return app.ToolResult("late")
    boom = _tool("boom", lambda a, ctx: 1 / 0)
    b = Turns({"calls": [("hang", {}), ("boom", {}), ("nope", {})]}, {"content": "ok"})
    evs, msgs = _run(app.OwnLoop([_tool("hang", hang, timeout=0.3), boom]), b)
    texts = [m["content"] for m in msgs if m["role"] == "tool"]
    assert "took too long" in texts[0] and "boom failed: ZeroDivisionError" in texts[1] and "Unknown tool" in texts[2]
    assert evs[-1].kind == "answer"


def test_budget_reminders_then_limit_turns_tools_off():
    b = Turns(*[{"calls": [("t", {"i": i})]} for i in range(5)], {"content": "write-up"})
    evs, msgs = _run(app.OwnLoop([_tool("t", lambda a, ctx: app.ToolResult("x"))]), b, app.Budget(max_tool_calls=5))
    reminders = [m["content"] for m in msgs if m["role"] == "user" and m["content"].startswith("[System reminder]")]
    assert any("50 %" in r for r in reminders) and any("80 %" in r for r in reminders)
    assert any("tools are off" in r for r in reminders)
    assert b.seen[-1][1] == []  # the last request offered no tools
    assert any(e.kind == "budget" for e in evs) and evs[-1].data["budget_hit"] is True


def test_completion_check_reminds_then_shows_failures():
    b = Turns({"content": "no citation"}, {"content": "still none"}, {"content": "nope"})
    loop = app.OwnLoop([], check=lambda ans, ctx: ["cite the page you read"])
    evs, msgs = _run(loop, b)
    assert sum(1 for e in evs if e.kind == "notice") == app.LOOP_MAX_CHECK_ROUNDS
    assert evs[-1].data["problems"] == ["cite the page you read"]
    good = Turns({"content": "bad"}, {"content": "good (B.pdf, p.1)"})
    evs, _ = _run(app.OwnLoop([], check=lambda ans, ctx: [] if "p.1" in ans else ["cite"]), good)
    assert evs[-1].text.strip() == "good (B.pdf, p.1)" and evs[-1].data["problems"] == []


def test_repeat_call_nudge():
    b = Turns({"calls": [("t", {"q": "same"})]}, {"calls": [("t", {"q": "same"})]}, {"calls": [("t", {"q": "same"})]},
              {"content": "fine"})
    evs, msgs = _run(app.OwnLoop([_tool("t", lambda a, ctx: app.ToolResult("x"))]), b, app.Budget(max_tool_calls=None))
    assert any("same tool call 3 times" in m["content"] for m in msgs if m["role"] == "user")


def test_prune_old_results_and_spill_long_ones():
    long = "word " * 5000
    turns = [{"calls": [("t", {"i": i})]} for i in range(8)] + [{"calls": [("read_more", {"locator": "spill:1", "part": 2})]},
                                                               {"content": "end"}]
    evs, msgs = _run(app.OwnLoop([_tool("t", lambda a, ctx: app.ToolResult(long))]), Turns(*turns),
                     app.Budget(max_tool_calls=None))
    tool_msgs = [m for m in msgs if m["role"] == "tool"]
    assert tool_msgs[0].get("pruned") and "pruned" in tool_msgs[0]["content"]
    assert 'call read_more with locator "spill:8"' in tool_msgs[-2]["content"]
    assert tool_msgs[-1]["content"].startswith("word ")  # read_more returned part 2


def test_text_format_tool_call_fallback():
    seen = []
    t = _tool("search", lambda a, ctx: seen.append(a) or app.ToolResult("hit"))
    b = Turns({"content": '<tool_call>{"name": "search", "arguments": {"query": "pads"}}</tool_call>'}, {"content": "ok"})
    evs, msgs = _run(app.OwnLoop([t]), b)
    assert seen == [{"query": "pads"}] and evs[-1].text.strip() == "ok"
    assert app.text_tool_calls('{"name": "search", "arguments": {}}', {"search"})[0]["name"] == "search"
    assert app.text_tool_calls('{"kind": "look"}', {"search"}) == []


def test_stop_during_tools_ends_quickly():
    stop = threading.Event()

    def slow(a, ctx):
        stop.set()
        time.sleep(5)
        return app.ToolResult("late")
    b = Turns({"calls": [("slow", {})]}, {"content": "never"})
    t0 = time.perf_counter()
    evs, _ = _run(app.OwnLoop([_tool("slow", slow, timeout=30)]), b, stop=stop)
    assert time.perf_counter() - t0 < 2.5 and evs[-1].kind == "answer" and evs[-1].data["stopped"]


def test_images_reach_vision_models_only():
    img = b"\x89PNG\r\n\x1a\n"
    t = _tool("view", lambda a, ctx: app.ToolResult("page", images=[img]))
    _, msgs = _run(app.OwnLoop([t]), Turns({"calls": [("view", {})]}, {"content": "ok"}), vision=True)
    assert [m for m in msgs if m["role"] == "tool"][0]["images"] == [img]
    _, msgs = _run(app.OwnLoop([t]), Turns({"calls": [("view", {})]}, {"content": "ok"}), vision=False)
    assert [m for m in msgs if m["role"] == "tool"][0]["images"] == []


def test_store_tools_names_aliases_and_page_refs(lib_with_sample):
    tools = {t.name: t for t in app.store_tools(lib_with_sample)}
    assert {"search", "read_page", "list_sources", "open", "get_spec", "get_table", "lookup_dtc", "lookup_diag"} <= set(tools)
    assert tools["search"].aliases == ("search_manuals",) and tools["list_sources"].aliases == ("list_manuals",)
    ctx = app.LoopContext(stop=threading.Event())
    r = tools["read_page"].run({"file": "sample.pdf", "page": 1}, ctx)
    assert "caliper" in r.text and r.refs == [{"file": "sample.pdf", "page": 1}]
    sid = lib_with_sample.source_id("sample.pdf")
    assert tools["open"].run({"evidence_id": f"pg:{sid}:2"}, ctx).refs == [{"file": "sample.pdf", "page": 2}]
    assert tools["search"].parameters["required"] == ["query"]


def test_compact_history():
    h = app.compact_history([{"role": "system", "content": "S"}, {"role": "user", "content": "q", "images": [b"x"]},
                             {"role": "tool", "content": "y" * 3000, "images": [b"x"]}])
    assert [m["role"] for m in h] == ["user", "tool"] and h[0]["images"] == [] and len(h[1]["content"]) < 1600
