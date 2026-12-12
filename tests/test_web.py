"""Stage 11: web extras (community tips, owner experiences): search, fetch, extraction, cache, no-network."""
import json
import socket

import pytest
import requests

import app
from conftest import ScriptedModel
from conftest import ChatMessage  # noqa: E402

DATA = {"kind": "howto", "title": "Front brake pads, replacing", "sources": [{"file": "sample.pdf", "page": 1}],
        "steps": [{"title": "Undo the guide pins", "text": "Undo both guide pins.", "chips": ["30 Nm on refit"], "detail": []},
                  {"title": "Fit the pads", "text": "Fit the pads.", "chips": [], "detail": []}]}


class FakeSearch:
    name = "FakeSearch"

    def __init__(self):
        self.queries, self.fetched = [], []

    def search(self, q, n=5):
        self.queries.append(q)
        return [{"title": "DIY brake guide", "url": "https://diy.example/brakes", "snippet": "pads"},
                {"title": "CC forum thread", "url": "https://forum.example/t/1", "snippet": "my pins"}]

    def fetch(self, url):
        self.fetched.append(url)
        return f"page text of {url}"


REPLY = json.dumps({"tips": [{"step": 1, "text": "Use a 7 mm hex bit. Clean the pins before refitting. Third sentence.", "source": 1},
                             {"step": 1, "text": "Tighten the pins to 35 Nm, owners say.", "source": 1}],
                    "experiences": [{"step": 2, "text": "One owner found the inner pad stuck in the piston clip.", "source": 2},
                                    {"step": 9, "text": "Out of range step number here.", "source": 2}]})


def test_switches_off_means_no_search_at_all():
    fs = FakeSearch()
    assert app.web_extras(DATA, "VW CC", False, False, fs, lambda p: REPLY) is None
    assert fs.queries == [] and fs.fetched == []


def test_extras_keep_good_items_drop_contradictions_and_cache(tmp_path):
    fs, asked = FakeSearch(), []
    out = app.web_extras(DATA, "VW CC", True, True, fs, lambda p: asked.append(p) or REPLY, tmp_path)
    assert out["tips"] == {"1": [["Use a 7 mm hex bit. Clean the pins before refitting.", "DIY brake guide",
                                  "https://diy.example/brakes"]]}  # 35 Nm tip dropped, 2 sentences max
    assert out["exp"]["2"][0][2] == "https://forum.example/t/1" and "9" not in out["exp"]
    assert fs.queries == ["VW CC Front brake pads, replacing tips", "VW CC Front brake pads, replacing forum experience"]
    assert "Undo both guide pins" in asked[0] and "page text of https://diy.example/brakes" in asked[0]
    fs2 = FakeSearch()
    assert app.web_extras(DATA, "VW CC", True, True, fs2, lambda p: "{}", tmp_path) == out and fs2.queries == []


def test_only_the_car_and_job_go_to_the_search_engine():
    fs = FakeSearch()
    app.web_extras(DATA, "VW CC", True, False, fs, lambda p: "{}")
    assert all("guide pins" not in q.lower() for q in fs.queries) and len(fs.queries) == 1


class _R:
    def __init__(self, text="", js=None, status=200, ctype="text/html"):
        self.text, self._js, self.status_code = text, js, status
        self.headers = {"Content-Type": ctype}
        self.encoding = "utf-8"

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        return self._js

    def iter_content(self, n):
        yield self.text.encode()


DDG = """<div class="result"><a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fforum.example%2Ft%2F9&rut=x">
VW CC <b>pads</b></a><a class="result__snippet" href="#">Swapped my <b>pads</b> today</a></div>"""


def test_duckduckgo_and_brave_parsing():
    calls = []

    def get(url, params=None, headers=None, timeout=None, stream=False):
        calls.append((url, params, headers))
        if "brave" in url:
            return _R(js={"web": {"results": [{"title": "B", "url": "https://b.example/x", "description": "d"}]}})
        return _R(DDG)

    ddg = app.WebSearch(None, get).search("vw cc pads")
    assert ddg == [{"title": "VW CC pads", "url": "https://forum.example/t/9", "snippet": "Swapped my pads today"}]
    brave = app.WebSearch("key-1", get)
    assert brave.name == "Brave Search" and brave.search("q")[0]["url"] == "https://b.example/x"
    assert calls[-1][2]["X-Subscription-Token"] == "key-1"


def test_fetch_respects_robots_and_strips_html():
    def get(url, headers=None, timeout=None, stream=False, params=None):
        if url.endswith("/robots.txt"):
            return _R("User-agent: *\nDisallow: /private/")
        return _R("<html><script>x()</script><nav>menu</nav><p>Clean the pins.</p></html>")

    ws = app.WebSearch(None, get)
    assert ws.fetch("https://site.example/private/a") == ""
    assert ws.fetch("https://site.example/ok") == "Clean the pins."


def test_car_name_from_page_header(tmp_path, embedder):
    import pymupdf as fitz

    folder = tmp_path / "pdfs"
    folder.mkdir()
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "CC 2010 ►, CC 2012 ►, Passat CC 2009 ►\nBrake System - Edition 12.2011")
    doc.save(folder / "b.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    assert app.car_name(lib, [{"file": "b.pdf", "page": 1}]) == "VW CC 2010"
    lib.close()


def test_core_with_both_switches_off_never_opens_a_socket(tmp_home, lib_with_sample, monkeypatch):
    answer = json.dumps({"kind": "howto", "title": "Pads", "steps": [{"title": "a", "text": "b", "page": {"file": "sample.pdf", "page": 1}},
                                                                    {"title": "c", "text": "d", "page": {"file": "sample.pdf", "page": 1}}]})
    core = app.Core(home=tmp_home, model=ScriptedModel(answer))
    core.library = lib_with_sample
    opened = []
    real = socket.socket.connect
    monkeypatch.setattr(socket.socket, "connect", lambda self, addr: opened.append(addr) or real(self, addr))
    evs = list(core.ask("how do I replace the pads", app.ChatSession(), structured=True))
    ans = [e for e in evs if e.kind == "answer"][0]
    assert core.web_extras(ans.data) is None
    assert opened == []


def test_chat_turn_pushes_extras(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "hw"))
    answer = json.dumps({"kind": "howto", "title": "Pads", "steps": [{"title": "Undo the guide pins", "text": "Undo pins.", "page": {"file": "sample.pdf", "page": 1}},
                                                                    {"title": "Fit the pads", "text": "Fit.", "page": {"file": "sample.pdf", "page": 1}}]})

    class M(ScriptedModel):
        def generate(self, messages, **kw):
            if kw.get("tools_to_call_from") is None and self.calls >= 2:
                return ChatMessage(role="assistant", content=REPLY)
            return super().generate(messages, **kw)

    core = app.Core(home=tmp_path / "hw", model=M(answer))
    core.library = lib_with_sample
    core.settings = app.replace(core.settings, web_tips=True, web_exp=True, web_car="VW CC")
    monkeypatch.setattr(app, "WebSearch", lambda key=None: FakeSearch())
    chats = app.Chats(core)
    run = chats.get(None)
    chats.ask(run, "how do I replace the pads", "auto")
    import time
    deadline = time.time() + 20
    while run.busy and time.time() < deadline:
        time.sleep(0.05)
    kinds = [e["kind"] for e in run.events]
    assert kinds[-2:] == ["extras", "done"] and run.messages[-1]["extras"]["engine"] == "FakeSearch"
    assert run.messages[-1]["extras"]["tips"]["1"][0][0].startswith("Use a 7 mm hex bit")


def test_fetch_blocks_non_http_private_hosts_and_redirects():
    calls = []

    def get(url, headers=None, timeout=None, stream=False, params=None):
        calls.append(url)
        if url.endswith("/robots.txt"):
            return _R("")
        if "redirect" in url:
            return _R("", status=302)
        return _R("<html><p>Public page</p></html>")

    ws = app.WebSearch(None, get)
    for bad in ("file:///etc/passwd", "http://127.0.0.1:11434/api/tags",
                "http://localhost:8080/", "http://169.254.169.254/latest/meta-data/"):
        assert ws.fetch(bad) == ""
    assert calls == []
    assert ws.fetch("https://site.example/redirect") == ""
    assert ws.fetch("https://site.example/ok") == "Public page"
