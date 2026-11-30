"""Stage 10: attachments (photos, spec sheets) and point-and-ask."""
import io
import json

import pymupdf as fitz
import pytest
import requests
from PIL import Image

import app
from conftest import ScriptedModel
from test_pages import legend_pdf  # noqa: F401  (fixture)


def _jpeg():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 60, 30)).save(buf, "JPEG")
    return buf.getvalue()


def _pdf(text="Guide pin torque: 35 Nm"):
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), text)
    return doc.tobytes()


class Seeing(ScriptedModel):
    """Records what the agent sent; `vision` marks it as able to see images."""

    def __init__(self, answer, vision=True):
        super().__init__(answer)
        self.vision = vision
        self.seen = []

    def generate(self, messages, **kw):
        self.seen.append(messages)
        return super().generate(messages, **kw)


def _flat(messages):
    out = []
    for m in messages:
        content = m["content"] if isinstance(m, dict) else m.content
        for c in content if isinstance(content, list) else [{"type": "text", "text": str(content)}]:
            out.append(c)
    return out


def test_save_upload_validates(tmp_home):
    uid = app.save_upload("a" * 12, _jpeg(), "image/jpeg")
    assert uid.endswith(".jpg") and app.upload_path("a" * 12, uid).read_bytes()[:2] == b"\xff\xd8"
    for chat, data, ctype in [("a" * 12, b"x", "text/plain"), ("../etc", _jpeg(), "image/jpeg"),
                              ("a" * 12, b"not a pdf", "application/pdf"), ("a" * 12, b"", "image/png")]:
        with pytest.raises(ValueError):
            app.save_upload(chat, data, ctype)
    assert app.upload_path("a" * 12, "../config.json") is None


@pytest.fixture
def attach_server(tmp_path, monkeypatch, lib_with_sample):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "h3"))
    answer = json.dumps({"kind": "look", "title": "Brake caliper", "value": "Brake caliper", "intro": "Sure.",
                         "steps": [{"title": "Caliper", "text": "This is the caliper.", "page": {"file": "sample.pdf", "page": 1}}]})
    model = Seeing(answer)
    model.script = [("read_page", {"file": "sample.pdf", "page": 1}), ("final_answer", {"answer": answer})]
    core = app.Core(home=tmp_path / "h3", model=model)
    core.library = lib_with_sample
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield srv, base, model
    srv.stop()


def _wait_done(base, srv, chat):
    r = requests.get(base + "/api/events", params={"chat": chat, "since": 0, "t": srv.token}, stream=True, timeout=60)
    out = []
    for line in r.iter_lines(decode_unicode=True):
        if line.startswith("data: "):
            out.append(json.loads(line[6:]))
            if out[-1]["kind"] == "done":
                return out
    return out


def test_photo_upload_ask_and_history(attach_server):
    srv, base, model = attach_server
    h = {app.TOKEN_HEADER: srv.token}
    chat = requests.post(base + "/api/chat/new", json={}, headers=h, timeout=10).json()["chat"]
    up = requests.post(base + "/api/upload", params={"chat": chat, "name": "phone.jpg"}, data=_jpeg(),
                       headers={**h, "Content-Type": "image/jpeg"}, timeout=10).json()
    assert up["kind"] == "image" and up["name"] == "phone.jpg"
    assert requests.get(f"{base}/api/upload/{chat}/{up['id']}", headers=h, timeout=10).headers["Content-Type"] == "image/jpeg"
    r = requests.post(base + "/api/ask", json={"question": "", "chat": chat, "attachments": [up]}, headers=h, timeout=10)
    assert r.status_code == 200
    evs = _wait_done(base, srv, chat)
    ans = [e for e in evs if e["kind"] == "answer"][0]
    assert ans["badge"] == "Photo" and ans["data"]["value"] == "Brake caliper"
    parts = _flat(model.seen[0])
    assert any(p.get("type") == "image" for p in parts)
    assert any("Identify the part in the photo" in (p.get("text") or "") for p in parts)
    msgs = requests.get(base + "/api/chat", params={"id": chat}, headers=h, timeout=10).json()["messages"]
    assert msgs[0]["att"] == [{"id": up["id"], "name": "phone.jpg", "kind": "image"}] and msgs[0]["text"] == ""


def test_upload_rejects(attach_server):
    srv, base, _ = attach_server
    h = {app.TOKEN_HEADER: srv.token}
    chat = requests.post(base + "/api/chat/new", json={}, headers=h, timeout=10).json()["chat"]
    bad = requests.post(base + "/api/upload", params={"chat": chat}, data=b"hello", headers={**h, "Content-Type": "text/plain"}, timeout=10)
    assert bad.status_code == 400
    r = requests.post(base + "/api/ask", json={"question": "x", "chat": chat, "attachments": [{"id": "0" * 12 + ".jpg"}]},
                      headers=h, timeout=10)
    assert r.status_code == 400
    assert requests.post(base + "/api/upload", params={"chat": chat}, data=_jpeg(), timeout=10).status_code == 403


def test_photo_without_a_vision_model_says_so(tmp_home, lib_with_sample, tmp_path):
    core = app.Core(home=tmp_home, model=Seeing("x", vision=False))
    core.library = lib_with_sample
    p = tmp_path / "p.jpg"
    p.write_bytes(_jpeg())
    evs = list(core.ask("what is this", app.ChatSession(), structured=True,
                        attachments=[{"path": str(p), "kind": "image", "name": "p.jpg"}]))
    assert [e.kind for e in evs] == ["error"] and evs[0].text == app.NO_VISION_TEXT


def test_spec_sheet_text_goes_into_the_task(tmp_home, lib_with_sample, tmp_path):
    m = Seeing(json.dumps({"kind": "check", "title": "Sheet", "steps": [
        {"title": "Guide pin", "text": "Sheet: 35 Nm · Manual: 30 Nm", "chips": ["Mismatch"],
         "page": {"file": "sample.pdf", "page": 1}}]}), vision=False)
    core = app.Core(home=tmp_home, model=m)
    core.library = lib_with_sample
    p = tmp_path / "sheet.pdf"
    p.write_bytes(_pdf())
    evs = list(core.ask("", app.ChatSession(), structured=True,
                        attachments=[{"path": str(p), "kind": "pdf", "name": "sheet.pdf"}]))
    ans = [e for e in evs if e.kind == "answer"][0]
    assert ans.data["kind"] == "check" and ans.data["steps"][0]["chips"] == ["Mismatch"]
    text = " ".join(p.get("text") or "" for p in _flat(m.seen[0]))
    assert "Guide pin torque: 35 Nm" in text and '"check"' in text


def test_point_text_and_describe_point(legend_pdf, tmp_home):  # noqa: F811
    class Lib:
        def pdf_path(self, f):
            return legend_pdf

    lib = Lib()
    step = app.point_text(lib, {"kind": "step", "label": "Step 4 · Undo both guide pins", "text": "Undo the pins.",
                                "page": {"file": "x.pdf", "page": 40}})
    assert step == 'The user pointed at Step 4 · Undo both guide pins (x.pdf p.40): "Undo the pins.".'
    k = 110 / 72
    # a point inside the figure, close to where the fake OCR puts the "10" label
    s = 300 / 72
    lx, ly = 183 + 420 / s, 83 + 615 / s
    got = app.describe_point(lib, "overview.pdf", 1, lx * k, ly * k,
                             ocr_boxes_fn=lambda png: [("10", 400, 600, 440, 630), ("3", 50, 50, 70, 80)])
    assert "inside" in got and "nearest legend item 10 Guide Pins (30 Nm" in got
    outside = app.describe_point(lib, "overview.pdf", 1, 20 * k, 700 * k, ocr_boxes_fn=None)
    assert outside.endswith("(outside the figures, on the page text)")
