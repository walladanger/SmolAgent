"""Stage 5: vision tools (view_page, view_figure, zoom, mark_part), the image budget, photo marks and the phone
upload link."""
import io

import pytest
from PIL import Image

import app
from conftest import ScriptedModel
from test_pages import legend_pdf  # noqa: F401  (fixture)
from test_store_pages import store_home  # noqa: F401  (fixture)


def _tools(lib, book=None):
    book = book or app.VisionBook()
    return {t.name: t for t in app.vision_tools(lib, book)}, book


def _ctx():
    import threading

    return app.LoopContext(stop=threading.Event())


def _img(res):
    assert res.images, res.text
    return Image.open(io.BytesIO(res.images[0]))


def test_view_page_figure_zoom_and_mark(store_home, embedder):  # noqa: F811
    lib = app.Library(store_home, embedder)
    t, book = _tools(lib)
    page = t["view_page"].run({"file": "overview.pdf", "page": 1}, _ctx())
    assert page.text.startswith("image1:") and page.refs == [{"file": "overview.pdf", "page": 1}]
    im = _img(page)
    assert max(im.size) <= app.VIEW_MAX_PX and im.size[1] > im.size[0]
    fig = t["view_figure"].run({"file": "overview.pdf", "page": 1}, _ctx())
    assert fig.text.startswith("image2:") and "Legend:" in fig.text and "Cover Plate" in fig.text
    fbox = book.get("image2").box
    z = t["zoom"].run({"image": "image2", "x": 500, "y": 500, "w": 250, "h": 250}, _ctx())
    assert z.text.startswith("image3:")
    zbox = book.get("image3").box
    assert zbox[0] == pytest.approx(fbox[0] + fbox[2] / 2) and zbox[2] == pytest.approx(fbox[2] / 4)
    assert _img(z).size[0] > 100  # rendered sharper than the figure view
    m = t["mark_part"].run({"image": "image3", "x": 0, "y": 0, "w": 1000, "h": 1000, "label": "10 Guide Pins",
                            "step": 2}, _ctx())
    assert "Marked" in m.text
    mark = book.marks[0]
    assert mark["file"] == "overview.pdf" and mark["page"] == 1 and mark["step"] == 2
    assert mark["box"] == [round(v) for v in zbox]
    data = app._marks_data(book)
    assert data["marks"] == [mark] and data["photo_marks"] == []
    lib.close()


def test_vision_tool_errors(store_home, embedder):  # noqa: F811
    lib = app.Library(store_home, embedder)
    t, book = _tools(lib)
    with pytest.raises(ValueError, match="No manual"):
        t["view_page"].run({"file": "nope.pdf", "page": 1}, _ctx())
    with pytest.raises(ValueError, match="pages 1-"):
        t["view_page"].run({"file": "overview.pdf", "page": 99}, _ctx())
    assert "No image" in t["zoom"].run({"image": "image7", "x": 0, "y": 0, "w": 10, "h": 10}, _ctx()).text
    assert "no figures" in t["view_figure"].run({"file": "sample.pdf", "page": 1}, _ctx()).text
    assert all(x.needs_vision for x in t.values())
    lib.close()


def test_photo_zoom_and_mark(tmp_path, store_home, embedder):  # noqa: F811
    lib = app.Library(store_home, embedder)
    photo = tmp_path / "p.jpg"
    Image.new("RGB", (800, 600), (200, 30, 30)).save(photo)
    book = app.VisionBook([{"kind": "photo", "box": [0.0, 0.0, 1.0, 1.0], "photo": "abc123abc123.jpg",
                            "path": str(photo)}])
    t, _ = _tools(lib, book)
    z = t["zoom"].run({"image": "1", "x": 0, "y": 0, "w": 500, "h": 500}, _ctx())
    assert z.text.startswith("image2:") and _img(z).size == (400, 300)
    t["mark_part"].run({"image": "image2", "x": 500, "y": 500, "w": 500, "h": 500, "label": "Caliper"}, _ctx())
    pm = app._marks_data(book)["photo_marks"][0]
    assert pm["photo"] == "abc123abc123.jpg" and pm["box"] == [0.25, 0.25, 0.25, 0.25] and pm["step"] is None
    lib.close()


def test_mark_limit():
    book = app.VisionBook([{"kind": "photo", "box": [0, 0, 1, 1], "photo": "x", "path": ""}])
    t = {x.name: x for x in app.vision_tools(None, book)}
    for i in range(12):
        t["mark_part"].run({"image": "image1", "x": 1, "y": 1, "w": 5, "h": 5, "label": f"p{i}"}, _ctx())
    assert "limit" in t["mark_part"].run({"image": "image1", "x": 1, "y": 1, "w": 5, "h": 5, "label": "x"},
                                         _ctx()).text
    assert len(book.marks) == 12


def test_image_budget_keeps_newest_tool_images():
    msgs = [{"role": "user", "content": "q", "images": [b"photo"]}]
    for i in range(6):
        msgs.append({"role": "tool", "content": f"r{i}", "images": [f"i{i}".encode()]})
    app.enforce_image_budget(msgs, 4)
    assert msgs[0]["images"] == [b"photo"]  # the user's photo always stays
    kept = [m["images"] for m in msgs[1:]]
    assert kept == [[], [], [b"i2"], [b"i3"], [b"i4"], [b"i5"]]
    assert "hidden" in msgs[1]["content"] and "hidden" not in msgs[3]["content"]


def test_strands_image_budget():
    def tr(i):
        return {"toolResult": {"toolUseId": str(i), "content": [{"text": "t"}, {"image": {"x": i}}]}}
    smsgs = [{"role": "user", "content": [tr(i)]} for i in range(5)]
    app._strands_image_budget(smsgs, 2)
    imgs = [sum("image" in c for c in m["content"][0]["toolResult"]["content"]) for m in smsgs]
    assert imgs == [0, 0, 0, 1, 1]


def test_budget_setting_reaches_loop_budget():
    s = app.Settings(chat_image_budget=7)
    m = app.ChatModel(app.Backend(), "x")
    assert app.loop_budget(m, s).max_images == 7
    with pytest.raises(ValueError):
        app.apply_settings_patch(app.Settings(), {"chat_image_budget": 0})


def test_vision_tools_only_offered_to_vision_models_and_prompt(store_home, embedder):  # noqa: F811
    lib = app.Library(store_home, embedder)
    blind = ScriptedModel()
    loop = app.build_agent(lib, blind, True)
    assert "view_page" in loop.tools and "Looking at pages" not in loop.system
    seeing = ScriptedModel()
    seeing.vision = True
    assert "Looking at pages" in app.build_agent(lib, seeing, True).system
    lib.close()


class SeeingModel(ScriptedModel):
    """Looks at a figure, marks a part, then answers; records which images it was sent."""

    def __init__(self, answer):
        super().__init__(answer)
        self.vision = True
        self.script = [("view_figure", {"file": "overview.pdf", "page": 1}),
                       ("mark_part", {"image": "image2", "x": 100, "y": 100, "w": 200, "h": 200,
                                      "label": "10 Guide Pins", "step": 1}),
                       ("mark_part", {"image": "image1", "x": 0, "y": 0, "w": 500, "h": 500, "label": "Your caliper"}),
                       ("final_answer", {"answer": answer})]
        self.seen = []

    def generate(self, messages, **kw):
        self.seen.append(sum(1 for m in messages for c in m["content"] if c["type"] == "image"))
        return super().generate(messages, **kw)


def test_photo_answer_carries_marks(store_home, tmp_path):  # noqa: F811
    model = SeeingModel("1. Guide pins: pull the caps off (overview.pdf, p.1)\n2. Undo the pins (overview.pdf, p.1)")
    core = app.Core(home=store_home, model=model)
    core._sees = lambda role: True
    photo = tmp_path / "abcdefabcdef.jpg"
    Image.new("RGB", (640, 480), (90, 90, 90)).save(photo)
    att = [{"id": "abcdefabcdef.jpg", "path": str(photo), "name": "me.jpg", "kind": "image"}]
    evs = list(core.ask("what is this part", core.new_session(), structured=True, attachments=att))
    assert evs[-1].kind == "answer", [e.text for e in evs if e.kind == "error"]
    d = evs[-1].data
    assert d["photo_marks"] == [{"photo": "abcdefabcdef.jpg", "box": [0.0, 0.0, 0.5, 0.5], "label": "Your caliper",
                                 "step": None}]
    assert d["marks"][0]["file"] == "overview.pdf" and d["marks"][0]["step"] == 1
    assert model.seen[0] >= 1 and model.seen[1] >= 2  # the photo, then the photo and the figure
    core.library.close()


def test_phone_link_upload_flow(tmp_home):
    import requests

    link = app.PhoneLink(ip=lambda: "127.0.0.1")
    with pytest.raises(ValueError):
        link.start("not-a-chat")
    r = link.start("0123456789ab")
    assert r["url"].startswith("http://127.0.0.1:") and "/p/" in r["url"] and 'viewBox="0 0' in r["svg"]
    assert "Send photos" in requests.get(r["url"], timeout=5).text
    bad = r["url"].rsplit("/", 1)[0] + "/wrongtoken"
    assert requests.get(bad, timeout=5).status_code == 404
    buf = io.BytesIO()
    Image.new("RGB", (40, 30)).save(buf, "JPEG")
    up = requests.post(r["url"] + "/upload?name=engine.jpg", data=buf.getvalue(), timeout=5,
                       headers={"Content-Type": "image/jpeg"})
    assert up.status_code == 200, up.text
    heic = requests.post(r["url"] + "/upload", data=b"xx", timeout=5, headers={"Content-Type": "image/heic"})
    assert heic.status_code == 400 and "JPEG" in heic.json()["error"]
    assert requests.post(r["url"] + "/upload", data=b"%PDF", timeout=5,
                         headers={"Content-Type": "application/pdf"}).status_code == 400
    got = link.poll()
    assert got["active"] and got["count"] == 1 and got["uploads"][0]["name"] == "engine.jpg"
    assert app.upload_path("0123456789ab", got["uploads"][0]["id"]) is not None
    assert link.poll(1)["uploads"] == []
    link.stop()
    assert not link.poll()["active"]


def test_phone_link_expires(tmp_home, monkeypatch):
    import requests

    link = app.PhoneLink(ip=lambda: "127.0.0.1")
    r = link.start("0123456789ab")
    link.expires = 0  # time is up
    assert requests.get(r["url"], timeout=5).status_code == 404
    assert not link.poll()["active"]
    link.stop()


def test_phone_link_needs_a_network(tmp_home):
    with pytest.raises(RuntimeError, match="local network"):
        app.PhoneLink(ip=lambda: None).start("0123456789ab")
