"""The user's own model folder (GGUF files): what is listed, and how a file becomes usable without a download."""
import os
import struct

import pytest
import requests

import app
from test_library import _wait


def _s(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def gguf(path, arch="qwen35", kind="model", chat=True, pad=0, file_type=None):
    """A tiny file with a real GGUF header."""
    kv = [_s("general.architecture") + struct.pack("<I", 8) + _s(arch),
          _s("general.type") + struct.pack("<I", 8) + _s(kind),
          _s("general.tags") + struct.pack("<IIQ", 9, 8, 2) + _s("a") + _s("b"),
          _s("x.rates") + struct.pack("<IIQ", 9, 6, 3) + b"\0" * 12]
    if file_type is not None:
        kv.append(_s("general.file_type") + struct.pack("<II", 4, file_type))
    if chat:
        kv.append(_s("tokenizer.ggml.model") + struct.pack("<I", 8) + _s("gpt2"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv)) + b"".join(kv) + b"\0" * pad)
    return path


def test_scan_lists_chat_models_only(tmp_path):
    a = tmp_path / "a"
    gguf(a / "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf")
    (a / "Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf").write_bytes(b"GGUF rest")
    gguf(a / "mmproj-Qwen4-35B-A3B-BF16.gguf", arch="clip", kind="mmproj", chat=False)
    gguf(a / "mtp-Qwen4-35B-A3B-Q8_0.gguf")
    gguf(a / "Inkling-DFlash2-Q8_0.gguf", arch="dflash")
    gguf(tmp_path / "img" / "Wan2.2-Q8_0.gguf", arch="wan", chat=False)
    gguf(tmp_path / "txt" / "umt5-xxl-Q8_0.gguf", arch="t5encoder")
    gguf(tmp_path / "My Model" / "Granite 4.1 8b.gguf", arch="granite", file_type=15)
    (tmp_path / "notes.gguf").write_text("not a model")
    got = {m.name: m for m in app.scan_model_folder(tmp_path)}
    assert set(got) == {"qwen4-35b-a3b:q8_0", "granite-4.1-8b:q4_k_m"}
    q = got["qwen4-35b-a3b:q8_0"]
    assert q.vision and [f.name[:6] for f in q.files] == ["Qwen4-", "Qwen4-", "mmproj"]
    assert q.size_bytes == sum(f.stat().st_size for f in q.files[:2]) and q.quant == "Q8_0"


def test_scan_missing_part_duplicates_and_same_name(tmp_path):
    gguf(tmp_path / "big-Q4_K_M-00001-of-00003.gguf")
    gguf(tmp_path / "one" / "m-Q4_0.gguf")
    gguf(tmp_path / "two" / "m-Q4_0.gguf")  # the same file twice: one entry
    gguf(tmp_path / "zed" / "m-Q4_0.gguf", pad=50)  # another model with that file name
    got = {m.name: m for m in app.scan_model_folder(tmp_path)}
    assert set(got) == {"big:q4_k_m", "m:q4_0", "m:q4_0-2"}
    assert got["big:q4_k_m"].error == "Part 2 of 3 is missing from the folder."


def test_projector_of_another_model_is_not_used(tmp_path):
    gguf(tmp_path / "Muse-30B-Uncensored-Q8_0.gguf")
    gguf(tmp_path / "mmproj-Muse-30B-INT4.gguf", arch="clip", kind="mmproj", chat=False)
    assert not app.scan_model_folder(tmp_path)[0].vision


@pytest.fixture
def folder_server(tmp_path, monkeypatch, fake_ollama_url):
    monkeypatch.setenv("SMOLAGENT_HOME", str(tmp_path / "home"))
    store = tmp_path / "store"
    (store / "blobs").mkdir(parents=True)
    monkeypatch.setenv("OLLAMA_MODELS", str(store))
    core = app.Core(home=tmp_path / "home")
    core.set_settings(app.replace(core.get_settings(), provider="ollama", ollama_url=fake_ollama_url, roles_set=True))
    srv = app.Server(core, app.ui_dir())
    base = srv.start().split("/?")[0]
    yield core, base, {app.TOKEN_HEADER: srv.token}, tmp_path / "models", store, fake_ollama_url
    srv.stop()
    core.library.close()


def _pick(base, h, folder, name):
    r = requests.post(base + "/api/settings", headers=h, timeout=10,
                      json={"model_folder": str(folder), "thorough_model": name, "quick_model": name})
    assert r.status_code == 200, r.text
    assert requests.post(base + "/api/setup/download", json={}, headers=h, timeout=10).json() == {"started": True}
    return {i["name"]: i for i in _wait(base, h, "setup_task")["setup_task"]["items"]}[name]


def test_folder_setting_and_listing(folder_server):
    core, base, h, folder, *_ = folder_server
    gguf(folder / "sub" / "granite-Q4_K_M.gguf")
    bad = requests.post(base + "/api/settings", json={"model_folder": str(folder / "nope")}, headers=h, timeout=10)
    assert bad.status_code == 400 and "doesn't exist" in bad.json()["error"]
    assert requests.get(base + "/api/local-models", headers=h, timeout=10).json() == {"folder": "", "models": []}
    requests.post(base + "/api/settings", json={"model_folder": f'"{folder}"'}, headers=h, timeout=10)
    got = requests.get(base + "/api/local-models", headers=h, timeout=10).json()
    assert got["folder"] == str(folder)
    assert got["models"] == [{"name": "granite:q4_k_m", "gb": 0.0, "quant": "Q4_K_M", "vision": False, "error": "",
                              "file": os.path.join("sub", "granite-Q4_K_M.gguf")}]


def test_setup_links_the_users_file(folder_server):
    core, base, h, folder, store, fake = folder_server
    f = gguf(folder / "granite-Q4_K_M.gguf")
    before = f.read_bytes()
    requests.post(fake + "/_config", json={"store": str(store)}, timeout=5)
    it = _pick(base, h, folder, "granite:q4_k_m")
    assert it["status"] == "ready" and it["pct"] == 100 and it["error"] is None
    blob, = (store / "blobs").iterdir()
    assert os.path.samefile(blob, f) and f.read_bytes() == before  # one copy on disk
    reqs = requests.get(fake + "/_requests", timeout=5).json()["requests"]
    assert "POST /api/create" in reqs and "POST /api/blobs" not in reqs and "POST /api/pull" not in reqs


def test_setup_copies_when_the_store_is_elsewhere(folder_server):
    core, base, h, folder, store, fake = folder_server
    gguf(folder / "granite-Q4_K_M.gguf")
    it = _pick(base, h, folder, "granite:q4_k_m")  # the fake doesn't look in `store`
    assert it["status"] == "ready"
    assert "POST /api/blobs" in requests.get(fake + "/_requests", timeout=5).json()["requests"]
    assert list((store / "blobs").iterdir()) == []


def test_refused_model_leaves_nothing_behind(folder_server):
    core, base, h, folder, store, fake = folder_server
    f = gguf(folder / "broken-Q8_0.gguf")
    requests.post(fake + "/_config", json={"store": str(store)}, timeout=5)
    it = _pick(base, h, folder, "broken:q8_0")
    assert it["status"] == "failed" and "unsupported model" in it["error"]
    assert list((store / "blobs").iterdir()) == [] and f.exists()


def test_no_room_to_copy_says_so(folder_server, monkeypatch):
    core, base, h, folder, store, fake = folder_server
    gguf(folder / "granite-Q4_K_M.gguf")
    monkeypatch.setattr(app.shutil, "disk_usage", lambda p: type("U", (), {"free": 0})())
    it = _pick(base, h, folder, "granite:q4_k_m")
    assert it["status"] == "failed" and "Not enough space" in it["error"]
