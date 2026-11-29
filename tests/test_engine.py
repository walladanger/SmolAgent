import socket
import sys
import zipfile

import pytest
import requests

import app
from app import Engine, EngineError, Settings, data_dir
from conftest import FAKE_OLLAMA


@pytest.fixture(autouse=True)
def _no_amd(monkeypatch):
    monkeypatch.setattr(app, "has_amd_gpu", lambda: False)


def test_install_verifies_renames_and_records(tmp_home, release_server):
    eng = Engine(data_dir(), Settings(), base_url=release_server.url)
    assert eng.install("v9.9.9") == "v9.9.9" and eng.installed_version() == "v9.9.9"
    assert (data_dir() / "engine" / "v9.9.9" / "smolagent-engine.exe").exists()
    assert not (data_dir() / "engine" / "v9.9.9" / "ollama.exe").exists()
    assert (data_dir() / "engine" / "v9.9.9" / "lib" / "x.txt").exists()
    assert not (data_dir() / "engine" / "_dl").exists()


def test_install_reports_progress_and_prunes_old_versions(tmp_home, release_server):
    old = data_dir() / "engine" / "v0.0.1"
    old.mkdir(parents=True)
    (old / "junk").write_text("x")
    seen = []
    Engine(data_dir(), Settings(), base_url=release_server.url).install(
        "v9.9.9", progress=lambda a, d, t: seen.append((a, d, t)))
    assert seen and seen[-1][0] == "ollama-windows-amd64.zip" and seen[-1][1] == seen[-1][2] > 0
    assert not old.exists()


def test_checksum_mismatch_cleans_up(tmp_home, release_server):
    release_server.corrupt_checksum()
    with pytest.raises(EngineError, match="Checksum mismatch"):
        Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9")
    assert Engine(data_dir(), Settings()).installed_version() is None
    assert not any((data_dir() / "engine").rglob("*.zip*"))


def test_download_resumes_from_part_file(tmp_home, release_server):
    dl = data_dir() / "engine" / "_dl"
    dl.mkdir(parents=True)
    raw = release_server.zip_path.read_bytes()
    (dl / "ollama-windows-amd64.zip.part").write_bytes(raw[: len(raw) // 2])
    Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9")
    assert release_server.last_range_header == f"bytes={len(raw) // 2}-"
    exe = data_dir() / "engine" / "v9.9.9" / "smolagent-engine.exe"
    with zipfile.ZipFile(release_server.zip_path) as z:
        assert exe.read_bytes() == z.read("ollama.exe")


def test_rocm_downloaded_only_on_amd(tmp_home, release_server, monkeypatch):
    import hashlib
    d = release_server.root / "v9.9.9"
    with zipfile.ZipFile(d / "ollama-windows-amd64-rocm.zip", "w") as z:
        z.writestr("lib/ollama/rocm/r.txt", "r")
    digest = hashlib.sha256((d / "ollama-windows-amd64-rocm.zip").read_bytes()).hexdigest()
    with open(release_server.sums, "a") as f:
        f.write(f"{digest}  ./ollama-windows-amd64-rocm.zip\n")
    monkeypatch.setattr(app, "has_amd_gpu", lambda: True)
    Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9")
    assert (data_dir() / "engine" / "v9.9.9" / "lib" / "ollama" / "rocm" / "r.txt").exists()


def test_port_fallback_when_busy(tmp_home):
    with socket.socket() as s:
        if sys.platform != "win32":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 11435))
        s.listen()
        assert Engine(data_dir(), Settings()).pick_port() == 11436


def test_pick_port_never_11434_and_errors_when_exhausted(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings(engine_port=11434))
    assert eng.pick_port() != 11434
    monkeypatch.setattr(eng, "_bindable", lambda p: False)
    with pytest.raises(EngineError):
        eng.pick_port()


def test_start_stop_with_fake_server(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings())
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, str(FAKE_OLLAMA), "{port}"])
    try:
        url = eng.start(timeout=15)
        assert url.startswith("http://127.0.0.1:1143") and requests.get(url + "/api/version").ok
        assert eng.running() and eng.url == url
    finally:
        eng.stop()
    assert not eng.running() and eng.url is None


def test_start_early_exit_reports_log_tail(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings())
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, "-c", "print('boom-line'); raise SystemExit(3)"])
    with pytest.raises(EngineError, match="boom-line"):
        eng.start(timeout=15)
    assert not eng.running()


def test_env_points_at_own_models_dir_and_port(tmp_home):
    e = Engine(data_dir(), Settings()).env(11435)
    assert e["OLLAMA_HOST"] == "127.0.0.1:11435" and e["OLLAMA_MODELS"].endswith("models")
    assert e["OLLAMA_CONTEXT_LENGTH"] == "16384" and e["OLLAMA_KEEP_ALIVE"] == "10m"


def test_latest_version_from_redirect(tmp_home, monkeypatch):
    class R:
        url = "https://github.com/ollama/ollama/releases/tag/v1.2.3"
        def raise_for_status(self): pass
    monkeypatch.setattr(requests, "head", lambda *a, **k: R())
    assert Engine(data_dir(), Settings()).latest_version() == "v1.2.3"


def _fake_cmd(monkeypatch, eng):
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, str(FAKE_OLLAMA), "{port}"])


def test_restart_after_crash_releases_handles(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings())
    _fake_cmd(monkeypatch, eng)
    try:
        eng.start(timeout=15)
        first_log = eng._log
        eng._proc.kill()
        eng._proc.wait()
        assert not eng.running()
        url = eng.start(timeout=15)
        assert first_log.closed and requests.get(url + "/api/version").ok
    finally:
        eng.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="Job Objects are Windows-only")
def test_job_object_kills_engine_on_close(tmp_home, monkeypatch):
    import ctypes
    from ctypes import wintypes
    eng = Engine(data_dir(), Settings())
    _fake_cmd(monkeypatch, eng)
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
    k32.IsProcessInJob.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    try:
        eng.start(timeout=30)
        assert eng._job
        proc, job = eng._proc, eng._job
        res = wintypes.BOOL(0)
        assert k32.IsProcessInJob(int(proc._handle), job, ctypes.byref(res))
        assert res.value
        assert k32.CloseHandle(job)
        eng._job = None
        proc.wait(timeout=10)
    finally:
        eng.stop()
