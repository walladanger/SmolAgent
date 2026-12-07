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
    assert e["OLLAMA_CONTEXT_LENGTH"] == "32768" and e["OLLAMA_KEEP_ALIVE"] == "10m"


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


# ---- final fix wave: C2 (engine install/start safety) ----
import threading  # noqa: E402


def _tree(root):
    return sorted((str(p.relative_to(root)), p.stat().st_mtime_ns) for p in root.rglob("*"))


def test_install_when_installed_is_noop(tmp_home, release_server):
    eng = Engine(data_dir(), Settings(), base_url=release_server.url)
    eng.install("v9.9.9")
    before, n = _tree(eng.root), len(release_server.requests)
    assert eng.install("v9.9.9") == "v9.9.9"
    assert len(release_server.requests) == n and _tree(eng.root) == before


def _running_fake(monkeypatch, eng):
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, str(FAKE_OLLAMA), "{port}"])
    eng.start(timeout=15)
    return eng._proc.pid


def test_install_new_version_while_running_keeps_engine_usable(tmp_home, release_server, monkeypatch):
    eng = Engine(data_dir(), Settings(), base_url=release_server.url)
    eng.install("v9.9.9")
    release_server.add_version("v9.9.10")
    gutted = []
    real_rmtree = app.shutil.rmtree

    def spy(path, *a, **k):  # Windows guts a live engine dir when it is rmtree'd
        if eng.running():
            gutted.append(str(path))
        return real_rmtree(path, *a, **k)

    monkeypatch.setattr(app.shutil, "rmtree", spy)
    try:
        pid = _running_fake(monkeypatch, eng)
        assert eng.install("v9.9.10") == "v9.9.10"
        assert gutted == []
        assert eng.running() and eng._proc.pid != pid  # stopped for the swap, then restarted
        assert requests.get(eng.url + "/api/version", timeout=5).ok
        assert eng.installed_version() == "v9.9.10" and not (eng.root / "v9.9.9").exists()
        assert (eng.root / "v9.9.10" / "smolagent-engine.exe").exists()
    finally:
        eng.stop()


def test_reinstall_over_damaged_version_dir(tmp_home, release_server):
    eng = Engine(data_dir(), Settings(), base_url=release_server.url)
    eng.install("v9.9.9")
    (eng.root / "v9.9.9" / "smolagent-engine.exe").unlink()  # exe gone: not a no-op
    assert eng.install("v9.9.9") == "v9.9.9"
    assert (eng.root / "v9.9.9" / "smolagent-engine.exe").exists()
    assert [p.name for p in eng.root.iterdir() if p.is_dir()] == ["v9.9.9"]


def test_bad_zip_is_engine_error(tmp_home, release_server):
    release_server.add_version("v9.9.8", data=b"not a zip at all")
    with pytest.raises(EngineError):
        Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.8")


def test_concurrent_start_one_process_same_url(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings())
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, str(FAKE_OLLAMA), "{port}"])
    spawned = []
    real_popen = app.subprocess.Popen

    def counting_popen(*a, **k):
        spawned.append(a[0])
        return real_popen(*a, **k)

    monkeypatch.setattr(app.subprocess, "Popen", counting_popen)
    urls, errors = [], []

    def go():
        try:
            urls.append(eng.start(timeout=15))
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=go) for _ in range(2)]
    try:
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        assert errors == [] and len(spawned) == 1
        assert len(urls) == 2 and urls[0] == urls[1] == eng.url
        assert requests.get(eng.url + "/api/version", timeout=5).ok
    finally:
        eng.stop()


def test_stop_cancels_a_start_in_progress(tmp_home, monkeypatch):
    eng = Engine(data_dir(), Settings())
    # a process that never answers /api/version
    monkeypatch.setattr(eng, "command", lambda: [sys.executable, "-c", "import time; time.sleep(60)"])
    errors = []

    def go():
        try:
            eng.start(timeout=30)
        except EngineError as e:
            errors.append(str(e))

    t = threading.Thread(target=go)
    t.start()
    import time
    end = time.time() + 10
    while not eng.running() and time.time() < end:
        time.sleep(0.02)
    t0 = time.time()
    eng.stop()
    t.join(10)
    assert time.time() - t0 < 8 and not t.is_alive()
    assert errors and "cancelled" in errors[0] and not eng.running()


# ---- I6: a shared models folder must not let the engine prune the user's blobs ----
def test_env_sets_noprune_only_for_a_custom_models_dir(tmp_home, monkeypatch, tmp_path):
    monkeypatch.delenv("OLLAMA_NOPRUNE", raising=False)
    assert "OLLAMA_NOPRUNE" not in Engine(data_dir(), Settings()).env(11435)
    e = Engine(data_dir(), Settings(engine_models_dir=str(tmp_path / "ollama-models"))).env(11435)
    assert e["OLLAMA_NOPRUNE"] == "1" and e["OLLAMA_MODELS"] == str(tmp_path / "ollama-models")


# ---- I8: a verified zip left in _dl is reused; I7(c): install phases ----
def test_verified_zip_in_dl_is_not_downloaded_again(tmp_home, release_server):
    dl = data_dir() / "engine" / "_dl"
    dl.mkdir(parents=True)
    (dl / release_server.asset).write_bytes(release_server.zip_path.read_bytes())
    seen = []
    Engine(data_dir(), Settings(), base_url=release_server.url).install(
        "v9.9.9", progress=lambda a, d, t: seen.append((a, d, t)))
    assert release_server.asset_gets() == 0
    assert (data_dir() / "engine" / "v9.9.9" / "smolagent-engine.exe").exists()
    assert seen and seen[-1][1] == seen[-1][2] > 0  # still reported as complete


def test_stale_zip_in_dl_is_replaced(tmp_home, release_server):
    dl = data_dir() / "engine" / "_dl"
    dl.mkdir(parents=True)
    (dl / release_server.asset).write_bytes(b"a zip from some other version")
    Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9")
    assert release_server.asset_gets() == 1
    assert Engine(data_dir(), Settings()).is_installed("v9.9.9")


def test_install_reports_verify_and_unpack_phases(tmp_home, release_server):
    phases = []
    Engine(data_dir(), Settings(), base_url=release_server.url).install("v9.9.9", phase=phases.append)
    assert phases == ["Verifying the engine…", "Unpacking the engine…"]


# ---- GPU detection and selection ----
from types import SimpleNamespace  # noqa: E402

from app import GpuInfo, detect_gpus, resolve_gpus  # noqa: E402

_CSV = ("GPU-aaa, NVIDIA GeForce Compute GPU, 24576, 4, 8, Disabled\n"
        "GPU-ccc, NVIDIA GeForce Display GPU, 12282, 4, 1, Enabled\n")


def test_detect_gpus_parses_csv():
    seen = []

    def run(argv, **kw):
        seen.append((argv, kw))
        return SimpleNamespace(returncode=0, stdout=_CSV)
    g = detect_gpus(run)
    assert g[0] == GpuInfo("GPU-aaa", "NVIDIA GeForce Compute GPU", 24576, "4", "8", False)
    assert g[1].display is True and g[1].uuid == "GPU-ccc" and g[1].vram_mb == 12282
    assert seen[0][0] == ["nvidia-smi", "--query-gpu=uuid,name,memory.total,pcie.link.gen.max,"
                          "pcie.link.width.current,display_active", "--format=csv,noheader,nounits"]
    assert seen[0][1]["timeout"] == 10


def test_detect_gpus_missing_binary():
    def missing(argv, **kw):
        raise FileNotFoundError("nvidia-smi")
    assert detect_gpus(missing) == []
    assert detect_gpus(lambda argv, **kw: SimpleNamespace(returncode=9, stdout=_CSV)) == []
    na = SimpleNamespace(returncode=0, stdout="GPU-x, Foo, 8192, [N/A], [N/A], [N/A]\n")
    g = detect_gpus(lambda argv, **kw: na)
    assert g == [GpuInfo("GPU-x", "Foo", 8192, "?", "?", False)]


def _gpus(*names):
    return [GpuInfo(f"GPU-{n}", f"Card {n}", 24576, "4", "8", False) for n in names]


def test_resolve_first_run():
    s = Settings()
    c = resolve_gpus(s, _gpus("aaa", "bbb", "ccc"))
    assert c.visible == "GPU-aaa,GPU-bbb,GPU-ccc"
    assert c.settings.gpus == c.settings.gpus_known == ["GPU-aaa", "GPU-bbb", "GPU-ccc"]
    assert len(c.notices) == 1 and c.notices[0].startswith("Using all 3 GPUs:")
    assert s.gpus is None and s.gpus_known == []  # input untouched


def test_resolve_user_choice_sticks():
    s = Settings(gpus=["GPU-aaa", "GPU-bbb"], gpus_known=["GPU-aaa", "GPU-bbb", "GPU-ccc"])
    c = resolve_gpus(s, _gpus("aaa", "bbb", "ccc"))
    assert c.visible == "GPU-aaa,GPU-bbb" and c.notices == []


def test_resolve_new_gpu():
    s = Settings(gpus=["GPU-aaa"], gpus_known=["GPU-aaa", "GPU-bbb"])
    c = resolve_gpus(s, _gpus("aaa", "bbb", "ddd"))
    assert c.visible == "GPU-aaa,GPU-ddd"
    assert c.settings.gpus == ["GPU-aaa", "GPU-ddd"] and c.settings.gpus_known == ["GPU-aaa", "GPU-bbb", "GPU-ddd"]
    assert c.notices == ["New GPU found: Card ddd. In use. Change in Settings → GPUs."]
    assert s.gpus == ["GPU-aaa"] and s.gpus_known == ["GPU-aaa", "GPU-bbb"]  # no shared lists mutated


def test_resolve_saved_gpus_gone():
    c = resolve_gpus(Settings(gpus=["GPU-old"], gpus_known=["GPU-old"]), _gpus("aaa", "bbb"))
    assert c.visible == "GPU-aaa,GPU-bbb" and c.settings.gpus == ["GPU-aaa", "GPU-bbb"]
    assert len(c.notices) == 1 and c.notices[0].startswith("Your saved GPUs aren't in this PC.")


def test_resolve_cpu_only():
    assert resolve_gpus(Settings(cpu_only=True), _gpus("aaa")).visible == "-1"
    c = resolve_gpus(Settings(gpus=[], gpus_known=["GPU-aaa"]), _gpus("aaa"))
    assert c.visible == "-1" and c.notices == []


def test_resolve_no_nvidia():
    s = Settings()
    c = resolve_gpus(s, [])
    assert c.visible is None and c.settings == s and c.notices == []
    c = resolve_gpus(Settings(cpu_only=True), [])  # explicit CPU only wins even with nothing detected
    assert c.visible == "-1" and c.notices == []


def test_env_gpu_and_kv(tmp_home, monkeypatch):
    for k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION"):
        monkeypatch.delenv(k, raising=False)
    eng = Engine(data_dir(), Settings())
    e = eng.env(11435)
    assert not {"CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "OLLAMA_KV_CACHE_TYPE", "OLLAMA_FLASH_ATTENTION"} & e.keys()
    eng.gpu_visible = "GPU-aaa"
    e = eng.env(11435)
    assert e["CUDA_VISIBLE_DEVICES"] == "GPU-aaa" and "HIP_VISIBLE_DEVICES" not in e
    eng.gpu_visible = "-1"
    e = eng.env(11435)
    assert e["CUDA_VISIBLE_DEVICES"] == e["HIP_VISIBLE_DEVICES"] == "-1"
    eng.settings = Settings(kv_cache="q8_0")
    e = eng.env(11435)
    assert e["OLLAMA_KV_CACHE_TYPE"] == "q8_0" and e["OLLAMA_FLASH_ATTENTION"] == "1"
