"""Startup speed: the search cache is built off the database lock, a background warm-up pays the first
question's one-time costs, and --prewarm (run by the installer) never fails."""
import threading

import numpy as np

import app


class _SlowBM25:
    """Stands in for rank_bm25.BM25Okapi: blocks until released, so a test can act mid-build."""
    started = threading.Event()
    release = threading.Event()

    def __init__(self, corpus):
        _SlowBM25.started.set()
        assert _SlowBM25.release.wait(10)
        self.n = len(corpus)

    def get_scores(self, q):
        return np.zeros(self.n)


def _slow_bm25(monkeypatch):
    import rank_bm25

    _SlowBM25.started.clear()
    _SlowBM25.release.clear()
    monkeypatch.setattr(rank_bm25, "BM25Okapi", _SlowBM25)


def test_cache_build_does_not_hold_the_db_lock(lib_with_sample, monkeypatch):
    _slow_bm25(monkeypatch)
    lib_with_sample._drop_cache()
    t = threading.Thread(target=lambda: lib_with_sample.search("caliper"))  # the first question's search
    t.start()
    assert _SlowBM25.started.wait(10)
    got = {}
    s = threading.Thread(target=lambda: got.setdefault("stats", lib_with_sample.stats()))
    s.start()
    s.join(5)  # the UI's status call answers while the cache is still building
    assert "stats" in got and got["stats"]["files"] == 1
    _SlowBM25.release.set()
    t.join(10)
    assert lib_with_sample._cache is not None


def test_build_that_raced_an_index_change_is_not_kept(lib_with_sample, monkeypatch):
    _slow_bm25(monkeypatch)
    lib_with_sample._drop_cache()
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", lib_with_sample._load()))
    t.start()
    assert _SlowBM25.started.wait(10)
    with lib_with_sample._lock:
        lib_with_sample._drop_cache()  # what _write_file / _delete_file do when the index changes
    _SlowBM25.release.set()
    t.join(10)
    assert out["r"][0]  # the caller still gets a consistent snapshot
    assert lib_with_sample._cache is None  # but the stale build isn't cached


def test_search_still_works_and_caches(lib_with_sample):
    lib_with_sample._drop_cache()
    assert lib_with_sample.search("caliper")
    assert lib_with_sample._cache is not None


def test_warm_builds_cache_and_loads_embedder(tmp_path, _sample_pdf):
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    calls = []

    class E(app.Embedder):
        def embed_query(self, text):
            calls.append(text)
            return super().embed_query(text)

    lib = app.Library(tmp_path / "home", E())
    lib.index_folder(folder)
    lib._drop_cache()
    assert lib.warm() > 0
    assert lib._cache is not None and calls == ["warm up"]
    lib.close()


def test_warm_on_empty_library_skips_embedder(tmp_path):
    class E(app.Embedder):
        def embed_query(self, text):
            raise AssertionError("no chunks: nothing to warm")

    lib = app.Library(tmp_path / "home", E())
    assert lib.warm() == 0
    lib.close()


def test_core_warm_up_never_raises(tmp_home, monkeypatch):
    core = app.Core()
    monkeypatch.setattr(core.library, "warm", lambda: (_ for _ in ()).throw(RuntimeError("disk gone")))
    times = core.warm_up()
    assert "litellm" in times and "search" in times
    core.library.close()


def test_prewarm_flag_and_exit_code(monkeypatch, capsys):
    assert app.parse_args(["--prewarm"]).prewarm
    monkeypatch.setattr(app, "PREWARM_MODULES", ("json", "no_such_module_xyz"))

    class Boom(app.Embedder):
        def embed_query(self, text):
            raise RuntimeError("model missing")

    monkeypatch.setattr(app, "Embedder", Boom)
    assert app._prewarm() == 0  # an install never fails because of the warm-up
    out = capsys.readouterr().out
    assert "no_such_module_xyz" in out and "model missing" in out and "prewarm done" in out


def test_startup_log_line(capsys):
    app._startup_log("modules loaded")
    line = capsys.readouterr().out
    assert "startup +" in line and "modules loaded" in line
