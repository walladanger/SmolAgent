"""Startup speed: searches never hold the lookup lock, a background warm-up pays the first question's one-time
costs, and --prewarm (run by the installer) never fails."""
import threading

import app


def test_search_does_not_hold_the_lookup_lock(lib_with_sample, monkeypatch):
    """A slow search (a big library's vector scan) must not stall the UI's status calls."""
    started, release = threading.Event(), threading.Event()
    real = lib_with_sample._vec_candidates

    def slow(qv, n):
        started.set()
        assert release.wait(10)
        return real(qv, n)

    monkeypatch.setattr(lib_with_sample, "_vec_candidates", slow)
    t = threading.Thread(target=lambda: lib_with_sample.search("caliper"))  # the first question's search
    t.start()
    assert started.wait(10)
    got = {}
    s = threading.Thread(target=lambda: got.update(stats=lib_with_sample.stats(),
                                                   counts=lib_with_sample.page_counts()))
    s.start()
    s.join(5)  # the UI's status calls answer while the search is still running
    assert "stats" in got and got["stats"]["files"] == 1 and got["counts"] == {"sample.pdf": 2}
    release.set()
    t.join(10)


def test_search_works_after_reopen(lib_with_sample, embedder):
    home = lib_with_sample.home
    lib_with_sample.close()
    lib = app.Library(home, embedder)
    assert lib.search("caliper")[0].page == 1
    lib.close()


def test_warm_loads_embedder(tmp_path, _sample_pdf):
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
    assert lib.warm() > 0
    assert calls == ["warm up"]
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
    assert "search" in times and "litellm" not in times  # no LiteLLM import to warm any more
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
