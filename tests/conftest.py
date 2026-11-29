import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402


@pytest.fixture
def tmp_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("SMOLAGENT_HOME", str(home))
    return home


@pytest.fixture(scope="session")
def _sample_pdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("pdfs") / "sample.pdf"
    app.make_sample_pdf(path)
    return path


@pytest.fixture
def text_pdf(_sample_pdf):
    return _sample_pdf


@pytest.fixture
def diagram_pdf(_sample_pdf):
    return _sample_pdf


@pytest.fixture
def corrupt_pdf(tmp_path):
    p = tmp_path / "bad.pdf"
    p.write_bytes(b"this is not a pdf at all")
    return p


@pytest.fixture(scope="session")
def embedder():
    return app.Embedder()


@pytest.fixture
def lib_with_sample(tmp_path, embedder, _sample_pdf):
    import shutil

    folder = tmp_path / "pdfs"
    folder.mkdir()
    shutil.copy(_sample_pdf, folder / "sample.pdf")
    lib = app.Library(tmp_path / "home", embedder)
    lib.index_folder(folder)
    return lib
