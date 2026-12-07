import json

import pytest

import app
from app import Settings, apply_preset, default_roles, load_settings, migrate_v1, role, route

A = ("qwen3.8:27b-q8_0", "qwen3:8b")
B = ("qwen3.8:27b-q8_0", "qwen3.8:27b-q4_K_M")
C = ("qwen3.8:27b-q8_0", "qwen3.8:27b-q8_0")
Q4 = "qwen3.8:27b-q4_K_M"


def test_defaults():
    s = Settings()
    assert s.num_ctx == 32768 and s.config_version == 3
    assert s.gpus is None and s.swapping is True and s.gpus_known == []


@pytest.mark.parametrize("name,pair", [("A", A), ("B", B), ("C", C)])
def test_presets(name, pair):
    s0 = Settings()
    s = apply_preset(s0, name)
    assert role(s, "thorough") == ("local", pair[0], True)
    assert role(s, "quick") == ("local", pair[1], False)
    assert s.roles_set is True
    assert s0.roles_set is False and s0.thorough_model == "qwen3:8b"


@pytest.mark.parametrize("vram,pair", [(48, (Q4, "qwen3:8b-q8_0")), (44, (Q4, "qwen3:8b-q8_0")), (24, (Q4, Q4)), (22, (Q4, Q4)),
                                       (12, ("qwen3:8b",) * 2), (0, ("qwen3:8b",) * 2)])
def test_default_roles(vram, pair):
    assert default_roles(vram) == pair


def test_migrate_engine_default_model():
    raw, mv = migrate_v1({"provider": "engine", "engine_model": "qwen3:8b", "num_ctx": 16384})
    assert raw["num_ctx"] == 32768 and raw["roles_set"] is False
    assert "engine_model" not in raw and raw["config_version"] == 2
    assert mv is None


def test_migrate_custom_engine_model():
    raw, _ = migrate_v1({"provider": "engine", "engine_model": "llama3.1:70b"})
    assert raw["thorough_model"] == raw["quick_model"] == "llama3.1:70b"
    assert raw["roles_set"] is True


def test_migrate_ollama_provider():
    raw, _ = migrate_v1({"provider": "ollama", "ollama_model": "mistral:7b", "num_ctx": 8192})
    assert raw["provider"] == "ollama" and raw["num_ctx"] == 8192
    assert raw["thorough_model"] == raw["quick_model"] == "mistral:7b"


@pytest.mark.parametrize("model,prov,name", [
    ("anthropic/claude-x", "anthropic", "claude-x"),
    ("gemini/gemini-2.5-pro", "gemini", "gemini-2.5-pro"),
    ("openai/gpt-x", "openai", "gpt-x"),
    ("gpt-x", "openai", "gpt-x"),
])
def test_migrate_cloud(model, prov, name):
    raw, mv = migrate_v1({"provider": "cloud", "cloud_model": model})
    assert raw["provider"] == "engine"
    assert raw["thorough_provider"] == raw["quick_provider"] == prov
    assert raw["thorough_model"] == raw["quick_model"] == name
    assert raw["roles_set"] is True and mv == prov


def test_migrate_unknown_cloud_prefix():
    raw, mv = migrate_v1({"provider": "cloud", "cloud_model": "groq/llama"})
    assert raw["thorough_provider"] == raw["quick_provider"] == "local"
    assert raw["roles_set"] is False and mv is None


def _v1_cloud(tmp_home):
    tmp_home.mkdir(parents=True, exist_ok=True)
    (tmp_home / "config.json").write_text(
        json.dumps({"provider": "cloud", "cloud_model": "anthropic/claude-x", "theme": "Ocean"}))


def test_load_settings_migrates_and_moves_key(tmp_home, monkeypatch):
    _v1_cloud(tmp_home)
    store = {("SmolAgent", "cloud_api_key"): "sk"}
    monkeypatch.setattr(app.keyring, "get_password", lambda s, u: store.get((s, u)))
    monkeypatch.setattr(app.keyring, "set_password", lambda s, u, v: store.__setitem__((s, u), v))
    monkeypatch.setattr(app.keyring, "delete_password", lambda s, u: store.pop((s, u), None))
    s = load_settings()
    assert store[("SmolAgent", "anthropic_api_key")] == "sk"
    assert ("SmolAgent", "cloud_api_key") not in store
    assert s.config_version == 3 and s.theme == "Ocean" and s.thorough_provider == "anthropic"
    assert json.loads((tmp_home / "config.json").read_text())["config_version"] == 3


def test_load_settings_survives_keyring_errors(tmp_home, monkeypatch):
    _v1_cloud(tmp_home)

    def boom(*a):
        raise RuntimeError("no keyring")

    monkeypatch.setattr(app.keyring, "get_password", boom)
    monkeypatch.setattr(app.keyring, "set_password", boom)
    monkeypatch.setattr(app.keyring, "delete_password", boom)
    s = load_settings()
    assert s.config_version == 3 and s.quick_model == "claude-x"


@pytest.mark.parametrize("q,mode,expected", [
    ("P0301 on cylinder 1", "auto", "thorough"),
    ("why does the fan run after shutdown", "auto", "thorough"),
    ("torque for caliper bolts", "auto", "quick"),
    ("where is fuse 23", "auto", "quick"),
    ("replace the timing belt", "auto", "thorough"),
    ("torque spec, car is misfiring", "auto", "thorough"),
    ("p0420", "auto", "thorough"),
    ("torque for caliper bolts", "thorough", "thorough"),
    ("why noise", "quick", "quick"),
    # R18: whole words (plus a plural s), so "spec" inside "inspect" or "fuse" inside "refuse" don't count
    ("how do I inspect the brake pads", "auto", "thorough"),
    ("low oil pressure light on", "auto", "thorough"),
    ("oil pressure warning lights on at idle", "auto", "thorough"),
    ("the radio refuses to turn on", "auto", "thorough"),
    ("brake fluid specs", "auto", "quick"),
    ("it stalls at idle, what's the fuel pressure", "auto", "thorough"),
    ("vibration at 60, what's the tyre pressure", "auto", "thorough"),
    ("decoder location", "auto", "quick"),
    # R23: inflected symptom words still count (stems keep only a left boundary)
    ("stalling, what is the idle speed spec", "auto", "thorough"),
    ("leaking coolant, what is the coolant capacity", "auto", "thorough"),
    ("faulty sensor location", "auto", "thorough"),
    ("intermittently cuts out, fuel pressure?", "auto", "thorough"),
    ("noisy wheel bearing torque", "auto", "thorough"),
    ("noise from the wheel bearing, torque?", "auto", "thorough"),
    ("noises when braking, pad gap", "auto", "thorough"),
])
def test_route(q, mode, expected):
    assert route(q, mode) == expected


# ---- final fix wave (v0.2): M1 ----
@pytest.mark.parametrize("ver", ["2", 2.5, None, [2]])
def test_load_settings_non_int_version_is_treated_as_v1(tmp_home, monkeypatch, ver):
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: None)
    tmp_home.mkdir(parents=True, exist_ok=True)
    (tmp_home / "config.json").write_text(json.dumps({"config_version": ver, "theme": "Ocean"}))
    s = load_settings()
    assert s.config_version == 3 and s.theme == "Ocean"
    assert json.loads((tmp_home / "config.json").read_text())["config_version"] == 3


def test_load_settings_survives_save_error_after_migration(tmp_home, monkeypatch):
    _v1_cloud(tmp_home)
    monkeypatch.setattr(app.keyring, "get_password", lambda *a: None)

    def read_only(s):
        raise PermissionError("read-only config folder")
    monkeypatch.setattr(app, "save_settings", read_only)
    s = load_settings()
    assert s.config_version == 3 and s.thorough_provider == "anthropic" and s.theme == "Ocean"
