import importlib
import os
import sys
from pathlib import Path


def test_profile_switch_clears_previous_profile_env_vars(monkeypatch, tmp_path):
    base = tmp_path / ".hermes"
    (base / "profiles" / "p1").mkdir(parents=True)
    (base / "profiles" / "p2").mkdir(parents=True)
    (base / "profiles" / "p1" / ".env").write_text(
        "OPENAI_API_KEY=secret-from-p1\nexport CUSTOM_TOKEN=token-from-p1\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_BASE_HOME", str(base))
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("CUSTOM_TOKEN", raising=False)

    # Point the module's cached base-home at our temp base via monkeypatch
    # (auto-restored at teardown) instead of deleting + re-importing api.profiles.
    # The delitem+import_module approach swapped the module object and poisoned
    # dependent modules' cached references, breaking later tests under sharding.
    import api.profiles as profiles
    monkeypatch.setattr(profiles, "_DEFAULT_HERMES_HOME", base)

    profiles.init_profile_state()
    profiles.switch_profile("p1")
    assert os.environ.get("OPENAI_API_KEY") == "secret-from-p1"
    assert os.environ.get("CUSTOM_TOKEN") == "token-from-p1"

    profiles.switch_profile("p2")
    assert os.environ.get("OPENAI_API_KEY") is None
    assert os.environ.get("CUSTOM_TOKEN") is None
    assert profiles.get_active_profile_name() == "p2"


def test_reload_dotenv_applies_external_secret_sources_and_clears_them_on_switch(
    monkeypatch, tmp_path
):
    import api.profiles as profiles
    import hermes_cli.env_loader as env_loader

    p1 = tmp_path / "p1"
    p2 = tmp_path / "p2"
    p1.mkdir()
    p2.mkdir()
    (p1 / ".op.env").write_text("OP_SERVICE_ACCOUNT_TOKEN=token-one\n", encoding="utf-8")
    (p2 / ".op.env").write_text("OP_SERVICE_ACCOUNT_TOKEN=token-two\n", encoding="utf-8")
    snapshots = {
        str(p1.resolve()): {"DEEPSEEK_API_KEY": "vault-secret"},
        str(p2.resolve()): {},
    }
    calls = []

    def fake_load_hermes_dotenv(*, hermes_home, project_env=None):
        home_path = Path(hermes_home).resolve()
        home = str(home_path)
        calls.append(home)
        if not os.environ.get("OP_SERVICE_ACCOUNT_TOKEN"):
            token = (home_path / ".op.env").read_text().split("=", 1)[1].strip()
            os.environ["OP_SERVICE_ACCOUNT_TOKEN"] = token
        os.environ.update(snapshots[home])
        return []

    monkeypatch.setattr(env_loader, "load_hermes_dotenv", fake_load_hermes_dotenv)
    monkeypatch.setattr(env_loader, "_apply_managed_env", lambda: None)
    monkeypatch.setattr(
        env_loader,
        "get_secret_source_values",
        lambda home: dict(snapshots[str(Path(home).resolve())]),
    )
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("OP_SERVICE_ACCOUNT_TOKEN", raising=False)
    monkeypatch.setattr(profiles, "_loaded_profile_env_keys", set())

    profiles._reload_dotenv(p1)
    assert calls == [str(p1.resolve())]
    assert os.environ.get("DEEPSEEK_API_KEY") == "vault-secret"
    assert os.environ.get("OP_SERVICE_ACCOUNT_TOKEN") == "token-one"

    profiles._reload_dotenv(p2)
    assert calls == [str(p1.resolve()), str(p2.resolve())]
    assert os.environ.get("DEEPSEEK_API_KEY") is None
    assert os.environ.get("OP_SERVICE_ACCOUNT_TOKEN") == "token-two"


def test_profile_runtime_env_cold_loads_external_secrets_without_process_leak(
    monkeypatch, tmp_path
):
    import api.profiles as profiles
    import hermes_cli.env_loader as env_loader

    profile = tmp_path / "profile"
    profile.mkdir()
    (profile / ".env").write_text(
        "export PROFILE_ONLY_SECRET=profile-secret\n",
        encoding="utf-8",
    )
    snapshots = {}
    observed_bootstrap_tokens = []

    def fake_load_hermes_dotenv(*, hermes_home, project_env=None):
        observed_bootstrap_tokens.append(os.environ.get("OP_SERVICE_ACCOUNT_TOKEN"))
        home = str(Path(hermes_home).resolve())
        snapshots[home] = {
            "DEEPSEEK_API_KEY": "vault-secret",
            "HERMES_WEBUI_ISOLATED_PROFILE": "0",
        }
        os.environ["COLD_LOAD_LEAK"] = "must-be-restored-away"
        return []

    monkeypatch.setattr(env_loader, "load_hermes_dotenv", fake_load_hermes_dotenv)
    monkeypatch.setattr(
        env_loader,
        "get_secret_source_values",
        lambda home: dict(snapshots.get(str(Path(home).resolve()), {})),
    )
    monkeypatch.setattr(
        profiles,
        "_external_secret_homes_initialized",
        set(),
    )
    monkeypatch.setattr(
        profiles,
        "_managed_runtime_env",
        lambda: {"DEEPSEEK_API_KEY": "managed-secret"},
    )
    monkeypatch.delenv("COLD_LOAD_LEAK", raising=False)
    monkeypatch.setenv("OP_SERVICE_ACCOUNT_TOKEN", "profile-one-bootstrap")
    monkeypatch.setattr(
        profiles,
        "_loaded_profile_env_keys",
        {"OP_SERVICE_ACCOUNT_TOKEN"},
    )

    runtime_env = profiles.get_profile_runtime_env(profile)
    assert observed_bootstrap_tokens == [None]
    assert runtime_env["PROFILE_ONLY_SECRET"] == "profile-secret"
    assert runtime_env["DEEPSEEK_API_KEY"] == "managed-secret"
    assert "HERMES_WEBUI_ISOLATED_PROFILE" not in runtime_env
    assert "COLD_LOAD_LEAK" not in os.environ


def test_profile_switch_replaces_overlapping_keys(monkeypatch, tmp_path):
    base = tmp_path / ".hermes"
    (base / "profiles" / "p1").mkdir(parents=True)
    (base / "profiles" / "p2").mkdir(parents=True)
    (base / "profiles" / "p1" / ".env").write_text(
        "OPENAI_API_KEY=secret-from-p1\nONLY_P1=one\n",
        encoding="utf-8",
    )
    (base / "profiles" / "p2" / ".env").write_text(
        "OPENAI_API_KEY=secret-from-p2\nONLY_P2=two\n",
        encoding="utf-8",
    )

    monkeypatch.setenv("HERMES_BASE_HOME", str(base))
    monkeypatch.delenv("HERMES_HOME", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ONLY_P1", raising=False)
    monkeypatch.delenv("ONLY_P2", raising=False)

    # Point the module's cached base-home at our temp base via monkeypatch
    # (auto-restored at teardown) instead of deleting + re-importing api.profiles.
    # The delitem+import_module approach swapped the module object and poisoned
    # dependent modules' cached references, breaking later tests under sharding.
    import api.profiles as profiles
    monkeypatch.setattr(profiles, "_DEFAULT_HERMES_HOME", base)

    profiles.init_profile_state()
    profiles.switch_profile("p1")
    assert os.environ.get("OPENAI_API_KEY") == "secret-from-p1"
    assert os.environ.get("ONLY_P1") == "one"

    profiles.switch_profile("p2")
    assert os.environ.get("OPENAI_API_KEY") == "secret-from-p2"
    assert os.environ.get("ONLY_P1") is None
    assert os.environ.get("ONLY_P2") == "two"
