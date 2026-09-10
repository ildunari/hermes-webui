"""Hermes catalog parity: external secrets, discovery opt-outs and live additions."""
import os
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import api.config as config
import api.profiles as profiles
from tests.test_issue644 import _available_models_with_cfg


@pytest.fixture(autouse=True)
def isolated_catalog(monkeypatch):
    config.invalidate_models_cache()
    monkeypatch.setattr(config, "_LIVE_REBUILD_BUDGET_SECONDS", 0)
    monkeypatch.setattr(profiles, "_INITIAL_PROCESS_ENV", {})
    yield
    config.invalidate_models_cache()


def _install_secret_source(monkeypatch, values):
    module = types.ModuleType("hermes_cli.env_loader")
    module.hydrate_profile_secret_sources = lambda home: values.get(str(home), {})
    monkeypatch.setitem(sys.modules, "hermes_cli.env_loader", module)


@pytest.mark.parametrize("profile", ["default", "coding"])
def test_catalog_rebuild_reads_external_secrets_without_exporting_them(monkeypatch, tmp_path, profile):
    home = tmp_path / profile
    home.mkdir()
    (home / "config.yaml").write_text("secrets: {onepassword: {enabled: true}}\n")
    monkeypatch.setattr(profiles, "get_active_profile_name", lambda: profile)
    monkeypatch.setattr(profiles, "get_hermes_home_for_profile", lambda name: str(home))
    _install_secret_source(monkeypatch, {str(home): {"MODEL_API_KEY": "profile-only"}})
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    def build():
        assert "MODEL_API_KEY" not in os.environ
        return config._thread_local_env_value("MODEL_API_KEY")
    assert config._invoke_models_rebuild(build) == "profile-only"
    assert "MODEL_API_KEY" not in os.environ
    assert config._thread_local_env_value("MODEL_API_KEY") != "profile-only"


def test_catalog_external_secrets_are_isolated_and_restored_on_error(monkeypatch, tmp_path):
    homes = {name: tmp_path / name for name in ("a", "b")}
    for home in homes.values():
        home.mkdir()
        (home / "config.yaml").write_text("secrets: {onepassword: {enabled: true}}\n")
    monkeypatch.setattr(profiles, "get_hermes_home_for_profile", lambda name: str(homes[name]))
    _install_secret_source(monkeypatch, {str(home): {"MODEL_API_KEY": name} for name, home in homes.items()})
    monkeypatch.delenv("MODEL_API_KEY", raising=False)
    barrier = Barrier(2)
    def run(name):
        profiles.set_request_profile(name)
        def build():
            barrier.wait(timeout=5)
            assert "MODEL_API_KEY" not in os.environ
            assert config._thread_local_env_value("MODEL_API_KEY") == name
            raise RuntimeError("test teardown")
        try:
            with pytest.raises(RuntimeError, match="test teardown"):
                config._invoke_models_rebuild(build)
            assert config._thread_local_env_value("MODEL_API_KEY") not in {"a", "b"}
        finally:
            profiles.clear_request_profile()
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, homes))


@pytest.mark.parametrize("flag", [True, "true"])
def test_discovery_enabled_adds_live_models_despite_configured_list(monkeypatch, flag):
    monkeypatch.setattr(config, "_read_live_provider_model_ids", lambda pid: ["new-model", "saved-model"] if pid == "anthropic" else [])
    result = _available_models_with_cfg({"model": {"provider": "anthropic"}, "providers": {"anthropic": {"discover_models": flag, "models": ["saved-model"]}}})
    group = next(g for g in result["groups"] if g.get("provider_id") == "anthropic" or g["provider"] == "Anthropic")
    assert {"new-model", "saved-model"} <= {m["id"] for m in group["models"]}


@pytest.mark.parametrize("flag", [False, "false", "no", "0"])
def test_discovery_disabled_keeps_explicit_selection(monkeypatch, flag):
    def probe(pid):
        assert pid != "anthropic", "Explicit opt-out must not probe this provider"
        return []
    monkeypatch.setattr(config, "_read_live_provider_model_ids", probe)
    result = _available_models_with_cfg({"model": {"provider": "anthropic"}, "providers": {"anthropic": {"discover_models": flag, "models": ["saved-model"]}}})
    group = next(g for g in result["groups"] if g["provider"] == "Anthropic")
    assert [m["id"] for m in group["models"]] == ["saved-model"]


def test_discovery_outage_retains_configured_model(monkeypatch):
    monkeypatch.setattr(config, "_read_live_provider_model_ids", lambda pid: [])
    result = _available_models_with_cfg({"model": {"provider": "anthropic"}, "providers": {"anthropic": {"discover_models": True, "models": ["saved-model"]}}})
    group = next(g for g in result["groups"] if g["provider"] == "Anthropic")
    assert "saved-model" in {m["id"] for m in group["models"]}


def test_configured_endpoint_uses_its_own_key_and_merges_live_models(monkeypatch):
    from tests.test_live_models_ttl_cache import _install_provider_model_ids
    _install_provider_model_ids(monkeypatch, lambda pid: [])
    calls = []
    def fetch(key, url, **kwargs):
        calls.append((key, url, kwargs))
        return ["new-model", "saved-model"]
    monkeypatch.setattr(sys.modules["hermes_cli.models"], "fetch_api_models", fetch, raising=False)
    monkeypatch.setattr(config, "get_config", lambda: {
        "model": {"provider": "other", "api_key": "wrong-key"},
        "providers": {"example": {"base_url": "https://example.invalid/v1", "key_env": "EXAMPLE_KEY", "models": ["saved-model"], "extra_headers": {"X-Account": "${EXAMPLE_ACCOUNT}"}}},
    })
    config._set_thread_env(EXAMPLE_KEY="own-key", EXAMPLE_ACCOUNT="own-account")
    try:
        assert config._read_live_provider_model_ids("example") == ["new-model", "saved-model"]
        assert calls[0][0:2] == ("own-key", "https://example.invalid/v1")
        assert calls[0][2]["headers"] == {"X-Account": "own-account"}
    finally:
        config._clear_thread_env()


def test_live_endpoint_respects_custom_discovery_opt_out(monkeypatch):
    from urllib.parse import urlparse
    import api.routes as routes
    from tests.test_live_models_ttl_cache import _patch_live_models_basics
    _patch_live_models_basics(monkeypatch, routes)
    monkeypatch.setattr(config, "get_config", lambda: {"custom_providers": [{"name": "example", "base_url": "https://example.invalid/v1", "discover_models": False, "models": ["saved-model"]}]})
    monkeypatch.setattr(config, "_read_live_provider_model_ids", lambda pid: pytest.fail("opt-out probed"))
    result = routes._handle_live_models(object(), urlparse("/api/models/live?provider=custom:example"))
    assert [m["id"] for m in result["models"]] == ["saved-model"]


def test_root_launcher_credentials_survive_external_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "default")
    monkeypatch.setattr(profiles, "get_hermes_home_for_profile", lambda name: tmp_path)
    monkeypatch.setattr(profiles, "_INITIAL_PROCESS_ENV", {"MODEL_API_KEY": "launcher-key"})
    _install_secret_source(monkeypatch, {})
    assert config._invoke_models_rebuild(lambda: config._thread_local_env_value("MODEL_API_KEY")) == "launcher-key"


def test_named_scope_masks_other_profiles_native_secret(monkeypatch, tmp_path):
    from agent.secret_scope import get_secret
    monkeypatch.setattr(profiles, "get_active_profile_name", lambda: "coding")
    monkeypatch.setattr(profiles, "get_hermes_home_for_profile", lambda name: tmp_path)
    monkeypatch.setattr(profiles, "_profile_secret_env_names", lambda home: {"MODEL_API_KEY"})
    monkeypatch.setenv("MODEL_API_KEY", "another-profile")
    _install_secret_source(monkeypatch, {})
    assert config._invoke_models_rebuild(lambda: get_secret("MODEL_API_KEY")) == ""


@pytest.mark.parametrize("discover", [True, False])
def test_provider_settings_follows_same_discovery_policy(monkeypatch, discover):
    import api.providers as providers
    from tests.test_plugin_model_providers import _install_fake_hermes_cli
    _install_fake_hermes_cli(monkeypatch, authenticated=False)
    monkeypatch.setattr(providers, "get_config", lambda: {"providers": {"anthropic": {"discover_models": discover, "models": ["saved-model"]}}})
    monkeypatch.setattr(providers, "_provider_has_key", lambda pid: pid == "anthropic")
    monkeypatch.setattr(providers, "_get_cached_providers", lambda key: None)
    monkeypatch.setattr(providers, "_store_cached_providers", lambda key, payload: payload)
    def live(pid):
        if pid == "anthropic":
            assert discover, "Disabled provider must not be probed"
            return ["new-model", "saved-model"]
        return []
    monkeypatch.setattr(providers, "_read_live_provider_model_ids", live)
    result = providers.get_providers()
    entry = next(p for p in result["providers"] if p["id"] == "anthropic")
    ids = [m["id"] for m in entry["models"]]
    assert ids == (["new-model", "saved-model"] if discover else ["saved-model"])


def test_provider_settings_collapses_hermes_aliases(monkeypatch):
    import api.providers as providers
    from tests.test_plugin_model_providers import _install_fake_hermes_cli
    _install_fake_hermes_cli(monkeypatch, authenticated=False)
    monkeypatch.setattr(providers, "get_config", lambda: {"providers": {"google": {"models": ["saved-model"], "discover_models": False}}})
    monkeypatch.setattr(providers, "_get_cached_providers", lambda key: None)
    monkeypatch.setattr(providers, "_store_cached_providers", lambda key, payload: payload)
    monkeypatch.setattr(providers, "_provider_has_key", lambda pid: False)
    monkeypatch.setattr(providers, "_read_live_provider_model_ids", lambda pid: [])
    ids = [p["id"] for p in providers.get_providers()["providers"]]
    assert ids.count("gemini") == 1
    assert "google" not in ids


def test_canonical_provider_configuration_wins_over_alias():
    cfg = {"providers": {"google": {"models": ["alias-model"]}, "gemini": {"models": ["canonical-model"], "discover_models": False}}}
    assert config._model_discovery_config("gemini", cfg) == cfg["providers"]["gemini"]


def test_manual_refresh_is_one_shot_and_profile_scoped(monkeypatch):
    from tests.test_live_models_ttl_cache import _install_provider_model_ids
    _install_provider_model_ids(monkeypatch, lambda pid: [])
    calls = []
    active = ["profile-a"]
    monkeypatch.setattr(config, "_credential_pool_profile_tag", lambda: active[0])
    monkeypatch.setattr(config, "get_config", lambda: {})
    def cached(pid, *, force_refresh):
        calls.append((active[0], force_refresh))
        return ["live-model"]
    monkeypatch.setattr(sys.modules["hermes_cli.models"], "cached_provider_model_ids", cached, raising=False)
    config.invalidate_provider_models_cache("openai")
    active[0] = "profile-b"
    config._read_live_provider_model_ids("openai")
    active[0] = "profile-a"
    config._read_live_provider_model_ids("openai")
    config._read_live_provider_model_ids("openai")
    assert calls == [("profile-b", False), ("profile-a", True), ("profile-a", False)]


def test_loading_another_profile_preserves_its_persisted_catalog(monkeypatch, tmp_path):
    root = tmp_path / "default.yaml"
    named = tmp_path / "coding.yaml"
    root.write_text("model: {provider: openai}\n")
    named.write_text("model: {provider: anthropic}\n")
    cache = tmp_path / "models_cache.coding.json"
    cache.write_text('{"groups": []}')
    old_cfg = dict(config.cfg)
    monkeypatch.setattr(config, "_cfg_path", root)
    monkeypatch.setattr(config, "_cfg_mtime", root.stat().st_mtime)
    monkeypatch.setattr(config, "_get_models_cache_path", lambda: cache)
    try:
        with config._cfg_lock:
            config._refresh_config_cache(named)
        assert cache.exists(), "Switching profiles must not delete the destination's valid catalog"
        with config._cfg_lock:
            config._refresh_config_cache(named)
        assert not cache.exists(), "Explicit reload of the same config still invalidates its catalog"
    finally:
        config.cfg.clear()
        config.cfg.update(old_cfg)


def test_native_discovery_does_not_wait_for_outer_catalog_rebuild_lock(monkeypatch):
    from tests.test_live_models_ttl_cache import _install_provider_model_ids
    _install_provider_model_ids(monkeypatch, lambda pid: ["live-model"])
    monkeypatch.setattr(config, "get_config", lambda: {})
    monkeypatch.setattr(config, "_credential_pool_profile_tag", lambda: "profile-a")
    with ThreadPoolExecutor(max_workers=1) as pool:
        with config._available_models_cache_lock:
            result = pool.submit(config._read_live_provider_model_ids, "openai")
            assert result.result(timeout=2) == ["live-model"]
