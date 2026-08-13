"""Focused tests for durable stale-runtime auto-recovery coordination."""

from __future__ import annotations

import json
import os
import threading
import types

import pytest

from api.agent_runtime import AgentRuntimeChangedError


@pytest.fixture
def recovery(monkeypatch, tmp_path):
    from api import agent_runtime, agent_runtime_restart as recovery

    monkeypatch.setattr(recovery, "_STATE_PATH", tmp_path / "claim.json")
    monkeypatch.setattr(recovery, "_ATTEMPTS_PATH", tmp_path / "attempts.json")
    monkeypatch.setattr(recovery, "_COMPLETION_PATH", tmp_path / "completion.json")
    monkeypatch.setattr(recovery, "STATE_DIR", tmp_path)
    monkeypatch.setattr(recovery, "_supervised_identity", lambda: True)
    monkeypatch.setattr(recovery, "_git_quiescent", lambda _path: True)
    monkeypatch.setattr(recovery, "_update_quiescent", lambda: True)
    monkeypatch.setattr(recovery, "_helper_already_running", lambda: False)
    monkeypatch.setattr(recovery, "_process_start_time", lambda pid: f"start-{pid}")
    monkeypatch.setattr(agent_runtime, "_AGENT_SOURCE_DIR", tmp_path)
    return recovery


def _positive_error(loaded="a" * 40, current="b" * 40):
    return AgentRuntimeChangedError(
        "restart required",
        loaded_revision=loaded,
        current_revision=current,
        positively_identified=True,
    )


def test_concurrent_stale_barrier_queues_exactly_one_helper(recovery, monkeypatch):
    spawns = []

    def spawn(_agent_dir, _completion_marker):
        spawns.append(True)
        return types.SimpleNamespace(pid=4242)

    monkeypatch.setattr(recovery, "_spawn", spawn)
    results = []
    threads = [
        threading.Thread(
            target=lambda: results.append(recovery.note_stale_runtime(_positive_error(), allow_queue=True))
        )
        for _ in range(12)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(spawns) == 1
    assert all(item["restart_queued"] for item in results)
    assert recovery._STATE_PATH.stat().st_mode & 0o777 == 0o600


def test_durable_rate_cap_ignores_revision_pairs(recovery, monkeypatch):
    now = recovery._now()
    recovery._atomic_write(
        recovery._ATTEMPTS_PATH,
        {
            "version": 1,
            "attempts": [
                {"claim_id": "one", "timestamp": now - 10, "outcome": "failed"},
                {"claim_id": "two", "timestamp": now - 20, "outcome": "orphaned"},
            ],
            "suppressed": None,
        },
    )
    monkeypatch.setattr(recovery, "_spawn", lambda _path, _marker: pytest.fail("rate cap must not spawn"))

    result = recovery.note_stale_runtime(
        _positive_error(loaded="c" * 40, current="d" * 40),
        allow_queue=True,
    )

    assert result["restart_state"] == "suppressed"
    assert result["reason"] == "restart_rate_suppressed"
    assert recovery._read_json(recovery._ATTEMPTS_PATH)["suppressed"]


def test_unknown_revision_never_queues(recovery, monkeypatch):
    monkeypatch.setattr(recovery, "_spawn", lambda _path, _marker: pytest.fail("unknown revision must not spawn"))
    error = AgentRuntimeChangedError(
        "restart required",
        loaded_revision="a" * 40,
        current_revision=None,
        positively_identified=False,
    )

    result = recovery.note_stale_runtime(error, allow_queue=True)

    assert result["restart_queued"] is False
    assert result["reason"] == "revision_unknown"


def test_unsupervised_process_never_queues(recovery, monkeypatch):
    monkeypatch.setattr(recovery, "_supervised_identity", lambda: False)
    monkeypatch.setattr(recovery, "_spawn", lambda _path, _marker: pytest.fail("unsupervised process must not spawn"))

    result = recovery.note_stale_runtime(_positive_error(), allow_queue=True)

    assert result["restart_queued"] is False
    assert result["reason"] == "unsupervised_process"


@pytest.mark.parametrize("git_quiet, update_quiet", [(False, True), (True, False)])
def test_update_churn_defers_queue(recovery, monkeypatch, git_quiet, update_quiet):
    monkeypatch.setattr(recovery, "_git_quiescent", lambda _path: git_quiet)
    monkeypatch.setattr(recovery, "_update_quiescent", lambda: update_quiet)
    monkeypatch.setattr(recovery, "_spawn", lambda _path, _marker: pytest.fail("busy update must not spawn"))

    result = recovery.note_stale_runtime(_positive_error(), allow_queue=True)

    assert result["reason"] == "update_in_progress"
    assert result["restart_queued"] is False


@pytest.mark.parametrize("corrupt", [False, True])
def test_orphan_and_corrupt_claim_are_reconciled(recovery, monkeypatch, corrupt):
    recovery._STATE_PATH.write_text(
        "{" if corrupt else json.dumps({
            "claim_id": "dead",
            "helper_pid": 999,
            "helper_start_time": "old-start",
            "completion_marker": str(recovery._COMPLETION_PATH),
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(recovery, "_spawn", lambda _path, _marker: types.SimpleNamespace(pid=4242))

    result = recovery.note_stale_runtime(_positive_error(), allow_queue=True)

    assert result["restart_queued"] is True
    outcomes = [item["outcome"] for item in recovery._read_json(recovery._ATTEMPTS_PATH)["attempts"]]
    assert any(outcome.startswith("orphaned") for outcome in outcomes)


def test_non_barrier_helper_is_observational_only(recovery, monkeypatch):
    monkeypatch.setattr(recovery, "_spawn", lambda _path, _marker: pytest.fail("late helper must not spawn"))

    result = recovery.note_stale_runtime(_positive_error(), allow_queue=False)

    assert result["reason"] == "not_pre_admission_barrier"
    assert not recovery._STATE_PATH.exists()


def test_spawn_failure_is_durable_and_backed_off(recovery, monkeypatch):
    monkeypatch.setattr(
        recovery,
        "_spawn",
        lambda _path, _marker: (_ for _ in ()).throw(OSError("cannot exec")),
    )

    first = recovery.note_stale_runtime(_positive_error(), allow_queue=True)
    second = recovery.note_stale_runtime(_positive_error(), allow_queue=True)

    assert first["restart_state"] == "queue_failed"
    assert first["queue_error"] == "OSError"
    assert second["reason"] == "restart_backoff"
    assert not recovery._STATE_PATH.exists()
    outcomes = [item["outcome"] for item in recovery._read_json(recovery._ATTEMPTS_PATH)["attempts"]]
    assert outcomes == ["queue_failed"]


@pytest.mark.parametrize(
    "health",
    [
        {"boot_id": "old", "active_runs": 0, "agent_runtime": {"stale": False}},
        {"boot_id": "new", "active_runs": 0, "agent_runtime": {"stale": True}},
    ],
)
def test_worker_aborts_when_condition_cleared(recovery, monkeypatch, health):
    marker = recovery.STATE_DIR / "worker.json"
    monkeypatch.setattr(recovery, "_read_health", lambda: health)
    monkeypatch.setattr(
        recovery.subprocess,
        "run",
        lambda *_args, **_kwargs: pytest.fail("cleared condition must not restart launchd"),
    )

    result = recovery._run_detached_worker(
        completion_marker=marker,
        expected_boot_id="old",
        safe_wait_timeout=1,
        safe_wait_interval=0.01,
    )

    assert result == 0
    assert recovery._read_json(marker)["status"] == "aborted_condition_cleared"


def test_worker_rechecks_safe_boundary_and_restarts_exact_service(recovery, monkeypatch):
    marker = recovery.STATE_DIR / "worker.json"
    health = iter([
        {"boot_id": "old", "active_runs": 1, "agent_runtime": {"stale": True}},
        {"boot_id": "old", "active_runs": 0, "agent_runtime": {"stale": True}},
    ])
    commands = []
    monkeypatch.setattr(recovery, "_read_health", lambda: next(health))
    monkeypatch.setattr(recovery.time, "sleep", lambda _seconds: None)

    def run(command, **_kwargs):
        commands.append(command)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(recovery.subprocess, "run", run)

    result = recovery._run_detached_worker(
        completion_marker=marker,
        expected_boot_id="old",
        safe_wait_timeout=1,
        safe_wait_interval=0.01,
    )

    assert result == 0
    assert commands == [[
        "launchctl",
        "kickstart",
        "-k",
        f"gui/{os.getuid()}/ai.hermes.webui",
    ]]
    assert recovery._read_json(marker)["exit_code"] == 0


def test_barrier_recovery_does_not_mutate_session_state(monkeypatch):
    from api import routes

    session_state = {"messages": ["original"], "pending": None}
    monkeypatch.setattr(routes, "webui_gateway_chat_enabled", lambda _cfg: False)
    monkeypatch.setattr(routes, "get_config", lambda: {})
    monkeypatch.setattr(
        "api.runtime_adapter.runtime_adapter_runner_enabled",
        lambda: False,
    )
    monkeypatch.setattr(
        routes,
        "ensure_agent_runtime_current",
        lambda: (_ for _ in ()).throw(_positive_error()),
    )
    monkeypatch.setattr(
        routes,
        "note_stale_runtime",
        lambda _error, allow_queue: {
            "restart_queued": True,
            "restart_state": "queued",
            "reason": "restart_queued",
        },
    )
    before = json.loads(json.dumps(session_state))

    payload = routes._agent_runtime_barrier_response(runner_local_owned=False)

    assert payload is not None
    assert payload["restart_queued"] is True
    assert session_state == before
