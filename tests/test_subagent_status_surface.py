from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from api.run_journal import delete_run_journal
from api.subagents import (
    normalize_subagent_event,
    note_subagent_cursor,
    read_subagent_snapshot,
    reduce_subagent_snapshot,
    upsert_subagent_event,
)


def test_normalizer_allowlists_and_bounds_sensitive_fields():
    record = normalize_subagent_event(
        "subagent.complete",
        {
            "subagent_id": "sa-1",
            "goal": "g" * 3000,
            "status": "error",
            "model": "m" * 500,
            "tool_name": "read_file",
            "tool_count": 4,
            "input_tokens": 12,
            "output_tokens": 3,
            "summary": "must not escape",
            "output_tail": [{"content": "secret"}],
            "files_read": ["/private/file"],
            "args": {"token": "secret"},
            "reasoning": "private chain",
            "preview": "bounded failure",
        },
        parent_session_id="session-1",
        parent_run_id="run-1",
        sequence=7,
        now=10.0,
    )

    assert record is not None
    assert record["lifecycle"] == "failed"
    assert record["raw_lifecycle"] == "error"
    assert len(record["prompt"]) == 2048
    assert len(record["model"]) == 200
    assert record["error"] == "bounded failure"
    assert record["usage"] == {"input_tokens": 12, "output_tokens": 3}
    assert {"summary", "output_tail", "files_read", "args", "reasoning"}.isdisjoint(record)


def test_lifecycle_aliases_and_unknown_future_state_are_honest():
    timeout = normalize_subagent_event(
        "subagent_complete",
        {"subagent_id": "sa-1", "status": "timeout"},
        parent_session_id="s",
        parent_run_id="r",
        sequence=1,
        now=1,
    )
    future = normalize_subagent_event(
        "subagent.progress",
        {"subagent_id": "sa-2", "status": "teleporting"},
        parent_session_id="s",
        parent_run_id="r",
        sequence=1,
        now=1,
    )

    assert timeout and timeout["lifecycle"] == "timed_out"
    assert future and future["lifecycle"] == "unknown"
    assert future["raw_lifecycle"] == "teleporting"

    nested = normalize_subagent_event(
        "subagent.start",
        {"payload": {"subagent_id": "sa-3", "goal": "nested gateway child"}},
        parent_session_id="s",
        parent_run_id="r",
        sequence=1,
        now=1,
    )
    assert nested and nested["prompt"] == "nested gateway child"


def test_agent_shaped_upsert_preserves_authoritative_compact_metadata(tmp_path):
    record = upsert_subagent_event(
        "subagent.upsert",
        {
            "event": "subagent.upsert",
            "subagent": {
                "subagent_id": "sa-rich",
                "lifecycle": "running",
                "prompt": "Inspect the integration seam",
                "model": "claude-opus-5",
                "provider": "anthropic",
                "reasoning_effort": "high",
                "started_at": 10.5,
                "updated_at": 12.0,
                "sequence": 7,
            },
        },
        parent_session_id="real-session",
        parent_run_id="real-run",
        session_dir=tmp_path,
        now=99,
    )

    assert record is not None
    assert record["parent_session_id"] == "real-session"
    assert record["parent_run_id"] == "real-run"
    assert record["provider"] == "anthropic"
    assert record["reasoning_effort"] == "high"
    assert record["started_at"] == 10.5
    assert record["updated_at"] == 12.0
    assert record["sequence"] == 7


def test_snapshot_reducer_preserves_order_and_terminal_monotonicity():
    snapshot = None
    for task_index, child_id in ((1, "second"), (0, "first")):
        row = normalize_subagent_event(
            "subagent.start",
            {"subagent_id": child_id, "goal": child_id, "task_index": task_index},
            parent_session_id="session",
            parent_run_id="run",
            sequence=1,
            now=1 + task_index,
        )
        snapshot, accepted = reduce_subagent_snapshot(snapshot, row)
        assert accepted
    assert [row["subagent_id"] for row in snapshot["children"]] == ["first", "second"]

    complete = normalize_subagent_event(
        "subagent.complete",
        {"subagent_id": "first", "status": "success", "task_index": 0},
        parent_session_id="session",
        parent_run_id="run",
        sequence=2,
        now=3,
    )
    snapshot, accepted = reduce_subagent_snapshot(snapshot, complete)
    assert accepted
    stale_running = normalize_subagent_event(
        "subagent.progress",
        {"subagent_id": "first", "status": "running", "task_index": 0},
        parent_session_id="session",
        parent_run_id="run",
        sequence=3,
        now=4,
    )
    unchanged, accepted = reduce_subagent_snapshot(snapshot, stale_running)
    assert not accepted
    assert unchanged["children"][0]["lifecycle"] == "completed"


def test_persisted_snapshot_cursor_stale_sequence_and_delete_cleanup(tmp_path):
    start = upsert_subagent_event(
        "subagent.start",
        {"subagent_id": "sa", "goal": "inspect", "sequence": 4, "task_index": 0},
        parent_session_id="session",
        parent_run_id="run",
        session_dir=tmp_path,
        now=1,
    )
    assert start and start["sequence"] == 4
    assert upsert_subagent_event(
        "subagent.tool",
        {"subagent_id": "sa", "sequence": 3, "tool_name": "read_file"},
        parent_session_id="session",
        parent_run_id="run",
        session_dir=tmp_path,
        now=2,
    ) is None
    tool = upsert_subagent_event(
        "subagent.tool",
        {"subagent_id": "sa", "tool_name": "read_file", "tool_count": 1},
        parent_session_id="session",
        parent_run_id="run",
        session_dir=tmp_path,
        now=2,
    )
    assert tool and tool["sequence"] == 5
    note_subagent_cursor("session", "run:9", session_dir=tmp_path)

    snapshot = read_subagent_snapshot("session", session_dir=tmp_path)
    assert snapshot["cursor"] == "run:9"
    assert snapshot["children"][0]["prompt"] == "inspect"
    assert snapshot["children"][0]["current_tool"] == "read_file"
    assert delete_run_journal("session", session_dir=tmp_path)
    assert read_subagent_snapshot("session", session_dir=tmp_path)["children"] == []


def test_snapshot_retention_is_bounded(monkeypatch):
    import api.subagents as subagents

    monkeypatch.setattr(subagents, "SUBAGENT_MAX_GROUPS", 2)
    monkeypatch.setattr(subagents, "SUBAGENT_MAX_CHILDREN", 3)
    snapshot = None
    for index in range(5):
        row = normalize_subagent_event(
            "subagent.start",
            {"subagent_id": f"sa-{index}", "delegation_group_id": f"g-{index // 2}", "task_index": index},
            parent_session_id="session",
            parent_run_id=f"run-{index // 2}",
            sequence=1,
            now=index,
        )
        snapshot, _ = reduce_subagent_snapshot(snapshot, row)
    assert snapshot["group_order"] == ["g-1", "g-2"]
    assert len(snapshot["children"]) == 3
    assert [row["subagent_id"] for row in snapshot["children"]] == ["sa-2", "sa-3", "sa-4"]


def test_gateway_adapter_stamps_parent_and_emits_only_upsert(tmp_path, monkeypatch):
    import api.gateway_chat as gateway_chat

    emitted = []
    monkeypatch.setattr(
        gateway_chat,
        "upsert_subagent_event",
        lambda name, payload, **authority: {
            "subagent_id": payload["subagent_id"],
            "parent_session_id": authority["parent_session_id"],
            "parent_run_id": authority["parent_run_id"],
        },
    )
    consumed = gateway_chat._relay_gateway_subagent_event(
        "subagent.start",
        {"subagent_id": "sa", "parent_session_id": "forged", "args": {"secret": True}},
        session_id="real-session",
        stream_id="real-run",
        put_event=lambda event, data: emitted.append((event, data)),
    )
    assert consumed
    assert emitted == [("subagent.upsert", {
        "subagent_id": "sa",
        "parent_session_id": "real-session",
        "parent_run_id": "real-run",
    })]
    assert gateway_chat._relay_gateway_subagent_event(
        "message.delta", {}, session_id="s", stream_id="r", put_event=lambda *_: None
    ) is False


class _FakeHandler:
    def __init__(self):
        self.status = None
        self.headers = {}
        self.wfile = io.BytesIO()
        self.command = "GET"
        self.path = "/"
        self.client_address = ("127.0.0.1", 12345)

    def send_response(self, status):
        self.status = status

    def send_header(self, key, value):
        self.headers[key] = value

    def end_headers(self):
        pass


def test_snapshot_route_is_profile_scoped_and_fails_closed(monkeypatch):
    import api.routes as routes

    captured = {}
    monkeypatch.setattr(routes, "_handle_extension_sidecar_proxy", lambda *_a, **_k: False)
    monkeypatch.setattr(routes, "j", lambda _h, body, status=200, **_k: captured.update(body=body, status=status) or True)
    monkeypatch.setattr(routes, "get_session", lambda sid, metadata_only=False: SimpleNamespace(session_id=sid, profile="other"))
    monkeypatch.setattr(routes, "_get_active_profile_name", lambda: "default")
    monkeypatch.setattr(routes, "read_subagent_snapshot", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("must not read foreign snapshot")))

    assert routes._session_subagents_path_session_id("/api/sessions/session-1/subagents") == "session-1"
    routes.handle_get(_FakeHandler(), urlparse("/api/sessions/session-1/subagents"))
    assert captured == {"body": {"error": "Session not found"}, "status": 404}


def test_snapshot_route_returns_contract_for_visible_parent(monkeypatch):
    import api.routes as routes

    captured = {}
    expected = {"version": 1, "parent_session_id": "session-1", "cursor": None, "children": []}
    monkeypatch.setattr(routes, "_handle_extension_sidecar_proxy", lambda *_a, **_k: False)
    monkeypatch.setattr(routes, "j", lambda _h, body, status=200, **_k: captured.update(body=body, status=status) or True)
    monkeypatch.setattr(routes, "get_session", lambda sid, metadata_only=False: SimpleNamespace(session_id=sid, profile="default"))
    monkeypatch.setattr(routes, "_get_active_profile_name", lambda: "default")
    monkeypatch.setattr(routes, "read_subagent_snapshot", lambda sid: expected)

    routes.handle_get(_FakeHandler(), urlparse("/api/sessions/session-1/subagents"))
    assert captured == {"body": expected, "status": 200}


def test_direct_streaming_normalizes_subagents_before_generic_tool_branch():
    source = Path("api/streaming.py").read_text(encoding="utf-8")
    callback = source[source.index("            def on_tool("):source.index("            def on_tool_start(")]
    assert callback.index("_put_subagent_event(") < callback.index("if event_type in ('reasoning.available', '_thinking')")
    assert "put('subagent.upsert', normalized)" in source
