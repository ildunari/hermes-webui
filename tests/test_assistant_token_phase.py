"""Behavioral coverage for additive assistant token phase metadata."""
from __future__ import annotations

import io
from pathlib import Path
from types import SimpleNamespace

import api.models as models
import api.routes as routes
from api.assistant_phase import assistant_token_payload, normalize_assistant_prose_phase
from api.models import Session, _append_journaled_partial_output
from api.run_journal import RunJournalWriter, read_run_events


def test_token_payload_is_additive_and_unknown_phases_fail_unphased():
    assert assistant_token_payload("legacy") == {"text": "legacy"}
    assert assistant_token_payload("work", "commentary") == {
        "text": "work",
        "phase": "commentary",
    }
    assert assistant_token_payload("answer", "final_answer") == {
        "text": "answer",
        "phase": "final_answer",
    }
    assert assistant_token_payload("unsafe", "definitely-final") == {"text": "unsafe"}
    assert normalize_assistant_prose_phase(None) is None


def test_gateway_accepts_only_explicit_supported_runs_event_phase():
    from api.gateway_chat import _gateway_assistant_phase

    assert _gateway_assistant_phase({"phase": "commentary", "provider": "anything"}) == "commentary"
    assert _gateway_assistant_phase({"phase": "final_answer"}) == "final_answer"
    assert _gateway_assistant_phase({"provider_phase": "final_answer"}) is None
    assert _gateway_assistant_phase({"phase": "unknown"}) is None


def test_browser_recovery_state_carries_phase_metadata_additively():
    root = Path(__file__).resolve().parents[1]
    messages_js = (root / "static" / "messages.js").read_text()
    ui_js = (root / "static" / "ui.js").read_text()
    sessions_js = (root / "static" / "sessions.js").read_text()
    assert "if(tokenPhase) assistantProsePhases.push({text:tokenText,phase:tokenPhase});" in messages_js
    assert "lastAssistantPhases:assistantProsePhases.map(part=>({...part}))" not in messages_js
    assert "inflight.lastAssistantPhases=assistantProsePhases.map(part=>({...part}));" in messages_js
    assert "lastAssistantPhases:Array.isArray(state.lastAssistantPhases)?state.lastAssistantPhases:[]" in ui_js
    assert "assistant_prose_phases" in sessions_js


def test_run_journal_and_sse_replay_preserve_phase(tmp_path, monkeypatch):
    writer = RunJournalWriter("session_1", "run_1", session_dir=tmp_path)
    writer.append_sse_event("token", assistant_token_payload("draft", "provisional"))
    writer.append_sse_event("token", assistant_token_payload(" answer", "final_answer"))
    journal = read_run_events("session_1", "run_1", session_dir=tmp_path)
    assert [event["payload"]["phase"] for event in journal["events"]] == [
        "provisional",
        "final_answer",
    ]

    handler = SimpleNamespace(wfile=io.BytesIO())
    monkeypatch.setattr(
        routes,
        "find_run_summary",
        lambda stream_id: {"session_id": "session_1", "run_id": stream_id, "terminal": True},
    )
    monkeypatch.setattr(routes, "read_run_events", lambda *args, **kwargs: journal)
    assert routes._replay_run_journal(handler, "run_1", 0) is True
    frames = handler.wfile.getvalue().decode("utf-8")
    assert 'data: {"text": "draft", "phase": "provisional"}' in frames
    assert 'data: {"text": " answer", "phase": "final_answer"}' in frames


def test_live_snapshot_and_crash_recovery_preserve_valid_phases(tmp_path, monkeypatch):
    session_dir = tmp_path / "sessions"
    session_dir.mkdir()
    monkeypatch.setattr(models, "SESSION_DIR", session_dir)
    monkeypatch.setattr(models, "SESSION_INDEX_FILE", session_dir / "_index.json")
    models.SESSIONS.clear()

    session = Session(session_id="phase_recovery", title="phase recovery", messages=[])
    session.pending_user_message = "prompt"
    session.pending_started_at = 100
    session.save()

    writer = RunJournalWriter(session.session_id, "run_phase", session_dir=session_dir)
    writer.append_sse_event("token", {"text": "working", "phase": "commentary"})
    writer.append_sse_event("token", {"text": " done", "phase": "final_answer"})
    writer.append_sse_event("token", {"text": " legacy", "phase": "unknown"})

    journal_events = read_run_events(
        session.session_id, "run_phase", session_dir=session_dir
    )
    assert _append_journaled_partial_output(session, "run_phase") is True
    recovered = next(m for m in session.messages if m.get("_recovered_from_run_journal"))
    assert recovered["content"] == "working done legacy"
    assert recovered["_assistant_prose_phases"] == [
        {"text": "working", "phase": "commentary"},
        {"text": " done", "phase": "final_answer"},
    ]

    monkeypatch.setattr(routes, "find_run_summary", lambda _stream_id: {
        "session_id": session.session_id,
        "run_id": "run_phase",
        "last_seq": 3,
        "last_event_id": "run_phase:3",
    })
    monkeypatch.setattr(
        routes,
        "read_run_events",
        lambda *_args, **_kwargs: journal_events,
    )
    snapshot = routes._run_journal_live_snapshot("run_phase")
    assert snapshot["last_assistant_text"] == "working done legacy"
    assert snapshot["assistant_prose_phases"] == [
        {"text": "working", "phase": "commentary"},
        {"text": " done", "phase": "final_answer"},
    ]
