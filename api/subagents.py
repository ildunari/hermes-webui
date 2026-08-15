"""Safe, bounded parent-session projection of delegated child lifecycle.

The run journal remains the ordered event transport.  This module owns only a
compact snapshot used to hydrate clients before they attach to the existing
per-session event stream.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from api.run_journal import RUN_JOURNAL_DIR_NAME

SUBAGENT_SNAPSHOT_VERSION = 1
SUBAGENT_SNAPSHOT_FILE = "subagents.snapshot.json"
SUBAGENT_MAX_GROUPS = 8
SUBAGENT_MAX_CHILDREN = 64

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]+$")
_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_TERMINAL = {
    "completed", "failed", "interrupted", "cancelled", "timed_out", "stalled",
}
_LIFECYCLE_ALIASES = {
    "queued": "queued",
    "starting": "queued",
    "started": "running",
    "active": "running",
    "running": "running",
    "working": "running",
    "finalizing": "finalizing",
    "finalising": "finalizing",
    "complete": "completed",
    "completed": "completed",
    "success": "completed",
    "succeeded": "completed",
    "done": "completed",
    "error": "failed",
    "errored": "failed",
    "failure": "failed",
    "failed": "failed",
    "interrupt": "interrupted",
    "interrupted": "interrupted",
    "cancel": "cancelled",
    "canceled": "cancelled",
    "cancelled": "cancelled",
    "timeout": "timed_out",
    "timedout": "timed_out",
    "timed_out": "timed_out",
    "stalled": "stalled",
    "unknown": "unknown",
}
_EVENT_ALIASES = {
    "subagent_start": "subagent.start",
    "subagent.started": "subagent.start",
    "subagent_progress": "subagent.progress",
    "subagent_tool": "subagent.tool",
    "subagent.completed": "subagent.complete",
    "subagent_complete": "subagent.complete",
    "subagent.upsert": "subagent.progress",
    "subagent_upsert": "subagent.progress",
}


def _default_session_dir() -> Path:
    from api.models import SESSION_DIR

    return Path(SESSION_DIR)


def _safe_id(value: Any, field: str) -> str:
    cleaned = str(value or "").strip()
    if not cleaned or cleaned in {".", ".."} or not _SAFE_ID_RE.fullmatch(cleaned):
        raise ValueError(f"invalid {field}")
    return cleaned


def _snapshot_path(parent_session_id: str, session_dir: Path | None = None) -> Path:
    sid = _safe_id(parent_session_id, "parent_session_id")
    root = Path(session_dir) if session_dir is not None else _default_session_dir()
    return root / RUN_JOURNAL_DIR_NAME / sid / SUBAGENT_SNAPSHOT_FILE


def _lock_for(path: Path) -> threading.Lock:
    key = str(path)
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def _text(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned[:limit] if cleaned else None


def _integer(value: Any, *, minimum: int = 0, maximum: int = 2**63 - 1) -> int | None:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return min(maximum, max(minimum, number))


def _timestamp(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _raw_lifecycle(event_name: str, payload: dict[str, Any]) -> str:
    explicit = _text(payload.get("lifecycle") or payload.get("status") or payload.get("state"), 64)
    if explicit:
        return explicit.lower().replace("-", "_").replace(" ", "_")
    if event_name == "subagent.start":
        return "running"
    if event_name == "subagent.complete":
        return "completed"
    if event_name in {"subagent.tool", "subagent.progress"}:
        return "running"
    return "unknown"


def _flatten_subagent_payload(payload: Any) -> dict[str, Any]:
    """Merge supported envelopes, giving the Agent's safe record precedence."""
    raw = dict(payload) if isinstance(payload, dict) else {}
    nested_payload = raw.get("payload")
    if isinstance(nested_payload, dict):
        raw.update(nested_payload)
    nested_subagent = raw.get("subagent")
    if isinstance(nested_subagent, dict):
        raw.update(nested_subagent)
    return raw


def normalize_subagent_event(
    event_name: str,
    payload: Any,
    *,
    parent_session_id: str,
    parent_run_id: str,
    sequence: int,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return one allowlisted child upsert, or None for unsupported input."""
    name = _EVENT_ALIASES.get(str(event_name or "").strip(), str(event_name or "").strip())
    if name not in {"subagent.start", "subagent.progress", "subagent.tool", "subagent.complete"}:
        return None
    raw = _flatten_subagent_payload(payload)
    subagent_id = _text(raw.get("subagent_id") or raw.get("child_subagent_id"), 160)
    if not subagent_id:
        return None
    try:
        sid = _safe_id(parent_session_id, "parent_session_id")
        rid = _safe_id(parent_run_id, "parent_run_id")
    except ValueError:
        return None

    raw_state = _raw_lifecycle(name, raw)
    lifecycle = _LIFECYCLE_ALIASES.get(raw_state, "unknown")
    event_time = _timestamp(raw.get("updated_at") or raw.get("timestamp"))
    event_time = event_time if event_time is not None else float(now if now is not None else time.time())
    started = _timestamp(raw.get("started_at"))
    if started is None and name == "subagent.start":
        started = event_time
    completed = _timestamp(raw.get("completed_at"))
    if completed is None and lifecycle in _TERMINAL:
        completed = event_time

    prompt = _text(raw.get("prompt") or raw.get("goal"), 2048)
    if not prompt and name == "subagent.start":
        prompt = _text(raw.get("text") or raw.get("preview"), 2048)
    error = None
    if lifecycle in {"failed", "timed_out", "stalled", "interrupted", "cancelled"}:
        error = _text(raw.get("error") or raw.get("message") or raw.get("preview"), 1024)
    tool = _text(raw.get("current_tool") or raw.get("tool_name") or raw.get("tool"), 160)

    record: dict[str, Any] = {
        "version": SUBAGENT_SNAPSHOT_VERSION,
        "subagent_id": subagent_id,
        "parent_session_id": sid,
        "parent_run_id": rid,
        "delegation_group_id": _text(raw.get("delegation_group_id"), 160) or rid,
        "parent_subagent_id": _text(raw.get("parent_subagent_id") or raw.get("parent_id"), 160),
        "task_index": _integer(raw.get("task_index")),
        "task_count": _integer(raw.get("task_count"), minimum=1),
        "prompt": prompt,
        "short_label": _text(raw.get("short_label"), 160) or (_text(prompt, 160) if prompt else None),
        "lifecycle": lifecycle,
        "raw_lifecycle": raw_state,
        "model": _text(raw.get("model"), 200),
        "provider": _text(raw.get("provider"), 120),
        "reasoning_effort": _text(raw.get("reasoning_effort") or raw.get("effort"), 64),
        "started_at": started,
        "updated_at": event_time,
        "completed_at": completed,
        "current_tool": tool,
        "tool_count": _integer(raw.get("tool_count")),
        "usage": None,
        "error": error,
        "sequence": max(1, int(sequence)),
    }
    if lifecycle in _TERMINAL:
        usage: dict[str, Any] = {}
        for source, target in (
            ("input_tokens", "input_tokens"),
            ("output_tokens", "output_tokens"),
            ("reasoning_tokens", "reasoning_tokens"),
        ):
            value = _integer(raw.get(source))
            if value is not None:
                usage[target] = value
        try:
            cost = float(raw.get("cost_usd"))
            if math.isfinite(cost) and cost >= 0:
                usage["cost_usd"] = cost
        except (TypeError, ValueError, OverflowError):
            pass
        record["usage"] = usage or None
    return record


def _empty_snapshot(parent_session_id: str) -> dict[str, Any]:
    return {
        "version": SUBAGENT_SNAPSHOT_VERSION,
        "parent_session_id": parent_session_id,
        "cursor": None,
        "group_order": [],
        "children": [],
    }


def reduce_subagent_snapshot(snapshot: Any, incoming: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Pure reducer with stale-event and terminal-monotonicity protection."""
    sid = str(incoming.get("parent_session_id") or "")
    current = snapshot if isinstance(snapshot, dict) else _empty_snapshot(sid)
    if str(current.get("parent_session_id") or "") != sid:
        current = _empty_snapshot(sid)
    children = [dict(row) for row in current.get("children", []) if isinstance(row, dict)]
    child_id = str(incoming.get("subagent_id") or "")
    index = next((i for i, row in enumerate(children) if row.get("subagent_id") == child_id), None)
    if index is not None:
        previous = children[index]
        if str(previous.get("parent_run_id") or "") == str(incoming.get("parent_run_id") or ""):
            if int(incoming.get("sequence") or 0) <= int(previous.get("sequence") or 0):
                return dict(current), False
            if previous.get("lifecycle") in _TERMINAL and incoming.get("lifecycle") not in _TERMINAL:
                return dict(current), False
            merged = dict(previous)
            for key, value in incoming.items():
                if value is not None:
                    merged[key] = value
            children[index] = merged
        else:
            children[index] = dict(incoming)
    else:
        children.append(dict(incoming))

    groups = [str(g) for g in current.get("group_order", []) if str(g)]
    group = str(incoming.get("delegation_group_id") or incoming.get("parent_run_id") or "")
    if group and group not in groups:
        groups.append(group)
    if len(groups) > SUBAGENT_MAX_GROUPS:
        groups = groups[-SUBAGENT_MAX_GROUPS:]
    allowed_groups = set(groups)
    children = [row for row in children if str(row.get("delegation_group_id") or "") in allowed_groups]
    if len(children) > SUBAGENT_MAX_CHILDREN:
        children = children[-SUBAGENT_MAX_CHILDREN:]
    order = {group_id: i for i, group_id in enumerate(groups)}
    children.sort(key=lambda row: (
        order.get(str(row.get("delegation_group_id") or ""), len(order)),
        row.get("task_index") if isinstance(row.get("task_index"), int) else 2**31,
    ))
    result = dict(current)
    result.update({
        "version": SUBAGENT_SNAPSHOT_VERSION,
        "parent_session_id": sid,
        "group_order": groups,
        "children": children,
    })
    return result, True


def _read_snapshot_unlocked(path: Path, sid: str) -> dict[str, Any]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return _empty_snapshot(sid)
    return raw if isinstance(raw, dict) else _empty_snapshot(sid)


def _write_snapshot_unlocked(path: Path, snapshot: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh, ensure_ascii=False, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        try:
            dir_fd = os.open(path.parent, getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def upsert_subagent_event(
    event_name: str,
    payload: Any,
    *,
    parent_session_id: str,
    parent_run_id: str,
    session_dir: Path | None = None,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Normalize, reduce and persist one lifecycle event."""
    try:
        path = _snapshot_path(parent_session_id, session_dir)
    except ValueError:
        return None
    with _lock_for(path):
        snapshot = _read_snapshot_unlocked(path, str(parent_session_id))
        raw = _flatten_subagent_payload(payload)
        child_id = _text(raw.get("subagent_id") or raw.get("child_subagent_id"), 160)
        previous = next((row for row in snapshot.get("children", []) if isinstance(row, dict) and row.get("subagent_id") == child_id), None)
        previous_same_run = previous if (
            previous is not None
            and str(previous.get("parent_run_id") or "") == str(parent_run_id)
        ) else None
        explicit_seq = _integer(raw.get("sequence") or raw.get("seq"), minimum=1)
        if explicit_seq is not None and previous_same_run is not None and explicit_seq <= int(previous_same_run.get("sequence") or 0):
            return None
        sequence = explicit_seq or (int((previous_same_run or {}).get("sequence") or 0) + 1)
        normalized = normalize_subagent_event(
            event_name,
            raw,
            parent_session_id=parent_session_id,
            parent_run_id=parent_run_id,
            sequence=sequence,
            now=now,
        )
        if normalized is None:
            return None
        reduced, accepted = reduce_subagent_snapshot(snapshot, normalized)
        if not accepted:
            return None
        _write_snapshot_unlocked(path, reduced)
        return normalized


def note_subagent_cursor(parent_session_id: str, event_id: str | None, *, session_dir: Path | None = None) -> None:
    if not event_id:
        return
    try:
        path = _snapshot_path(parent_session_id, session_dir)
    except ValueError:
        return
    with _lock_for(path):
        snapshot = _read_snapshot_unlocked(path, str(parent_session_id))
        snapshot["cursor"] = str(event_id)
        _write_snapshot_unlocked(path, snapshot)


def read_subagent_snapshot(parent_session_id: str, *, session_dir: Path | None = None) -> dict[str, Any]:
    path = _snapshot_path(parent_session_id, session_dir)
    with _lock_for(path):
        stored = _read_snapshot_unlocked(path, str(parent_session_id))
    return {
        "version": SUBAGENT_SNAPSHOT_VERSION,
        "parent_session_id": str(parent_session_id),
        "cursor": stored.get("cursor"),
        "children": [dict(row) for row in stored.get("children", []) if isinstance(row, dict)],
    }
