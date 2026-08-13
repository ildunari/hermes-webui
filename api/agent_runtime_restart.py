"""Durable, fail-closed recovery for a positively stale Agent runtime.

This module owns restart coordination only.  It never reads or mutates session
state, and callers must invoke it before turn admission.
"""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
import uuid
from urllib import request

from api.config import STATE_DIR

_STATE_PATH = STATE_DIR / "agent_runtime_restart.json"
_ATTEMPTS_PATH = STATE_DIR / "agent_runtime_restart_attempts.json"
_COMPLETION_PATH = STATE_DIR / "agent_runtime_restart_completion.json"
_LOCK = threading.Lock()
BOOT_ID = str(uuid.uuid4())
_AUTO_WAIT_SECONDS = 4 * 60 * 60
_AUTO_WAIT_INTERVAL_SECONDS = 2.0
_RETRY_BACKOFF_SECONDS = 60.0
_RATE_WINDOWS = ((60 * 60, 2), (6 * 60 * 60, 3))
_SERVICE_LABEL = "ai.hermes.webui"
_HEALTH_TIMEOUT_SECONDS = 2.0


def _now() -> float:
    return time.time()


def _iso(timestamp: float | None = None) -> str:
    return datetime.fromtimestamp(timestamp or _now(), timezone.utc).isoformat()


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            fd = -1
            json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _attempts() -> dict[str, Any]:
    payload = _read_json(_ATTEMPTS_PATH)
    if not payload:
        return {"version": 1, "attempts": [], "suppressed": None, "last_boot_id": None}
    attempts = payload.get("attempts")
    payload["attempts"] = attempts if isinstance(attempts, list) else []
    return payload


def _save_attempts(payload: dict[str, Any]) -> None:
    cutoff = _now() - (7 * 24 * 60 * 60)
    payload["attempts"] = [
        item for item in payload.get("attempts", [])
        if isinstance(item, dict) and float(item.get("timestamp") or 0) >= cutoff
    ][-100:]
    _atomic_write(_ATTEMPTS_PATH, payload)


def _process_start_time(pid: int) -> str | None:
    try:
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "lstart="],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    value = result.stdout.strip()
    return value if result.returncode == 0 and value else None


def _claim_process_alive(claim: dict[str, Any]) -> bool:
    identities = [("helper_pid", "helper_start_time")]
    if claim.get("helper_pid") is None:
        identities.append(("claim_owner_pid", "claim_owner_start_time"))
    for pid_key, start_key in identities:
        try:
            pid = int(claim[pid_key])
        except (KeyError, TypeError, ValueError):
            continue
        expected = claim.get(start_key)
        if isinstance(expected, str) and expected and _process_start_time(pid) == expected:
            return True
    return False


def _mark_attempt(attempts: dict[str, Any], claim_id: str | None, outcome: str) -> None:
    for item in reversed(attempts.get("attempts", [])):
        if isinstance(item, dict) and item.get("claim_id") == claim_id:
            item["outcome"] = outcome
            item["completed_at"] = _now()
            return
    now = _now()
    attempts.setdefault("attempts", []).append({
        "claim_id": claim_id or str(uuid.uuid4()),
        "timestamp": now,
        "completed_at": now,
        "outcome": outcome,
    })


def _clear_claim() -> None:
    try:
        _STATE_PATH.unlink()
    except FileNotFoundError:
        pass


def _reconcile_claim(attempts: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    if not _STATE_PATH.exists():
        return None, None
    claim = _read_json(_STATE_PATH)
    if claim is None:
        _mark_attempt(attempts, None, "orphaned_corrupt_claim")
        _clear_claim()
        return None, "orphaned_corrupt_claim"
    marker_path = Path(str(claim.get("completion_marker") or _COMPLETION_PATH))
    marker = _read_json(marker_path)
    if marker:
        status = str(marker.get("status") or "complete")
        exit_code = marker.get("exit_code")
        if status == "aborted_condition_cleared":
            outcome = status
        elif exit_code == 0:
            outcome = "succeeded"
        else:
            outcome = "failed"
        _mark_attempt(attempts, claim.get("claim_id"), outcome)
        _clear_claim()
        try:
            marker_path.unlink()
        except FileNotFoundError:
            pass
        return None, outcome
    if _claim_process_alive(claim):
        return claim, None
    _mark_attempt(attempts, claim.get("claim_id"), "orphaned")
    _clear_claim()
    return None, "orphaned"


def _rate_suppression(attempts: dict[str, Any], now: float) -> str | None:
    if attempts.get("suppressed"):
        return "restart_rate_suppressed"
    timestamps = [
        float(item.get("timestamp") or 0)
        for item in attempts.get("attempts", [])
        if isinstance(item, dict)
    ]
    for window, maximum in _RATE_WINDOWS:
        if sum(1 for stamp in timestamps if stamp >= now - window) >= maximum:
            attempts["suppressed"] = {"at": now, "boot_id": BOOT_ID, "window_seconds": window}
            return "restart_rate_suppressed"
    return None


def _record_boot(attempts: dict[str, Any]) -> None:
    """Record process identity without weakening sticky rate suppression."""
    attempts["last_boot_id"] = BOOT_ID


def _supervised_identity() -> bool:
    return os.getenv("XPC_SERVICE_NAME", "").strip() == "ai.hermes.webui"


def _git_quiescent(agent_dir: Path | None) -> bool:
    if agent_dir is None:
        return False
    try:
        result = subprocess.run(
            ["git", "-C", str(agent_dir), "rev-parse", "--git-dir"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return False
        raw = Path(result.stdout.strip())
        git_dir = raw if raw.is_absolute() else agent_dir / raw
        git_dir = git_dir.resolve()
    except (OSError, subprocess.TimeoutExpired, RuntimeError):
        return False
    busy = (
        git_dir / "index.lock",
        git_dir / "MERGE_HEAD",
        git_dir / "rebase-merge",
        git_dir / "rebase-apply",
        git_dir / "CHERRY_PICK_HEAD",
        git_dir / "REVERT_HEAD",
    )
    return not any(path.exists() for path in busy)


def _update_quiescent() -> bool:
    try:
        from api import updates

        acquired = updates._apply_lock.acquire(blocking=False)
        if acquired:
            updates._apply_lock.release()
        return acquired
    except Exception:
        return False


def _helper_already_running() -> bool:
    try:
        result = subprocess.run(
            ["pgrep", "-f", "api.agent_runtime_restart.*--detached-worker"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except (OSError, subprocess.TimeoutExpired):
        return False


def _spawn(agent_dir: Path, completion_marker: Path) -> subprocess.Popen:
    interpreter = Path(os.getenv("HERMES_WEBUI_PYTHON") or sys.executable).expanduser().resolve()
    cmd = [
        str(interpreter), "-m", "api.agent_runtime_restart",
        "--detached-worker",
        "--completion-marker", str(completion_marker),
        "--safe-wait-timeout", str(_AUTO_WAIT_SECONDS),
        "--safe-wait-interval", str(_AUTO_WAIT_INTERVAL_SECONDS),
        "--expected-boot-id", BOOT_ID,
    ]
    log_path = STATE_DIR / "agent_runtime_restart.log"
    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    log_fd = os.open(log_path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
    try:
        return subprocess.Popen(
            cmd,
            cwd=str(Path(__file__).resolve().parents[1]),
            stdin=subprocess.DEVNULL,
            stdout=log_fd,
            stderr=log_fd,
            start_new_session=True,
            close_fds=True,
        )
    finally:
        os.close(log_fd)


def _health_url() -> str:
    port = int(os.getenv("HERMES_WEBUI_PORT", "8787"))
    return f"http://127.0.0.1:{port}/health"


def _read_health() -> dict[str, Any] | None:
    try:
        with request.urlopen(_health_url(), timeout=_HEALTH_TIMEOUT_SECONDS) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def _write_worker_completion(
    path: Path,
    *,
    status: str,
    exit_code: int,
    message: str,
) -> None:
    _atomic_write(path, {
        "status": status,
        "scope": "webui",
        "exit_code": exit_code,
        "message": message,
        "completed_at": _iso(),
    })


def _run_detached_worker(
    *,
    completion_marker: Path,
    expected_boot_id: str,
    safe_wait_timeout: float,
    safe_wait_interval: float,
) -> int:
    """Wait for a safe boundary, revalidate staleness, then restart launchd."""
    deadline = time.monotonic() + max(0.0, safe_wait_timeout)
    while True:
        health = _read_health()
        if health is not None:
            runtime = health.get("agent_runtime")
            stale = runtime.get("stale") if isinstance(runtime, dict) else None
            boot_id = health.get("boot_id")
            if boot_id != expected_boot_id or stale is False:
                _write_worker_completion(
                    completion_marker,
                    status="aborted_condition_cleared",
                    exit_code=0,
                    message="WebUI restart was no longer needed before the destructive boundary.",
                )
                return 0
            active_runs = health.get("active_runs")
            if stale is True and isinstance(active_runs, int) and active_runs == 0:
                break
        if time.monotonic() >= deadline:
            _write_worker_completion(
                completion_marker,
                status="complete",
                exit_code=1,
                message="WebUI restart timed out before a safe, positively stale boundary.",
            )
            return 1
        time.sleep(max(0.05, safe_wait_interval))

    # The worker owns the final condition read and the destructive action, so
    # Hermes Agent updates cannot remove or bypass this safety boundary.
    target = f"gui/{os.getuid()}/{_SERVICE_LABEL}"
    try:
        result = subprocess.run(
            ["launchctl", "kickstart", "-k", target],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        message = f"WebUI launchd restart failed ({type(exc).__name__})."
        _write_worker_completion(
            completion_marker,
            status="complete",
            exit_code=1,
            message=message,
        )
        return 1
    message = "WebUI launchd restart completed." if result.returncode == 0 else "WebUI launchd restart failed."
    _write_worker_completion(
        completion_marker,
        status="complete",
        exit_code=result.returncode,
        message=message,
    )
    return int(result.returncode)


def note_stale_runtime(error, *, allow_queue: bool) -> dict[str, Any]:
    """Return observational recovery fields and possibly win the durable claim."""
    loaded = getattr(error, "loaded_revision", None)
    current = getattr(error, "current_revision", None)
    positive = bool(getattr(error, "positively_identified", False))
    base = {
        "loaded_revision": loaded,
        "current_revision": current,
        "positively_identified": positive,
        "restart_queued": False,
        "restart_state": "stale",
    }
    if not allow_queue:
        return {**base, "reason": "not_pre_admission_barrier"}
    if not positive:
        return {**base, "reason": "revision_unknown"}
    if not _supervised_identity():
        return {**base, "reason": "unsupervised_process"}

    from api import agent_runtime
    agent_dir = agent_runtime._AGENT_SOURCE_DIR
    from api.config import REPO_ROOT
    if (
        not _git_quiescent(agent_dir)
        or not _git_quiescent(REPO_ROOT)
        or not _update_quiescent()
    ):
        return {**base, "reason": "update_in_progress"}

    with _LOCK:
        attempts = _attempts()
        claim, terminal = _reconcile_claim(attempts)
        now = _now()
        if claim:
            _save_attempts(attempts)
            return {
                **base,
                "restart_queued": True,
                "restart_state": "queued",
                "reason": "restart_already_queued",
                "queued_at": claim.get("queued_at"),
            }
        latest_attempt = next(
            (
                item for item in reversed(attempts.get("attempts", []))
                if isinstance(item, dict)
            ),
            None,
        )
        if latest_attempt and latest_attempt.get("outcome") in {"failed", "queue_failed"}:
            latest = float(
                latest_attempt.get("completed_at")
                or latest_attempt.get("timestamp")
                or 0
            )
            if latest and now - latest < _RETRY_BACKOFF_SECONDS:
                _save_attempts(attempts)
                return {
                    **base,
                    "restart_state": str(latest_attempt.get("outcome")),
                    "reason": "restart_backoff",
                }
        suppressed = _rate_suppression(attempts, now)
        if suppressed:
            _save_attempts(attempts)
            return {**base, "restart_state": "suppressed", "reason": suppressed}
        if _helper_already_running():
            _save_attempts(attempts)
            return {
                **base,
                "restart_queued": True,
                "restart_state": "queued",
                "reason": "restart_helper_already_running",
            }

        claim_id = str(uuid.uuid4())
        completion_marker = STATE_DIR / f"agent_runtime_restart_completion-{claim_id}.json"
        provisional = {
            "version": 1,
            "scope": "webui",
            "claim_id": claim_id,
            "queued_at": _iso(now),
            "timestamp": now,
            "loaded_revision": loaded,
            "current_revision": current,
            "completion_marker": str(completion_marker),
            "helper_pid": None,
            "helper_start_time": None,
            "claim_owner_pid": os.getpid(),
            "claim_owner_start_time": _process_start_time(os.getpid()),
        }
        try:
            completion_marker.unlink()
        except FileNotFoundError:
            pass
        _STATE_PATH.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            fd = os.open(_STATE_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            existing = _read_json(_STATE_PATH) or {}
            _save_attempts(attempts)
            return {
                **base,
                "restart_queued": True,
                "restart_state": "queued",
                "reason": "restart_already_queued",
                "queued_at": existing.get("queued_at"),
            }
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(provisional, handle, separators=(",", ":"), sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        attempts.setdefault("attempts", []).append({
            "claim_id": claim_id,
            "timestamp": now,
            "queued_at": provisional["queued_at"],
            "loaded_revision": loaded,
            "current_revision": current,
            "outcome": "queued",
        })
        try:
            if agent_dir is None:
                raise RuntimeError("agent source directory unavailable")
            process = _spawn(agent_dir, completion_marker)
            start_time = _process_start_time(process.pid)
            if not start_time:
                raise RuntimeError("helper process start time unavailable")
            provisional["helper_pid"] = process.pid
            provisional["helper_start_time"] = start_time
            _atomic_write(_STATE_PATH, provisional)
            _save_attempts(attempts)
        except Exception as exc:
            _mark_attempt(attempts, claim_id, "queue_failed")
            _clear_claim()
            _save_attempts(attempts)
            return {
                **base,
                "restart_state": "queue_failed",
                "reason": "restart_queue_failed",
                "queue_error": type(exc).__name__,
            }
        return {
            **base,
            "restart_queued": True,
            "restart_state": "queued",
            "reason": "restart_queued",
            "queued_at": provisional["queued_at"],
        }


def reconcile_healthy_runtime() -> None:
    """Reconcile durable state after a healthy process boot without side effects."""
    with _LOCK:
        attempts = _attempts()
        claim, _terminal = _reconcile_claim(attempts)
        if claim is None:
            _record_boot(attempts)
        _save_attempts(attempts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hermes WebUI runtime recovery worker")
    parser.add_argument("--detached-worker", action="store_true")
    parser.add_argument("--completion-marker", required=True)
    parser.add_argument("--expected-boot-id", required=True)
    parser.add_argument("--safe-wait-timeout", type=float, default=_AUTO_WAIT_SECONDS)
    parser.add_argument("--safe-wait-interval", type=float, default=_AUTO_WAIT_INTERVAL_SECONDS)
    args = parser.parse_args(argv)
    if not args.detached_worker:
        parser.error("only --detached-worker mode is supported")
    return _run_detached_worker(
        completion_marker=Path(args.completion_marker).expanduser(),
        expected_boot_id=args.expected_boot_id,
        safe_wait_timeout=args.safe_wait_timeout,
        safe_wait_interval=args.safe_wait_interval,
    )


if __name__ == "__main__":
    raise SystemExit(main())
