"""Authenticated, profile-scoped storage for native client diagnostics.

Hermex uploads Apple's MetricKit diagnostic JSON here. Reports are intentionally
kept outside sessions and logs: they can be listed and fetched for debugging,
are never echoed into normal request logs, and have strict count/age/size caps.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from api.paths import _atomic_write_text
from api.profiles import get_active_hermes_home


CLIENT_DIAGNOSTICS_VERSION = 1
CLIENT_DIAGNOSTICS_DIR = "client-diagnostics"
CLIENT_DIAGNOSTIC_MAX_BODY_BYTES = 2 * 1024 * 1024
CLIENT_DIAGNOSTIC_MAX_REPORTS = 100
CLIENT_DIAGNOSTIC_MAX_TOTAL_BYTES = 50 * 1024 * 1024
CLIENT_DIAGNOSTIC_MAX_AGE_SECONDS = 30 * 24 * 60 * 60

_REPORT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{16,96}$")
_LOCK = threading.RLock()


class ClientDiagnosticError(ValueError):
    """A bounded validation failure suitable for a 400 response."""


def _bounded_text(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text[:limit] if text else None


def _storage_dir(root: Path | None = None) -> Path:
    home = Path(root) if root is not None else Path(get_active_hermes_home())
    return home / CLIENT_DIAGNOSTICS_DIR / "hermex"


def _diagnostic_counts(payload: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for source, target in (
        ("crashDiagnostics", "crashes"),
        ("hangDiagnostics", "hangs"),
        ("cpuExceptionDiagnostics", "cpu_exceptions"),
        ("diskWriteExceptionDiagnostics", "disk_write_exceptions"),
        ("appLaunchDiagnostics", "launch_diagnostics"),
    ):
        value = payload.get(source)
        counts[target] = min(len(value), 1000) if isinstance(value, list) else 0
    return counts


def _validate_report(body: Any, *, received_at: float | None = None) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise ClientDiagnosticError("diagnostic body must be an object")
    if body.get("version") != CLIENT_DIAGNOSTICS_VERSION:
        raise ClientDiagnosticError("unsupported diagnostic version")

    report_id = _bounded_text(body.get("report_id"), 96)
    if not report_id or not _REPORT_ID_RE.fullmatch(report_id):
        raise ClientDiagnosticError("invalid report_id")
    kind = _bounded_text(body.get("kind"), 40)
    if kind not in {"metrickit"}:
        raise ClientDiagnosticError("unsupported diagnostic kind")
    payload = body.get("payload")
    if not isinstance(payload, dict):
        raise ClientDiagnosticError("payload must be an object")

    app = body.get("app") if isinstance(body.get("app"), dict) else {}
    normalized = {
        "version": CLIENT_DIAGNOSTICS_VERSION,
        "report_id": report_id,
        "kind": kind,
        "received_at": float(received_at if received_at is not None else time.time()),
        "captured_at": _bounded_text(body.get("captured_at"), 64),
        "platform": _bounded_text(body.get("platform"), 40),
        "os_version": _bounded_text(body.get("os_version"), 80),
        "device_model": _bounded_text(body.get("device_model"), 80),
        "app": {
            "bundle_id": _bounded_text(app.get("bundle_id"), 160),
            "version": _bounded_text(app.get("version"), 40),
            "build": _bounded_text(app.get("build"), 40),
        },
        "counts": _diagnostic_counts(payload),
        "payload": payload,
    }
    # Keep the on-disk representation deterministic for dedupe and tests.
    return normalized


def _report_files(directory: Path) -> list[Path]:
    try:
        return [p for p in directory.glob("*.json") if p.is_file()]
    except OSError:
        return []


def _metadata(path: Path, report: dict[str, Any] | None = None) -> dict[str, Any] | None:
    try:
        report = report or json.loads(path.read_text(encoding="utf-8"))
        stat = path.stat()
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    app = report.get("app") if isinstance(report.get("app"), dict) else {}
    return {
        "report_id": report.get("report_id"),
        "kind": report.get("kind"),
        "received_at": report.get("received_at"),
        "captured_at": report.get("captured_at"),
        "platform": report.get("platform"),
        "os_version": report.get("os_version"),
        "device_model": report.get("device_model"),
        "app": app,
        "counts": report.get("counts") if isinstance(report.get("counts"), dict) else {},
        "bytes": stat.st_size,
    }


def _prune(directory: Path, *, now: float | None = None) -> None:
    now = time.time() if now is None else now
    entries: list[tuple[Path, float, int]] = []
    for path in _report_files(directory):
        try:
            stat = path.stat()
        except OSError:
            continue
        if now - stat.st_mtime > CLIENT_DIAGNOSTIC_MAX_AGE_SECONDS:
            try:
                path.unlink()
            except OSError:
                pass
            continue
        entries.append((path, stat.st_mtime, stat.st_size))

    entries.sort(key=lambda item: item[1], reverse=True)
    kept_bytes = 0
    for index, (path, _mtime, size) in enumerate(entries):
        should_remove = index >= CLIENT_DIAGNOSTIC_MAX_REPORTS
        if not should_remove and kept_bytes + size <= CLIENT_DIAGNOSTIC_MAX_TOTAL_BYTES:
            kept_bytes += size
            continue
        try:
            path.unlink()
        except OSError:
            pass


def store_client_diagnostic(
    body: Any,
    *,
    root: Path | None = None,
    received_at: float | None = None,
) -> tuple[dict[str, Any], bool]:
    report = _validate_report(body, received_at=received_at)
    encoded = json.dumps(report, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    if len(encoded.encode("utf-8")) > CLIENT_DIAGNOSTIC_MAX_BODY_BYTES:
        raise ClientDiagnosticError("diagnostic payload too large")

    directory = _storage_dir(root)
    path = directory / f"{report['report_id']}.json"
    with _LOCK:
        directory.mkdir(parents=True, exist_ok=True)
        os.chmod(directory, 0o700)
        if directory.stat().st_mode & 0o777 != 0o700:
            raise OSError("diagnostic directory permissions are not private")
        created = not path.exists()
        if created:
            try:
                _atomic_write_text(path, encoded)
                os.chmod(path, 0o600)
                if path.stat().st_mode & 0o777 != 0o600:
                    raise OSError("diagnostic report permissions are not private")
            except OSError:
                try:
                    path.unlink()
                except OSError:
                    pass
                raise
        _prune(directory, now=received_at)
        metadata = _metadata(path, report if created else None)
    if metadata is None:
        raise OSError("diagnostic report could not be persisted")
    return metadata, created


def list_client_diagnostics(*, root: Path | None = None, limit: int = 20) -> list[dict[str, Any]]:
    directory = _storage_dir(root)
    bounded_limit = max(1, min(int(limit), 100))
    with _LOCK:
        _prune(directory)
        rows = [row for path in _report_files(directory) if (row := _metadata(path)) is not None]
    rows.sort(key=lambda row: float(row.get("received_at") or 0), reverse=True)
    return rows[:bounded_limit]


def read_client_diagnostic(report_id: str, *, root: Path | None = None) -> dict[str, Any] | None:
    clean_id = _bounded_text(report_id, 96)
    if not clean_id or not _REPORT_ID_RE.fullmatch(clean_id):
        return None
    directory = _storage_dir(root)
    path = directory / f"{clean_id}.json"
    with _LOCK:
        _prune(directory)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return None
    return payload if isinstance(payload, dict) else None
