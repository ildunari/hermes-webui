import json
import os
import time
from io import BytesIO
from types import SimpleNamespace

import api.client_diagnostics as diagnostics
import api.routes as routes


def _report(report_id: str = "metricreport_0123456789abcdef", *, build: str = "42") -> dict:
    return {
        "version": 1,
        "report_id": report_id,
        "kind": "metrickit",
        "captured_at": "2026-08-15T12:00:00Z",
        "platform": "iOS",
        "os_version": "26.0",
        "device_model": "iPhone",
        "app": {"bundle_id": "com.example.hermex", "version": "1.5", "build": build},
        "payload": {"crashDiagnostics": [{"signal": 11}], "secret_extra": "opaque MetricKit data"},
    }


def test_store_lists_and_reads_profile_scoped_report(tmp_path):
    metadata, created = diagnostics.store_client_diagnostic(_report(), root=tmp_path, received_at=1000)

    assert created is True
    assert metadata["report_id"] == "metricreport_0123456789abcdef"
    assert metadata["counts"]["crashes"] == 1
    assert metadata["counts"]["hangs"] == 0
    assert "payload" not in metadata
    rows = diagnostics.list_client_diagnostics(root=tmp_path)
    assert [row["report_id"] for row in rows] == ["metricreport_0123456789abcdef"]
    stored = diagnostics.read_client_diagnostic("metricreport_0123456789abcdef", root=tmp_path)
    assert stored["payload"]["crashDiagnostics"][0]["signal"] == 11
    paths = list((tmp_path / "client-diagnostics" / "hermex").glob("*.json"))
    assert paths
    assert paths[0].stat().st_mode & 0o777 == 0o600


def test_store_is_idempotent_and_does_not_replace_original(tmp_path):
    original, created = diagnostics.store_client_diagnostic(_report(build="42"), root=tmp_path)
    duplicate, created_again = diagnostics.store_client_diagnostic(_report(build="99"), root=tmp_path)

    assert created is True
    assert created_again is False
    assert original["report_id"] == duplicate["report_id"]
    assert duplicate["app"]["build"] == "42"
    stored = diagnostics.read_client_diagnostic(original["report_id"], root=tmp_path)
    assert stored["app"]["build"] == "42"


def test_validation_rejects_path_ids_unknown_kinds_and_non_object_payload(tmp_path):
    for change in (
        {"report_id": "../../escape"},
        {"kind": "email"},
        {"payload": "not-json-object"},
        {"version": 2},
    ):
        body = _report()
        body.update(change)
        try:
            diagnostics.store_client_diagnostic(body, root=tmp_path)
        except diagnostics.ClientDiagnosticError:
            pass
        else:
            raise AssertionError(f"expected rejection for {change}")
    assert not list(tmp_path.rglob("*.json"))


def test_retention_prunes_old_and_over_count_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "CLIENT_DIAGNOSTIC_MAX_REPORTS", 2)
    directory = tmp_path / "client-diagnostics" / "hermex"
    baseline = time.time()
    for index in range(3):
        diagnostics.store_client_diagnostic(
            _report(f"metricreport_{index:016d}"), root=tmp_path
        )
        path = directory / f"metricreport_{index:016d}.json"
        os.utime(path, (baseline + index, baseline + index))

    rows = diagnostics.list_client_diagnostics(root=tmp_path)
    assert [row["report_id"] for row in rows] == ["metricreport_0000000000000002", "metricreport_0000000000000001"]

    oldest = directory / "metricreport_0000000000000001.json"
    os.utime(oldest, (1, 1))
    diagnostics._prune(directory, now=time.time())
    assert not oldest.exists()


def test_read_prunes_expired_report_before_returning_it(tmp_path):
    report_id = "metricreport_0123456789abcdef"
    diagnostics.store_client_diagnostic(_report(report_id), root=tmp_path)
    path = tmp_path / "client-diagnostics" / "hermex" / f"{report_id}.json"
    expired = time.time() - diagnostics.CLIENT_DIAGNOSTIC_MAX_AGE_SECONDS - 1
    os.utime(path, (expired, expired))

    assert diagnostics.read_client_diagnostic(report_id, root=tmp_path) is None
    assert not path.exists()


def test_route_uploads_without_logging_payload(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(diagnostics, "get_active_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(routes, "_check_csrf", lambda _handler: True)
    captured = {}
    monkeypatch.setattr(
        routes,
        "j",
        lambda _handler, payload, status=200, **_kwargs: captured.update(payload=payload, status=status) or True,
    )
    raw = json.dumps(_report()).encode()
    handler = SimpleNamespace(
        headers={"Content-Length": str(len(raw))},
        rfile=BytesIO(raw),
        close_connection=False,
        client_address=("127.0.0.1", 1234),
    )

    assert routes.handle_post(handler, SimpleNamespace(path="/api/client-diagnostics")) is True
    assert captured["status"] == 201
    assert captured["payload"]["report"]["app"]["build"] == "42"
    assert "opaque MetricKit data" not in caplog.text


def test_route_rejects_oversize_before_unbounded_read(monkeypatch):
    monkeypatch.setattr(routes, "_check_csrf", lambda _handler: True)
    captured = {}
    monkeypatch.setattr(
        routes,
        "bad",
        lambda _handler, message, status=400: captured.update(message=message, status=status) or True,
    )
    handler = SimpleNamespace(
        headers={"Content-Length": str(diagnostics.CLIENT_DIAGNOSTIC_MAX_BODY_BYTES + 1)},
        rfile=BytesIO(b"x" * diagnostics.CLIENT_DIAGNOSTIC_MAX_BODY_BYTES),
        close_connection=False,
    )

    assert routes.handle_post(handler, SimpleNamespace(path="/api/client-diagnostics")) is True
    assert captured["status"] == 413
    assert handler.close_connection is True


def test_route_rejects_pathologically_nested_json(monkeypatch):
    monkeypatch.setattr(routes, "_check_csrf", lambda _handler: True)
    captured = {}
    monkeypatch.setattr(
        routes,
        "bad",
        lambda _handler, message, status=400: captured.update(message=message, status=status) or True,
    )
    raw = ("[" * 1500 + "0" + "]" * 1500).encode()
    handler = SimpleNamespace(
        headers={"Content-Length": str(len(raw))},
        rfile=BytesIO(raw),
        close_connection=False,
    )

    assert routes.handle_post(handler, SimpleNamespace(path="/api/client-diagnostics")) is True
    assert captured["status"] == 400


def test_get_routes_list_metadata_and_fetch_one(monkeypatch, tmp_path):
    monkeypatch.setattr(diagnostics, "get_active_hermes_home", lambda: tmp_path)
    diagnostics.store_client_diagnostic(_report(), root=tmp_path)
    monkeypatch.setattr(routes, "list_client_diagnostics", lambda limit=20: diagnostics.list_client_diagnostics(root=tmp_path, limit=limit))
    monkeypatch.setattr(routes, "read_client_diagnostic", lambda report_id: diagnostics.read_client_diagnostic(report_id, root=tmp_path))
    captured = []
    monkeypatch.setattr(routes, "j", lambda _handler, payload, **kwargs: captured.append((payload, kwargs)) or True)
    handler = SimpleNamespace()

    assert routes.handle_get(handler, SimpleNamespace(path="/api/client-diagnostics", query="limit=5")) is True
    assert captured[-1][0]["reports"][0]["report_id"] == "metricreport_0123456789abcdef"
    assert "payload" not in captured[-1][0]["reports"][0]

    path = "/api/client-diagnostics/metricreport_0123456789abcdef"
    assert routes.handle_get(handler, SimpleNamespace(path=path, query="")) is True
    assert captured[-1][0]["payload"]["crashDiagnostics"]
