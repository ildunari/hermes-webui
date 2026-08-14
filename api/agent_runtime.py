"""Fail-closed guard for in-process Hermes Agent source revisions.

Hermes WebUI currently imports ``run_agent.AIAgent`` into its long-lived server
process. If the Agent checkout changes while that process is alive, Python may
combine already-cached modules with newly-read source. Refuse to reuse that
mixed runtime and require a clean WebUI restart instead.
"""

from __future__ import annotations

from pathlib import Path
import sys
import subprocess
import threading

# Retain the discovered path as a diagnostic/test-visible compatibility value;
# runtime identity is deliberately captured from the loaded module below.
from api.config import _AGENT_DIR  # noqa: F401

_RESTART_MESSAGE = (
    "Hermes Agent was updated while Hermes WebUI was running. "
    "Restart Hermes WebUI before retrying this action."
)

# The Electron client lives in the Agent monorepo but is not imported into the
# long-lived WebUI Python process.  Desktop-only commits therefore cannot create
# a mixed Python runtime and must not make every WebUI chat return HTTP 409.
_RUNTIME_IRRELEVANT_PATHS = ("apps/desktop/**",)
_GIT_PROBE_TIMEOUT_SECONDS = 2
_GIT_PROBE_ATTEMPTS = 2


def _run_git_probe(cmd: list[str]) -> subprocess.CompletedProcess[str] | None:
    """Run a small read-only Git probe, retrying one transient timeout.

    The WebUI can be busy enough that process startup occasionally exceeds the
    two-second bound even though the checkout is healthy.  One retry keeps that
    scheduling hiccup from masquerading as a source revision change while the
    guard still fails closed when Git remains unreadable.
    """
    for attempt in range(_GIT_PROBE_ATTEMPTS):
        try:
            return subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
                timeout=_GIT_PROBE_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            if attempt + 1 == _GIT_PROBE_ATTEMPTS:
                return None
        except OSError:
            return None
    return None


def _read_agent_revision(
    agent_dir: Path | None,
    *,
    module_path: Path | None = None,
) -> str | None:
    """Return the loaded Agent checkout HEAD, or ``None`` if it is not tracked."""
    if agent_dir is None:
        return None

    if module_path is None:
        module = sys.modules.get("run_agent")
        module_file = getattr(module, "__file__", None)
        if not module_file:
            return None
        try:
            module_path = Path(module_file).resolve()
        except (OSError, RuntimeError, TypeError):
            return None

    worktree_result = _run_git_probe(
        ["git", "-C", str(agent_dir), "rev-parse", "--show-toplevel"]
    )
    if worktree_result is None or worktree_result.returncode != 0:
        return None
    try:
        worktree = Path(worktree_result.stdout.strip()).resolve()
        relative_module = module_path.relative_to(worktree).as_posix()
    except (OSError, RuntimeError, ValueError):
        return None
    tracked_result = _run_git_probe(
        [
            "git",
            "--literal-pathspecs",
            "-C",
            str(worktree),
            "ls-files",
            "--error-unmatch",
            "--",
            relative_module,
        ]
    )
    if tracked_result is None or tracked_result.returncode != 0:
        return None
    revision_result = _run_git_probe(
        ["git", "-C", str(worktree), "rev-parse", "--verify", "HEAD"]
    )
    if revision_result is None:
        return None

    revision = revision_result.stdout.strip()
    return revision if revision_result.returncode == 0 and revision else None


def _read_current_agent_revision(agent_dir: Path) -> str | None:
    """Read HEAD after the loaded module path was validated at capture time."""
    result = _run_git_probe(
        ["git", "-C", str(agent_dir), "rev-parse", "--verify", "HEAD"]
    )
    if result is None:
        return None
    revision = result.stdout.strip()
    return revision if result.returncode == 0 and revision else None


def _agent_runtime_changed(
    agent_dir: Path,
    loaded_revision: str,
    current_revision: str,
) -> bool | None:
    """Return whether runtime-relevant tracked source changed between commits.

    The guard still fails closed for Git errors and for every change outside
    the explicitly isolated Electron Desktop subtree.
    """
    if current_revision == loaded_revision:
        return False
    cmd = [
        "git",
        "-C",
        str(agent_dir),
        "diff",
        "--quiet",
        "--exit-code",
        loaded_revision,
        current_revision,
        "--",
        ".",
    ]
    cmd.extend(f":(exclude){path}" for path in _RUNTIME_IRRELEVANT_PATHS)
    result = _run_git_probe(cmd)
    if result is None:
        return None
    if result.returncode == 0:
        return False
    if result.returncode == 1:
        return True
    return None


_AGENT_SOURCE_DIR: Path | None = None
_AGENT_MODULE_PATH: Path | None = None
_AGENT_REVISION: str | None = None
_AIAgent = None
_RUNTIME_LOCK = threading.Lock()


class AgentRuntimeChangedError(RuntimeError):
    """Raised when the loaded Agent runtime no longer matches its source tree."""

    def __init__(
        self,
        message: str,
        *,
        loaded_revision: str | None = None,
        current_revision: str | None = None,
        positively_identified: bool = False,
    ) -> None:
        super().__init__(message)
        self.loaded_revision = loaded_revision
        self.current_revision = current_revision
        self.positively_identified = positively_identified


def _loaded_agent_source_identity() -> tuple[Path, Path] | None:
    """Return the source directory and file that supplied ``run_agent``."""
    module = sys.modules.get("run_agent")
    module_file = getattr(module, "__file__", None)
    if not module_file:
        return None
    try:
        module_path = Path(module_file).resolve()
        return module_path.parent, module_path
    except (OSError, RuntimeError, TypeError):
        return None


def _capture_loaded_agent_revision() -> None:
    """Bind the guard to the checkout that supplied the loaded Agent module."""
    global _AGENT_SOURCE_DIR, _AGENT_MODULE_PATH, _AGENT_REVISION

    if _AGENT_REVISION is not None:
        ensure_agent_runtime_current()
        return

    identity = _loaded_agent_source_identity()
    if identity is None:
        return
    source_dir, module_path = identity
    current_revision = _read_agent_revision(source_dir, module_path=module_path)
    _AGENT_SOURCE_DIR = source_dir
    _AGENT_MODULE_PATH = module_path
    _AGENT_REVISION = current_revision
    if current_revision is not None:
        try:
            from api.agent_runtime_restart import reconcile_healthy_runtime

            reconcile_healthy_runtime()
        except Exception:
            # Runtime loading must not fail because optional recovery bookkeeping
            # is temporarily unavailable.
            pass


def ensure_agent_runtime_current() -> None:
    """Reject a known Git checkout change instead of mixing Python modules."""
    if _AGENT_REVISION is None:
        return
    if _AGENT_SOURCE_DIR is None:
        raise AgentRuntimeChangedError(
            _RESTART_MESSAGE,
            loaded_revision=_AGENT_REVISION,
            positively_identified=False,
        )
    current_revision = _read_current_agent_revision(_AGENT_SOURCE_DIR)
    changed = None
    if current_revision is not None:
        changed = _agent_runtime_changed(
            _AGENT_SOURCE_DIR,
            _AGENT_REVISION,
            current_revision,
        )
    if current_revision is None or changed is not False:
        raise AgentRuntimeChangedError(
            _RESTART_MESSAGE,
            loaded_revision=_AGENT_REVISION,
            current_revision=current_revision,
            positively_identified=bool(current_revision and changed is True),
        )


def agent_runtime_status() -> dict:
    """Return safe process/runtime identity for health and restart preconditions."""
    current_revision = None
    stale = False
    positively_identified = False
    if _AGENT_REVISION is not None:
        if _AGENT_SOURCE_DIR is None:
            return {
                "loaded_revision": _AGENT_REVISION,
                "head_revision": None,
                "stale": True,
                "positively_identified": False,
            }
        current_revision = _read_current_agent_revision(_AGENT_SOURCE_DIR)
        if current_revision is None:
            stale = True
        else:
            changed = _agent_runtime_changed(
                _AGENT_SOURCE_DIR,
                _AGENT_REVISION,
                current_revision,
            )
            stale = changed is not False
            positively_identified = changed is True
    status = {
        "loaded_revision": _AGENT_REVISION,
        "head_revision": current_revision,
        "stale": stale,
        "positively_identified": positively_identified,
    }
    if not stale and _AGENT_REVISION is not None:
        try:
            from api.agent_runtime_restart import reconcile_healthy_runtime

            reconcile_healthy_runtime()
        except Exception:
            pass
    return status


def require_ai_agent_class():
    """Import ``AIAgent`` after proving the loaded source revision is current."""
    ensure_agent_runtime_current()
    from run_agent import AIAgent  # noqa: PLC0415

    _capture_loaded_agent_revision()
    return AIAgent


def get_ai_agent_class():
    """Return ``AIAgent`` while preserving the existing lazy-import retry."""
    global _AIAgent, _AGENT_REVISION

    with _RUNTIME_LOCK:
        ensure_agent_runtime_current()
        if _AIAgent is None:
            try:
                agent_class = require_ai_agent_class()
            except ImportError:
                return None
            _AIAgent = agent_class
        return _AIAgent
