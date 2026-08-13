"""Provider-neutral assistant prose phase helpers.

The wire field is additive: legacy producers can keep emitting text-only token
payloads, while runtimes with trustworthy semantic metadata may identify the
assistant prose phase explicitly.
"""
from __future__ import annotations

from typing import Any

ASSISTANT_PROSE_PHASES = frozenset({"provisional", "commentary", "final_answer"})


def normalize_assistant_prose_phase(value: Any) -> str | None:
    """Return a supported semantic phase, or ``None`` for absent/unknown input.

    Deliberately do not guess aliases. Unknown provider metadata must degrade to
    the legacy unphased behavior rather than being promoted to final-answer text.
    """
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if normalized in ASSISTANT_PROSE_PHASES else None


def assistant_token_payload(text: Any, phase: Any = None) -> dict:
    """Build the backwards-compatible SSE token payload."""
    payload = {"text": text}
    normalized = normalize_assistant_prose_phase(phase)
    if normalized is not None:
        payload["phase"] = normalized
    return payload
