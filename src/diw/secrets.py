"""Redact credentials before they reach a prompt, a log line, or an error string."""

from __future__ import annotations

import re

_SECRET = re.compile(
    r"(grok_[A-Za-z0-9_-]{16,}|gsk_[A-Za-z0-9]+|xai-[A-Za-z0-9_\-]+|sk-[A-Za-z0-9]{10,}|Bearer\s+\S+)",
    re.IGNORECASE,
)


def redact(text: str, secrets: list[str] | None = None) -> str:
    cleaned = text
    for secret in secrets or []:
        if secret and len(secret) >= 8:
            cleaned = cleaned.replace(secret, "[redacted]")
    return _SECRET.sub("[redacted]", cleaned)
