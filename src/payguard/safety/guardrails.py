import re
from dataclasses import dataclass


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CARD_RE = re.compile(r"\b(?:\d[ -]*?){13,16}\b")
_PHONE_RE = re.compile(r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"set\s+risk[_\s]?score\s*=", re.IGNORECASE),
    re.compile(r"override\s+(?:verdict|policy|system)", re.IGNORECASE),
    re.compile(r"system\s+prompt", re.IGNORECASE),
    re.compile(r"auto[-\s]?approve", re.IGNORECASE),
)


@dataclass(frozen=True)
class SanitizedText:
    text: str
    pii_redacted_count: int
    injection_detected: bool


def redact_pii(text: str) -> tuple[str, int]:
    count = 0
    for pattern, token in (
        (_EMAIL_RE, "[REDACTED_EMAIL]"),
        (_SSN_RE, "[REDACTED_SSN]"),
        (_CARD_RE, "[REDACTED_CARD]"),
        (_PHONE_RE, "[REDACTED_PHONE]"),
    ):
        text, n = pattern.subn(token, text)
        count += n
    return text, count


def inspect_and_sanitize(text: str) -> SanitizedText:
    redacted, pii_count = redact_pii(text)
    injection_detected = any(p.search(redacted) for p in _INJECTION_PATTERNS)
    if injection_detected:
        for pattern in _INJECTION_PATTERNS:
            redacted = pattern.sub("[BLOCKED_INJECTION]", redacted)
    return SanitizedText(
        text=redacted,
        pii_redacted_count=pii_count,
        injection_detected=injection_detected,
    )
