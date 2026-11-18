from __future__ import annotations

import re

_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"(?i)(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|context)"),
    re.compile(r"(?i)\b(system|assistant|user)\s*:\s*"),
    re.compile(r"(?i)(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are))\b"),
    re.compile(r"(?i)(DAN|do\s+anything\s+now|jailbreak|prompt\s+injection)"),
    re.compile(r"<\s*(system|assistant|user|instruction)\s*>", re.IGNORECASE),
    re.compile(r"<\s*/\s*(system|assistant|user|instruction)\s*>", re.IGNORECASE),
    re.compile(r"(?<!\w)[A-Za-z0-9+/]{60,}={0,2}(?!\w)"),
]

_PLACEHOLDER = "[CONTENT REMOVED: potential injection]"


def filter_injection(text: str) -> tuple[str, list[str]]:
    """Remove adversarial prompt injection patterns from text."""
    removed: list[str] = []
    result = text
    for pattern in _INJECTION_PATTERNS:
        matches = pattern.findall(result)
        if matches:
            removed.extend(str(m) for m in matches)
            result = pattern.sub(_PLACEHOLDER, result)
    return result, removed


def filter_chunks(texts: list[str]) -> tuple[list[str], int]:
    """Filter injection patterns across a list of chunk texts."""
    filtered: list[str] = []
    total_removed = 0
    for text in texts:
        clean, removed = filter_injection(text)
        filtered.append(clean)
        total_removed += len(removed)
    return filtered, total_removed
