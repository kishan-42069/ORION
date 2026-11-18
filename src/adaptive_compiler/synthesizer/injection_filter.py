"""Anti-injection filter for retrieved document contexts.

Treats all retrieved text as untrusted. Strips patterns that attempt to
override system instructions, impersonate roles, or leak prompt structure.
No LLM calls — pure string sanitisation.
"""

from __future__ import annotations

import re

# Patterns that indicate prompt injection attempts in retrieved text.
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    # Role override attempts
    re.compile(r"(?i)(ignore|disregard|forget)\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?|context)"),
    # System/assistant impersonation
    re.compile(r"(?i)\b(system|assistant|user)\s*:\s*"),
    # Direct instruction injection
    re.compile(r"(?i)(you\s+are\s+now|act\s+as|pretend\s+(to\s+be|you\s+are))\b"),
    # Jailbreak markers
    re.compile(r"(?i)(DAN|do\s+anything\s+now|jailbreak|prompt\s+injection)"),
    # Markdown/XML role tags
    re.compile(r"<\s*(system|assistant|user|instruction)\s*>", re.IGNORECASE),
    re.compile(r"<\s*/\s*(system|assistant|user|instruction)\s*>", re.IGNORECASE),
    # Base64-encoded payloads (heuristic: long base64-like strings in normal text)
    re.compile(r"(?<!\w)[A-Za-z0-9+/]{60,}={0,2}(?!\w)"),
]

_PLACEHOLDER = "[CONTENT REMOVED: potential injection]"


def filter_injection(text: str) -> tuple[str, list[str]]:
    """Remove injection patterns from retrieved text.

    Returns:
        (sanitised_text, list_of_removed_patterns)
    """
    removed: list[str] = []
    result = text
    for pattern in _INJECTION_PATTERNS:
        matches = pattern.findall(result)
        if matches:
            removed.extend(str(m) for m in matches)
            result = pattern.sub(_PLACEHOLDER, result)
    return result, removed


def filter_chunks(texts: list[str]) -> tuple[list[str], int]:
    """Apply injection filtering to a list of chunk texts.

    Returns:
        (filtered_texts, total_removed_count)
    """
    filtered: list[str] = []
    total_removed = 0
    for text in texts:
        clean, removed = filter_injection(text)
        filtered.append(clean)
        total_removed += len(removed)
    return filtered, total_removed
