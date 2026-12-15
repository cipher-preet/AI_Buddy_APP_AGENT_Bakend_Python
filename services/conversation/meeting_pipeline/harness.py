"""Shared, domain-agnostic helpers for the meeting extraction harness.

Nothing here knows about any product, meeting type, or language. Every
threshold is derived from the meeting itself (document frequency over the
candidate ledger) or from verifier signals.
"""

from __future__ import annotations

from typing import Iterable
from unicodedata import normalize

PRIORITIES = ("High", "Medium", "Low")


def clean_inline(text: str | None) -> str:
    return " ".join(str(text or "").split())


def text_key(text: str | None) -> str:
    return normalize("NFC", clean_inline(text)).casefold()


def clean_multiline(text: str | None) -> str:
    """Normalize whitespace per line while keeping list/paragraph structure."""
    lines: list[str] = []
    blank = False
    for raw in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = clean_inline(raw)
        if not line:
            if lines and not blank:
                lines.append("")
            blank = True
            continue
        blank = False
        marker, _, body = line.partition(" ")
        if body and (marker in {"-", "*", "•", "·", "▪", "◦", "‣"} or (
            marker[-1:] in {".", ")"} and marker[:-1].isdecimal()
        )):
            line = f"- {body}"
        lines.append(line)
    while lines and not lines[-1]:
        lines.pop()
    return "\n".join(lines)


def strip_internal_references(text: str, references: Iterable[str] = ()) -> str:
    """Strip only references issued for this request, without matching words in the content."""
    known = set(references)
    if not known:
        return text
    cleaned = []
    start = 0
    index = 0
    closing = {"[": "]", "(": ")"}
    while index < len(text):
        end = text.find(closing[text[index]], index + 1) if text[index] in closing else -1
        if end != -1 and all(part.strip() in known for part in text[index + 1:end].split(",")):
            cleaned.append(text[start:index].rstrip(" \t"))
            start = end + 1
            index = start
        else:
            index += 1
    cleaned.append(text[start:])
    return "".join(cleaned).strip()


def normalize_priority(value: str | None) -> str | None:
    key = text_key(value)
    return next((priority for priority in PRIORITIES if priority.casefold() == key), None)


def normalize_topic(value: str | None) -> str | None:
    text = clean_inline(value).strip(" .:;,-–—")
    return text[:80] or None


def compatible_assignments(items: Iterable) -> bool:
    claims = list(items)
    return all(
        len({clean_inline(value).casefold() for value in values if value}) <= 1
        for values in ([item.owner for item in claims], [item.dueDate for item in claims])
    )


def topic_key(value: str | None) -> str:
    return text_key(normalize_topic(value))


def same_topic(left: str | None, right: str | None) -> bool:
    a, b = topic_key(left), topic_key(right)
    return bool(a and a == b)


class CandidateAliases:
    """Short per-call aliases (C1, C2, ...) for ledger candidate IDs.

    Models corrupt long hash IDs when copying them back, which silently drops
    otherwise valid artifacts. Aliases are trivially copyable; responses are
    resolved back to real IDs, accepting real IDs too. When no cited ID can be
    resolved, candidates whose evidence overlaps the artifact's cited
    sequences can identify a source only when there is a single match.
    """

    def __init__(self, candidates: Iterable) -> None:
        self._real: dict[str, str] = {}
        self._alias: dict[str, str] = {}
        self._evidence: dict[str, set[int]] = {}
        for index, candidate in enumerate(candidates, start=1):
            alias = f"C{index}"
            self._real[alias] = candidate.candidateId
            self._alias[candidate.candidateId] = alias
            self._evidence[candidate.candidateId] = set(candidate.evidenceSequences or [])
        self.unresolved = 0
        self.evidence_fallbacks = 0

    def alias(self, candidate_id: str) -> str:
        return self._alias.get(candidate_id, candidate_id)

    def clean_text(self, text: str) -> str:
        return strip_internal_references(text, self._alias.keys() | self._real.keys())

    def resolve(self, value: object) -> str | None:
        text = str(value or "").strip().strip("[]()'\" ")
        if not text:
            return None
        if text in self._alias:
            return text
        key = text.upper()
        if key in self._real:
            return self._real[key]
        if key.isdigit() and f"C{key}" in self._real:
            return self._real[f"C{key}"]
        return None

    def resolve_many(self, values: Iterable | None, evidence: Iterable | None = None) -> list[str]:
        resolved: list[str] = []
        for value in values or []:
            real = self.resolve(value)
            if real is None:
                self.unresolved += 1
            elif real not in resolved:
                resolved.append(real)
        if resolved:
            return resolved
        cited: set[int] = set()
        for value in evidence or []:
            try:
                cited.add(int(value))
            except (TypeError, ValueError):
                continue
        if not cited:
            return []
        fallback = [candidate_id for candidate_id, sequences in self._evidence.items() if sequences & cited]
        if len(fallback) == 1:
            self.evidence_fallbacks += 1
            return fallback
        return []


def artifact_confidence(
    *,
    supported: bool,
    field_support: dict | None,
    repaired: bool,
    source_count: int,
    evidence_count: int,
) -> float:
    """Calibrated from verifier signals; never 1.0 because evidence is STT."""
    if not supported:
        return 0.2
    support = field_support or {}
    score = 0.55
    if support.get("title") is True:
        score += 0.08
    if support.get("description") is True:
        score += 0.12
    if not repaired:
        score += 0.08
    score += min(0.08, 0.02 * max(0, source_count - 1))
    score += min(0.04, 0.02 * max(0, evidence_count - 1))
    return round(min(0.95, score), 2)
