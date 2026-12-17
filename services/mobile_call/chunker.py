from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path

from services.conversation.transcript import estimate_tokens


@dataclass(frozen=True)
class TranscribedSegment:
    text: str
    uncertain: bool = False


_SPEAKER_PREFIX = re.compile(r"^\[(?:Segment \d+ )?Speaker \d+\]\s*")
_SEGMENT_HEADER = re.compile(r"\[\d{2,}:\d{2}(?: \| transcription uncertain)?\]")


def inspect_wav(path: Path) -> tuple[float, int]:
    size = path.stat().st_size
    byte_duration = max(0, size - 44) / 16000
    try:
        with wave.open(str(path), "rb") as handle:
            rate = handle.getframerate() or 0
            frames = handle.getnframes()
            duration = (frames / rate) if rate else 0.0
    except (wave.Error, EOFError):
        duration = byte_duration
    # A closed listener WAV is 8 kHz 16-bit mono. If the header was not
    # finalized, the frame count is zero while the bytes are still audio.
    if duration <= 0 < byte_duration:
        duration = byte_duration
    return max(0.0, float(duration)), size


def plan_segments(
    duration_seconds: float,
    size_bytes: int,
    *,
    max_seconds: float = 600,
    max_bytes: int = 20 * 1024 * 1024,
    segment_seconds: float = 600,
    overlap_seconds: float = 2,
) -> list[tuple[float, float]]:
    """One span when the file is short enough for a single speech request."""
    duration = max(0.0, float(duration_seconds))
    if duration <= 0:
        return [(0.0, 0.0)]
    if duration <= max_seconds and size_bytes <= max_bytes:
        return [(0.0, duration)]

    bytes_per_second = (size_bytes / duration) if duration else 0
    limit = float(segment_seconds)
    if bytes_per_second > 0 and max_bytes > 0:
        limit = min(limit, max_bytes / bytes_per_second)
    if limit >= duration:
        limit = duration / 2
    limit = max(1.0, limit)
    step = max(1.0, limit - max(0.0, overlap_seconds))
    spans: list[tuple[float, float]] = []
    start = 0.0
    while start < duration - 0.05:
        end = min(duration, start + limit)
        spans.append((round(start, 3), round(end, 3)))
        if end >= duration - 0.05:
            break
        start += step
    if len(spans) <= 1 and (duration > max_seconds or size_bytes > max_bytes):
        midpoint = duration / 2
        return [
            (0.0, round(midpoint, 3)),
            (round(max(0.0, midpoint - overlap_seconds), 3), round(duration, 3)),
        ]
    return spans or [(0.0, duration)]


def _split_line(line: str, budget: int) -> list[str]:
    if estimate_tokens(line) <= budget:
        return [line]

    speaker = _SPEAKER_PREFIX.match(line)
    prefix = speaker.group() if speaker and estimate_tokens(speaker.group()) < budget else ""
    remaining = line[len(prefix):]
    parts: list[str] = []
    while remaining:
        if estimate_tokens(prefix + remaining) <= budget:
            parts.append(prefix + remaining)
            break
        end = min(len(remaining), budget * 4)
        while end > 1 and estimate_tokens(prefix + remaining[:end]) > budget:
            end //= 2
        # Prefer a word boundary when a long utterance must span model requests.
        boundary = remaining.rfind(" ", end // 2, end)
        if boundary > 0:
            end = boundary
        parts.append(prefix + remaining[:end].rstrip())
        remaining = remaining[end:].lstrip()
    return parts


def chunk_text(text: str, token_budget: int = 8000) -> list[str]:
    """Keep complete utterances together and carry speaker tags across long ones."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    budget = max(1, token_budget)
    if estimate_tokens(cleaned) <= budget:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    segment_header = ""
    header_pending = False
    line_budget = budget
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _SEGMENT_HEADER.fullmatch(line):
            segment_header = f"{line}\n"
            header_pending = True
            line_budget = max(1, budget - estimate_tokens(segment_header) - 1)
            continue
        for piece in _split_line(line, line_budget):
            entry = segment_header + piece if header_pending else piece
            candidate = f"{current}\n{entry}" if current else entry
            if current and estimate_tokens(candidate) > budget:
                chunks.append(current)
                current = segment_header + piece
            else:
                current = candidate
            header_pending = False
    if current:
        chunks.append(current)
    return chunks


def join_segments(pieces: list[tuple[float, str | TranscribedSegment]]) -> str:
    sections: list[str] = []
    for index, (start, segment) in enumerate(pieces, 1):
        text = segment.text if isinstance(segment, TranscribedSegment) else segment
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        if len(pieces) > 1:
            # Diarization IDs can be reassigned in every speech request.
            cleaned = re.sub(r"^\[Speaker (\d+)\]", rf"[Segment {index} Speaker \1]", cleaned, flags=re.MULTILINE)
        minutes, seconds = divmod(int(start), 60)
        quality = " | transcription uncertain" if isinstance(segment, TranscribedSegment) and segment.uncertain else ""
        sections.append(f"[{minutes:02d}:{seconds:02d}{quality}]\n{cleaned}")
    return "\n\n".join(sections)
