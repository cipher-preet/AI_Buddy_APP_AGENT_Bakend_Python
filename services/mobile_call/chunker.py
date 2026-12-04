from __future__ import annotations

import re
import wave
from pathlib import Path

from services.conversation.transcript import estimate_tokens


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


def chunk_text(text: str, token_budget: int = 8000) -> list[str]:
    """Split transcript text only after it exceeds the model budget."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if estimate_tokens(cleaned) <= token_budget:
        return [cleaned]

    chunks: list[str] = []
    current = ""
    for part in re.split(r"\n+", cleaned):
        piece = part.strip()
        if not piece:
            continue
        candidate = f"{current}\n{piece}".strip() if current else piece
        if estimate_tokens(candidate) <= token_budget:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if estimate_tokens(piece) <= token_budget:
            current = piece
            continue
        window = max(200, token_budget * 4)
        for offset in range(0, len(piece), window):
            sliced = piece[offset : offset + window].strip()
            if sliced:
                chunks.append(sliced)
    if current:
        chunks.append(current)
    return chunks or [cleaned]


def join_segments(pieces: list[tuple[float, str]]) -> str:
    lines: list[str] = []
    for start, text in pieces:
        cleaned = (text or "").strip()
        if not cleaned:
            continue
        minutes = int(start // 60)
        seconds = int(start % 60)
        lines.append(f"[{minutes:02d}:{seconds:02d}] {cleaned}")
    return "\n".join(lines)
