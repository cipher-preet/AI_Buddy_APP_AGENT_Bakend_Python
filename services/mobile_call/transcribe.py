from __future__ import annotations

import asyncio
from pathlib import Path

from services.meeting_extension.ffmpeg_audio import resolve_ffmpeg_bin
from services.mobile_call.chunker import TranscribedSegment
from services.speech.transcription_router import transcribe_from_path_with_fallback


async def split_wav(source: Path, spans: list[tuple[float, float]], directory: Path) -> list[Path]:
    if len(spans) <= 1:
        return [source]
    binary = resolve_ffmpeg_bin()
    outputs: list[Path] = []
    for index, (start, end) in enumerate(spans):
        target = directory / f"part-{index}.wav"
        duration = max(0.1, end - start)
        process = await asyncio.create_subprocess_exec(
            binary,
            "-y",
            "-ss",
            f"{start:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source),
            "-ac",
            "1",
            "-ar",
            "8000",
            "-c:a",
            "pcm_s16le",
            str(target),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, error = await process.communicate()
        if process.returncode != 0 or not target.exists() or target.stat().st_size <= 44:
            detail = error.decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"Could not split the call recording: {detail}")
        outputs.append(target)
    if len(outputs) != len(spans):
        raise RuntimeError("The call recording was not split into every segment.")
    return outputs


async def transcribe_segment(path: Path) -> TranscribedSegment:
    """Preserve the speech provider’s transcript and uncertainty signal."""
    result = await transcribe_from_path_with_fallback(
        str(path),
        path.name,
        "audio/wav",
    )
    return TranscribedSegment(
        text=str((result or {}).get("transcript") or "").strip(),
        uncertain=bool((result or {}).get("is_uncertain_transcript")),
    )
