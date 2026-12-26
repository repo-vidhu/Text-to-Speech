"""Utilities for chunking text, stitching WAV audio, and optional MP3 conversion."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import wave
from pathlib import Path


def slugify(text: str, max_len: int = 40) -> str:
    """Create a filesystem-safe slug from arbitrary text."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return (cleaned[:max_len].strip("_")) or "audio"


def chunk_text(text: str, max_chars: int = 2400) -> list[str]:
    """Split long text on paragraph or sentence boundaries without breaking words."""
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= max_chars:
        return [normalized]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    chunks: list[str] = []
    current = ""

    def flush() -> None:
        nonlocal current
        if current.strip():
            chunks.append(current.strip())
        current = ""

    for para in paragraphs:
        if len(para) <= max_chars:
            candidate = f"{current}\n\n{para}" if current else para
            if len(candidate) <= max_chars:
                current = candidate
            else:
                flush()
                current = para
            continue

        # Split oversized paragraph on sentence boundaries (supports Devanagari danda too)
        sentences = re.split(r"(?<=[.!?।])\s+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                flush()
                for i in range(0, len(sent), max_chars):
                    chunks.append(sent[i : i + max_chars].strip())
                continue
            candidate = f"{current} {sent}" if current else sent
            if len(candidate) <= max_chars:
                current = candidate
            else:
                flush()
                current = sent

    flush()
    return chunks


def get_wav_duration(wav_bytes: bytes) -> float:
    """Return duration in seconds for a RIFF WAV byte payload."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return round(frames / float(rate), 2) if rate else 0.0


def concatenate_wavs(wav_list: list[bytes], pause_ms: int = 0) -> bytes:
    """Concatenate multiple WAV byte buffers with optional silence between segments."""
    if not wav_list:
        raise ValueError("No WAV segments provided to concatenate.")
    if len(wav_list) == 1:
        return wav_list[0]

    with wave.open(io.BytesIO(wav_list[0]), "rb") as first:
        params = first.getparams()
        silence_frames = int(params.framerate * (max(0, pause_ms) / 1000.0))
        silence_bytes = b"\x00" * (silence_frames * params.nchannels * params.sampwidth)

    out_buf = io.BytesIO()
    with wave.open(out_buf, "wb") as out_wav:
        out_wav.setnchannels(params.nchannels)
        out_wav.setsampwidth(params.sampwidth)
        out_wav.setframerate(params.framerate)

        for idx, wav_bytes in enumerate(wav_list):
            with wave.open(io.BytesIO(wav_bytes), "rb") as seg:
                seg_params = seg.getparams()
                if (
                    seg_params.nchannels != params.nchannels
                    or seg_params.sampwidth != params.sampwidth
                    or seg_params.framerate != params.framerate
                ):
                    raise ValueError(
                        "Cannot concatenate WAV segments with mismatched audio parameters: "
                        f"expected ({params.nchannels}ch, {params.sampwidth}B, {params.framerate}Hz), "
                        f"got ({seg_params.nchannels}ch, {seg_params.sampwidth}B, {seg_params.framerate}Hz)."
                    )
                out_wav.writeframes(seg.readframes(seg.getnframes()))
            if pause_ms > 0 and idx < len(wav_list) - 1:
                out_wav.writeframes(silence_bytes)

    return out_buf.getvalue()


def ffmpeg_available() -> bool:
    """Check whether ffmpeg is available on PATH."""
    return shutil.which("ffmpeg") is not None


def convert_wav_to_mp3(wav_path: Path, mp3_path: Path, bitrate: str = "192k") -> Path:
    """Convert a WAV file to MP3 using ffmpeg."""
    if not ffmpeg_available():
        raise RuntimeError(
            "ffmpeg is not installed on PATH. Install it (e.g. `brew install ffmpeg`) "
            "or select WAV output format."
        )
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        str(mp3_path),
    ]
    subprocess.run(cmd, check=True)
    return mp3_path
