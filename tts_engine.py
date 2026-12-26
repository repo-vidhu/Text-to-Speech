"""Unified Google TTS Engine supporting both:
1. Gemini TTS (gemini-3.8-flash-tts / gemini-3.8-flash-lite-tts via v1beta Interactions API)
2. Google Cloud Text-to-Speech API (Neural2 / WaveNet / Standard / Chirp voices + SSML)

Both backends support single-speaker narration and multi-speaker dialogue.
"""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audio_utils import (
    chunk_text,
    concatenate_wavs,
    convert_wav_to_mp3,
    ffmpeg_available,
    get_wav_duration,
    slugify,
)
from script_parser import DialogueTurn, parse_dialogue_script, unique_speakers

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


# 30 curated prebuilt studio voices for Gemini 3.8 TTS
GEMINI_PREBUILT_VOICES: list[dict[str, str]] = [
    {"id": "Zephyr", "description": "Bright"},
    {"id": "Puck", "description": "Upbeat"},
    {"id": "Charon", "description": "Informative"},
    {"id": "Kore", "description": "Firm"},
    {"id": "Fenrir", "description": "Excitable"},
    {"id": "Leda", "description": "Youthful"},
    {"id": "Orus", "description": "Firm"},
    {"id": "Aoede", "description": "Breezy"},
    {"id": "Callirrhoe", "description": "Easy-going"},
    {"id": "Autonoe", "description": "Bright"},
    {"id": "Enceladus", "description": "Breathy"},
    {"id": "Iapetus", "description": "Clear"},
    {"id": "Umbriel", "description": "Easy-going"},
    {"id": "Algieba", "description": "Smooth"},
    {"id": "Despina", "description": "Smooth"},
    {"id": "Erinome", "description": "Clear"},
    {"id": "Algenib", "description": "Gravelly"},
    {"id": "Rasalgethi", "description": "Informative"},
    {"id": "Laomedeia", "description": "Upbeat"},
    {"id": "Achernar", "description": "Soft"},
    {"id": "Alnilam", "description": "Firm"},
    {"id": "Schedar", "description": "Even"},
    {"id": "Gacrux", "description": "Mature"},
    {"id": "Pulcherrima", "description": "Forward"},
    {"id": "Achird", "description": "Friendly"},
    {"id": "Zubenelgenubi", "description": "Casual"},
    {"id": "Vindemiatrix", "description": "Gentle"},
    {"id": "Sadachbia", "description": "Lively"},
    {"id": "Sadaltager", "description": "Knowledgeable"},
    {"id": "Sulafat", "description": "Warm"},
]

GEMINI_MODELS: list[dict[str, str]] = [
    {
        "id": "gemini-3.8-flash-tts",
        "label": "Gemini 3.8 Flash TTS (130+ languages, highest quality)",
    },
    {
        "id": "gemini-3.8-flash-lite-tts",
        "label": "Gemini 3.8 Flash-Lite TTS (100+ languages, faster/lighter)",
    },
]

# Common Google Cloud TTS preset voices for quick selection without calling the API
CLOUD_PRESET_VOICES: list[dict[str, str]] = [
    {"id": "en-US-Neural2-F", "language": "en-US", "description": "English (US) Female · Neural2"},
    {"id": "en-US-Neural2-D", "language": "en-US", "description": "English (US) Male · Neural2"},
    {"id": "en-US-Neural2-A", "language": "en-US", "description": "English (US) Male · Neural2"},
    {"id": "en-US-Neural2-C", "language": "en-US", "description": "English (US) Female · Neural2"},
    {"id": "en-IN-Neural2-A", "language": "en-IN", "description": "English (India) Female · Neural2"},
    {"id": "en-IN-Neural2-B", "language": "en-IN", "description": "English (India) Male · Neural2"},
    {"id": "en-IN-Neural2-C", "language": "en-IN", "description": "English (India) Male · Neural2"},
    {"id": "en-IN-Neural2-D", "language": "en-IN", "description": "English (India) Female · Neural2"},
    {"id": "hi-IN-Neural2-A", "language": "hi-IN", "description": "Hindi (India) Female · Neural2"},
    {"id": "hi-IN-Neural2-B", "language": "hi-IN", "description": "Hindi (India) Male · Neural2"},
    {"id": "hi-IN-Neural2-C", "language": "hi-IN", "description": "Hindi (India) Male · Neural2"},
    {"id": "hi-IN-Neural2-D", "language": "hi-IN", "description": "Hindi (India) Female · Neural2"},
    {"id": "ml-IN-Wavenet-A", "language": "ml-IN", "description": "Malayalam (India) Female · WaveNet"},
    {"id": "ml-IN-Wavenet-B", "language": "ml-IN", "description": "Malayalam (India) Male · WaveNet"},
    {"id": "ml-IN-Standard-A", "language": "ml-IN", "description": "Malayalam (India) Female · Standard"},
    {"id": "ml-IN-Standard-B", "language": "ml-IN", "description": "Malayalam (India) Male · Standard"},
]

DEFAULT_OUTPUT_DIR = Path(os.getenv("TTS_OUTPUT_DIR", "outputs"))


def get_backend_status() -> dict[str, Any]:
    """Report which TTS backends and tools are configured in the current environment."""
    gemini_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    cloud_creds = bool(os.getenv("GOOGLE_APPLICATION_CREDENTIALS"))

    try:
        import google.genai  # noqa: F401

        gemini_sdk = True
    except ImportError:
        gemini_sdk = False

    try:
        from google.cloud import texttospeech  # noqa: F401

        cloud_sdk = True
    except ImportError:
        cloud_sdk = False

    return {
        "gemini": {
            "sdk_installed": gemini_sdk,
            "api_key_set": gemini_key,
            "ready": gemini_sdk and gemini_key,
        },
        "cloud": {
            "sdk_installed": cloud_sdk,
            "credentials_env_set": cloud_creds,
            "ready": cloud_sdk,  # ADC may work even without GOOGLE_APPLICATION_CREDENTIALS
        },
        "ffmpeg_available": ffmpeg_available(),
    }


def _get_gemini_client():
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "Missing `google-genai`. Install with: pip install google-genai>=2.25.0"
        ) from exc

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your .env file or export it in your shell."
        )
    # Gemini TTS requires api_version='v1beta' (google-genai >= 3.0 defaults to v1).
    return genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})


def _get_cloud_client():
    try:
        from google.cloud import texttospeech
    except ImportError as exc:
        raise RuntimeError(
            "Missing `google-cloud-texttospeech`. "
            "Install with: pip install google-cloud-texttospeech"
        ) from exc
    return texttospeech.TextToSpeechClient(), texttospeech


def list_gemini_extended_voices(
    language_code: str | None = None,
    search: str | None = None,
    page_size: int = 50,
) -> list[dict[str, Any]]:
    """Query the Extended Voice Library from Gemini API (v1beta/voices)."""
    client = _get_gemini_client()
    kwargs: dict[str, Any] = {"page_size": page_size}
    if language_code:
        kwargs["language_code"] = [language_code]
    if search:
        kwargs["search"] = search
    resp = client.voices.list(**kwargs)
    return [
        {
            "id": v.id,
            "display_name": getattr(v, "display_name", v.id),
            "language_code": getattr(v, "language_code", ""),
            "accent": getattr(v, "accent", ""),
            "gender": getattr(v, "gender", ""),
            "pitch": getattr(v, "pitch", ""),
            "description": getattr(v, "description", ""),
        }
        for v in (resp.voices or [])
    ]


def list_cloud_voices(language_code: str | None = None) -> list[dict[str, Any]]:
    """List available voices from Google Cloud Text-to-Speech API."""
    client, texttospeech = _get_cloud_client()
    resp = client.list_voices(language_code=language_code or "")
    voices: list[dict[str, Any]] = []
    for v in resp.voices:
        gender_name = texttospeech.SsmlVoiceGender(v.ssml_gender).name
        voices.append(
            {
                "id": v.name,
                "language_codes": list(v.language_codes),
                "gender": gender_name,
                "natural_sample_rate_hertz": v.natural_sample_rate_hertz,
            }
        )
    voices.sort(key=lambda item: item["id"])
    return voices


def _synthesize_gemini_single_chunk(
    client: Any,
    text: str,
    voice: str,
    style: str,
    model: str,
) -> bytes:
    content_item: dict[str, Any] = {"type": "text", "text": text}
    if style.strip():
        content_item["annotations"] = [
            {"type": "speech_metadata", "style": style.strip()}
        ]
    interaction = client.interactions.create(
        model=model,
        input=[{"type": "user_input", "content": [content_item]}],
        response_format={"type": "audio"},
        generation_config={"speech_config": [{"voice": voice}]},
    )
    return base64.b64decode(interaction.output_audio.data)


def _synthesize_gemini_dialogue_chunk(
    client: Any,
    turns: list[DialogueTurn],
    speaker_voices: dict[str, str],
    speaker_styles: dict[str, str],
    model: str,
) -> bytes:
    content: list[dict[str, Any]] = []
    for turn in turns:
        annotation: dict[str, Any] = {
            "type": "speech_metadata",
            "speaker": turn.speaker,
        }
        effective_style = turn.style.strip() or speaker_styles.get(turn.speaker, "").strip()
        if effective_style:
            annotation["style"] = effective_style
        content.append(
            {
                "type": "text",
                "text": turn.text,
                "annotations": [annotation],
            }
        )

    speakers_cfg = [
        {"speaker": spk, "voice": speaker_voices[spk]}
        for spk in unique_speakers(turns)
    ]

    interaction = client.interactions.create(
        model=model,
        input=[{"type": "user_input", "content": content}],
        response_format={"type": "audio"},
        generation_config={"speech_config": {"speakers": speakers_cfg}},
    )
    return base64.b64decode(interaction.output_audio.data)


def _synthesize_cloud_segment(
    client: Any,
    texttospeech: Any,
    text: str,
    voice_name: str,
    language_code: str,
    speaking_rate: float = 1.0,
    pitch: float = 0.0,
    volume_gain_db: float = 0.0,
    use_ssml: bool = False,
    sample_rate_hertz: int = 24000,
) -> bytes:
    if use_ssml:
        synthesis_input = texttospeech.SynthesisInput(ssml=text)
    else:
        synthesis_input = texttospeech.SynthesisInput(text=text)

    if not language_code and "-" in voice_name:
        parts = voice_name.split("-")
        if len(parts) >= 2:
            language_code = f"{parts[0]}-{parts[1]}"

    voice_params = texttospeech.VoiceSelectionParams(
        language_code=language_code or "en-US",
        name=voice_name or None,
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        speaking_rate=speaking_rate,
        pitch=pitch,
        volume_gain_db=volume_gain_db,
        sample_rate_hertz=sample_rate_hertz,
    )
    response = client.synthesize_speech(
        input=synthesis_input,
        voice=voice_params,
        audio_config=audio_config,
    )
    return response.audio_content


def _save_output(
    wav_bytes: bytes,
    output_dir: Path,
    filename_prefix: str,
    output_format: str,
    custom_out: str | None,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    duration_sec = get_wav_duration(wav_bytes)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    if custom_out:
        target = Path(custom_out)
        if not target.is_absolute():
            target = output_dir / target
        target.parent.mkdir(parents=True, exist_ok=True)
        base_stem = target.stem
        wav_path = target.with_suffix(".wav")
        final_ext = target.suffix.lstrip(".").lower() or output_format.lower()
    else:
        base_stem = f"{timestamp}_{slugify(filename_prefix, max_len=36)}"
        wav_path = output_dir / f"{base_stem}.wav"
        final_ext = output_format.lower()

    wav_path.write_bytes(wav_bytes)
    final_path = wav_path

    if final_ext == "mp3":
        mp3_path = wav_path.with_suffix(".mp3")
        convert_wav_to_mp3(wav_path, mp3_path)
        wav_path.unlink(missing_ok=True)
        final_path = mp3_path

    meta = {
        **metadata,
        "file": final_path.name,
        "path": str(final_path),
        "format": final_path.suffix.lstrip(".").lower(),
        "duration_seconds": duration_sec,
        "size_bytes": final_path.stat().st_size,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    meta_path = final_path.with_suffix(final_path.suffix + ".json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def synthesize_single(
    text: str,
    backend: str = "gemini",
    voice: str = "Charon",
    style: str = "",
    model: str = "gemini-3.8-flash-tts",
    language_code: str = "en-US",
    speaking_rate: float = 1.0,
    pitch: float = 0.0,
    volume_gain_db: float = 0.0,
    use_ssml: bool = False,
    output_format: str = "wav",
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    custom_out: str | None = None,
    pause_ms: int = 250,
    chunk_size: int = 2400,
) -> dict[str, Any]:
    """Generate single-speaker audio and save it with metadata."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    backend = backend.lower().strip()
    out_dir = Path(output_dir)

    if backend == "gemini":
        client = _get_gemini_client()
        chunks = chunk_text(cleaned, max_chars=chunk_size)
        wav_parts = [
            _synthesize_gemini_single_chunk(client, chunk, voice, style, model)
            for chunk in chunks
        ]
        wav_bytes = concatenate_wavs(wav_parts, pause_ms=pause_ms)
        meta = {
            "backend": "gemini",
            "mode": "single",
            "model": model,
            "voice": voice,
            "style": style,
            "chunks": len(chunks),
            "text_preview": cleaned[:180],
        }
    elif backend == "cloud":
        client, texttospeech = _get_cloud_client()
        chunks = [cleaned] if use_ssml else chunk_text(cleaned, max_chars=4500)
        wav_parts = [
            _synthesize_cloud_segment(
                client=client,
                texttospeech=texttospeech,
                text=chunk,
                voice_name=voice,
                language_code=language_code,
                speaking_rate=speaking_rate,
                pitch=pitch,
                volume_gain_db=volume_gain_db,
                use_ssml=use_ssml,
            )
            for chunk in chunks
        ]
        wav_bytes = concatenate_wavs(wav_parts, pause_ms=pause_ms)
        meta = {
            "backend": "cloud",
            "mode": "single",
            "voice": voice,
            "language_code": language_code,
            "speaking_rate": speaking_rate,
            "pitch": pitch,
            "volume_gain_db": volume_gain_db,
            "use_ssml": use_ssml,
            "chunks": len(chunks),
            "text_preview": cleaned[:180],
        }
    else:
        raise ValueError(f"Unsupported backend: {backend!r}. Use 'gemini' or 'cloud'.")

    return _save_output(
        wav_bytes=wav_bytes,
        output_dir=out_dir,
        filename_prefix=cleaned[:40],
        output_format=output_format,
        custom_out=custom_out,
        metadata=meta,
    )


def synthesize_dialogue(
    script: str,
    speaker_voices: dict[str, str],
    speaker_styles: dict[str, str] | None = None,
    backend: str = "gemini",
    model: str = "gemini-3.8-flash-tts",
    language_code: str = "en-US",
    speaking_rate: float = 1.0,
    pitch: float = 0.0,
    output_format: str = "wav",
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    custom_out: str | None = None,
    pause_ms: int = 350,
    max_turns_per_request: int = 12,
) -> dict[str, Any]:
    """Generate multi-speaker dialogue audio from a structured script."""
    turns = parse_dialogue_script(script)
    if not turns:
        raise ValueError(
            "No dialogue turns found. Format lines like `Speaker [style]: spoken text`."
        )

    speakers = unique_speakers(turns)
    styles = speaker_styles or {}
    backend = backend.lower().strip()
    out_dir = Path(output_dir)

    # Auto-assign fallback voices if a speaker is missing from mapping
    if backend == "gemini":
        fallback_pool = [v["id"] for v in GEMINI_PREBUILT_VOICES]
    else:
        fallback_pool = [v["id"] for v in CLOUD_PRESET_VOICES]

    resolved_voices: dict[str, str] = {}
    for idx, spk in enumerate(speakers):
        resolved_voices[spk] = (
            speaker_voices.get(spk)
            or speaker_voices.get(spk.lower())
            or fallback_pool[idx % len(fallback_pool)]
        )

    if backend == "gemini":
        client = _get_gemini_client()
        wav_parts: list[bytes] = []
        for i in range(0, len(turns), max_turns_per_request):
            batch = turns[i : i + max_turns_per_request]
            wav_parts.append(
                _synthesize_gemini_dialogue_chunk(
                    client=client,
                    turns=batch,
                    speaker_voices=resolved_voices,
                    speaker_styles=styles,
                    model=model,
                )
            )
        wav_bytes = concatenate_wavs(wav_parts, pause_ms=pause_ms)
        meta = {
            "backend": "gemini",
            "mode": "dialogue",
            "model": model,
            "speakers": resolved_voices,
            "turn_count": len(turns),
            "text_preview": f"{turns[0].speaker}: {turns[0].text}"[:180],
        }
    elif backend == "cloud":
        client, texttospeech = _get_cloud_client()
        wav_parts = [
            _synthesize_cloud_segment(
                client=client,
                texttospeech=texttospeech,
                text=turn.text,
                voice_name=resolved_voices[turn.speaker],
                language_code=language_code,
                speaking_rate=speaking_rate,
                pitch=pitch,
                use_ssml=False,
            )
            for turn in turns
        ]
        wav_bytes = concatenate_wavs(wav_parts, pause_ms=pause_ms)
        meta = {
            "backend": "cloud",
            "mode": "dialogue",
            "speakers": resolved_voices,
            "language_code": language_code,
            "speaking_rate": speaking_rate,
            "pitch": pitch,
            "turn_count": len(turns),
            "pause_ms": pause_ms,
            "text_preview": f"{turns[0].speaker}: {turns[0].text}"[:180],
        }
    else:
        raise ValueError(f"Unsupported backend: {backend!r}. Use 'gemini' or 'cloud'.")

    return _save_output(
        wav_bytes=wav_bytes,
        output_dir=out_dir,
        filename_prefix=f"dialogue_{'_'.join(speakers[:2])}",
        output_format=output_format,
        custom_out=custom_out,
        metadata=meta,
    )


def list_history(output_dir: Path | str = DEFAULT_OUTPUT_DIR) -> list[dict[str, Any]]:
    """List previously generated audio files and their metadata (newest first)."""
    out_dir = Path(output_dir)
    if not out_dir.exists():
        return []

    items: list[dict[str, Any]] = []
    for meta_file in sorted(out_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        audio_name = data.get("file")
        if audio_name and (out_dir / audio_name).exists():
            items.append(data)

    items.sort(key=lambda d: d.get("created_at", ""), reverse=True)
    return items


def delete_history_item(filename: str, output_dir: Path | str = DEFAULT_OUTPUT_DIR) -> bool:
    """Safely delete an audio file and its sidecar JSON inside output_dir."""
    out_dir = Path(output_dir).resolve()
    safe_name = Path(filename).name
    target = (out_dir / safe_name).resolve()
    if target.parent != out_dir or not target.exists():
        return False

    target.unlink(missing_ok=True)
    meta_path = target.with_suffix(target.suffix + ".json")
    meta_path.unlink(missing_ok=True)
    return True
