#!/usr/bin/env python3
"""Command-line interface for Google TTS Studio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tts_engine import (
    CLOUD_PRESET_VOICES,
    GEMINI_PREBUILT_VOICES,
    list_cloud_voices,
    list_gemini_extended_voices,
    synthesize_dialogue,
    synthesize_single,
)


def _read_text(inline_text: str | None, file_path: str | None) -> str:
    if file_path:
        return Path(file_path).read_text(encoding="utf-8")
    if inline_text:
        return inline_text
    if not sys.stdin.isatty():
        return sys.stdin.read()
    raise SystemExit("Provide text as an argument, via --file, or pipe it via stdin.")


def _parse_kv_pairs(items: list[str] | None) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for item in items or []:
        if "=" not in item:
            raise SystemExit(f"Invalid mapping '{item}'. Expected format: Name=Value")
        key, val = item.split("=", 1)
        mapping[key.strip()] = val.strip()
    return mapping


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="google-tts-studio",
        description="Generate AI audio using Gemini TTS or Google Cloud Text-to-Speech.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- single ---
    p_single = sub.add_parser("single", help="Generate single-narrator audio.")
    p_single.add_argument("text", nargs="?", help="Text to synthesize (or use --file / stdin).")
    p_single.add_argument("-f", "--file", help="Path to a UTF-8 .txt/.md script file.")
    p_single.add_argument("--backend", choices=["gemini", "cloud"], default="gemini")
    p_single.add_argument("--model", default="gemini-3.8-flash-tts")
    p_single.add_argument("--voice", default=None, help="Voice name (e.g. Charon or en-US-Neural2-F).")
    p_single.add_argument("--style", default="", help="Delivery style prompt (Gemini TTS).")
    p_single.add_argument("--lang", default="en-US", help="BCP-47 language code (Cloud TTS).")
    p_single.add_argument("--rate", type=float, default=1.0, help="Speaking rate 0.25..4.0 (Cloud TTS).")
    p_single.add_argument("--pitch", type=float, default=0.0, help="Pitch semitones -20..20 (Cloud TTS).")
    p_single.add_argument("--volume", type=float, default=0.0, help="Volume gain in dB (Cloud TTS).")
    p_single.add_argument("--ssml", action="store_true", help="Treat input as SSML (Cloud TTS).")
    p_single.add_argument("--format", choices=["wav", "mp3"], default="wav")
    p_single.add_argument("--pause-ms", type=int, default=250, help="Silence between long chunks (ms).")
    p_single.add_argument("-o", "--out", default=None, help="Output filename (inside outputs/ or absolute).")

    # --- dialogue ---
    p_dlg = sub.add_parser("dialogue", help="Generate multi-speaker dialogue audio.")
    p_dlg.add_argument("text", nargs="?", help="Dialogue script (or use --file / stdin).")
    p_dlg.add_argument("-f", "--file", help="Path to a dialogue script file.")
    p_dlg.add_argument("--backend", choices=["gemini", "cloud"], default="gemini")
    p_dlg.add_argument("--model", default="gemini-3.8-flash-tts")
    p_dlg.add_argument(
        "--speaker",
        action="append",
        metavar="NAME=VOICE",
        help="Map a speaker name to a voice (repeatable).",
    )
    p_dlg.add_argument(
        "--speaker-style",
        action="append",
        metavar="NAME=STYLE",
        help="Default delivery style per speaker for Gemini TTS (repeatable).",
    )
    p_dlg.add_argument("--lang", default="en-US", help="Default language code (Cloud TTS).")
    p_dlg.add_argument("--rate", type=float, default=1.0, help="Speaking rate (Cloud TTS).")
    p_dlg.add_argument("--pitch", type=float, default=0.0, help="Pitch semitones (Cloud TTS).")
    p_dlg.add_argument("--pause-ms", type=int, default=350, help="Pause between turns in ms.")
    p_dlg.add_argument("--format", choices=["wav", "mp3"], default="wav")
    p_dlg.add_argument("-o", "--out", default=None, help="Output filename.")

    # --- voices ---
    p_voices = sub.add_parser("voices", help="List available voices.")
    p_voices.add_argument("--backend", choices=["gemini", "cloud"], default="gemini")
    p_voices.add_argument("--lang", default=None, help="Filter by BCP-47 language code (e.g. hi-IN).")
    p_voices.add_argument("--extended", action="store_true", help="Query live API voice catalog.")
    p_voices.add_argument("--search", default=None, help="Keyword search for extended voices.")

    # --- serve ---
    p_serve = sub.add_parser("serve", help="Start the local browser web UI.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    args = parser.parse_args()

    if args.command == "single":
        text = _read_text(args.text, args.file)
        voice = args.voice or ("Charon" if args.backend == "gemini" else "en-US-Neural2-F")
        meta = synthesize_single(
            text=text,
            backend=args.backend,
            voice=voice,
            style=args.style,
            model=args.model,
            language_code=args.lang,
            speaking_rate=args.rate,
            pitch=args.pitch,
            volume_gain_db=args.volume,
            use_ssml=args.ssml,
            output_format=args.format,
            custom_out=args.out,
            pause_ms=args.pause_ms,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))

    elif args.command == "dialogue":
        script = _read_text(args.text, args.file)
        speaker_voices = _parse_kv_pairs(args.speaker)
        speaker_styles = _parse_kv_pairs(args.speaker_style)
        meta = synthesize_dialogue(
            script=script,
            speaker_voices=speaker_voices,
            speaker_styles=speaker_styles,
            backend=args.backend,
            model=args.model,
            language_code=args.lang,
            speaking_rate=args.rate,
            pitch=args.pitch,
            output_format=args.format,
            custom_out=args.out,
            pause_ms=args.pause_ms,
        )
        print(json.dumps(meta, indent=2, ensure_ascii=False))

    elif args.command == "voices":
        if args.backend == "gemini":
            if args.extended:
                voices = list_gemini_extended_voices(
                    language_code=args.lang, search=args.search
                )
            else:
                voices = GEMINI_PREBUILT_VOICES
        else:
            voices = list_cloud_voices(args.lang) if args.extended else CLOUD_PRESET_VOICES
        print(json.dumps(voices, indent=2, ensure_ascii=False))

    elif args.command == "serve":
        from server import run_server

        run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
