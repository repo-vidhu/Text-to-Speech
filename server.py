#!/usr/bin/env python3
"""Lightweight local web server for Google TTS Studio (zero web-framework dependencies)."""

from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from script_parser import parse_dialogue_script
from tts_engine import (
    CLOUD_PRESET_VOICES,
    DEFAULT_OUTPUT_DIR,
    GEMINI_MODELS,
    GEMINI_PREBUILT_VOICES,
    delete_history_item,
    get_backend_status,
    list_cloud_voices,
    list_gemini_extended_voices,
    list_history,
    synthesize_dialogue,
    synthesize_single,
)

STATIC_DIR = Path(__file__).parent / "static"


class TTSStudioHandler(BaseHTTPRequestHandler):
    output_dir: Path = DEFAULT_OUTPUT_DIR

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"[TTS Studio] {self.address_string()} - {format % args}")

    def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            index = STATIC_DIR / "index.html"
            if not index.exists():
                self._send_json({"error": "UI file not found."}, HTTPStatus.NOT_FOUND)
                return
            raw = index.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if path == "/api/config":
            self._send_json(
                {
                    "status": get_backend_status(),
                    "gemini_models": GEMINI_MODELS,
                    "gemini_voices": GEMINI_PREBUILT_VOICES,
                    "cloud_preset_voices": CLOUD_PRESET_VOICES,
                }
            )
            return

        if path == "/api/history":
            self._send_json({"items": list_history(self.output_dir)})
            return

        if path == "/api/voices/cloud":
            qs = parse_qs(parsed.query)
            lang = (qs.get("lang") or [None])[0]
            try:
                voices = list_cloud_voices(lang)
                self._send_json({"voices": voices})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path == "/api/voices/gemini":
            qs = parse_qs(parsed.query)
            lang = (qs.get("lang") or [None])[0]
            search = (qs.get("search") or [None])[0]
            try:
                voices = list_gemini_extended_voices(language_code=lang, search=search)
                self._send_json({"voices": voices})
            except Exception as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            return

        if path.startswith("/outputs/"):
            filename = Path(path.removeprefix("/outputs/")).name
            target = (self.output_dir / filename).resolve()
            if target.parent != self.output_dir.resolve() or not target.exists():
                self._send_json({"error": "File not found."}, HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(target.name)
            raw = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(raw)
            return

        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        try:
            body = self._read_json()

            if path == "/api/parse-dialogue":
                turns = [t.to_dict() for t in parse_dialogue_script(body.get("script", ""))]
                self._send_json({"turns": turns})
                return

            if path == "/api/generate/single":
                meta = synthesize_single(
                    text=body.get("text", ""),
                    backend=body.get("backend", "gemini"),
                    voice=body.get("voice", "Charon"),
                    style=body.get("style", ""),
                    model=body.get("model", "gemini-3.8-flash-tts"),
                    language_code=body.get("language_code", "en-US"),
                    speaking_rate=float(body.get("speaking_rate", 1.0)),
                    pitch=float(body.get("pitch", 0.0)),
                    volume_gain_db=float(body.get("volume_gain_db", 0.0)),
                    use_ssml=bool(body.get("use_ssml", False)),
                    output_format=body.get("output_format", "wav"),
                    output_dir=self.output_dir,
                    custom_out=body.get("custom_out") or None,
                    pause_ms=int(body.get("pause_ms", 250)),
                )
                self._send_json({"result": meta, "url": f"/outputs/{meta['file']}"})
                return

            if path == "/api/generate/dialogue":
                meta = synthesize_dialogue(
                    script=body.get("script", ""),
                    speaker_voices=body.get("speaker_voices", {}),
                    speaker_styles=body.get("speaker_styles", {}),
                    backend=body.get("backend", "gemini"),
                    model=body.get("model", "gemini-3.8-flash-tts"),
                    language_code=body.get("language_code", "en-US"),
                    speaking_rate=float(body.get("speaking_rate", 1.0)),
                    pitch=float(body.get("pitch", 0.0)),
                    output_format=body.get("output_format", "wav"),
                    output_dir=self.output_dir,
                    custom_out=body.get("custom_out") or None,
                    pause_ms=int(body.get("pause_ms", 350)),
                )
                self._send_json({"result": meta, "url": f"/outputs/{meta['file']}"})
                return

            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)

    def do_DELETE(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path.startswith("/api/history/"):
            filename = path.removeprefix("/api/history/")
            deleted = delete_history_item(filename, self.output_dir)
            if deleted:
                self._send_json({"deleted": True})
            else:
                self._send_json({"error": "File not found."}, HTTPStatus.NOT_FOUND)
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)


def run_server(host: str | None = None, port: int | None = None) -> None:
    bind_host = host or os.getenv("TTS_STUDIO_HOST", "127.0.0.1")
    bind_port = int(port or os.getenv("TTS_STUDIO_PORT", "8080"))
    server = ThreadingHTTPServer((bind_host, bind_port), TTSStudioHandler)
    print(f"Google TTS Studio running at http://{bind_host}:{bind_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    run_server()
