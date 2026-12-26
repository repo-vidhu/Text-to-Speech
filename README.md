# Google TTS Studio

Local audio generating system supporting **both** Google TTS backends in one unified Python engine, with a **browser web UI** and a **CLI tool** for **single-narrator** and **multi-speaker dialogue** generation.

## Backends Supported

1. **Gemini TTS (`gemini-3.8-flash-tts` / `gemini-3.8-flash-lite-tts`)**
   - Uses `google-genai` pinned to `v1beta` Interactions API (required on `google-genai >= 3.0.0`).
   - Works with your Gemini AI Studio API key (`GEMINI_API_KEY`).
   - 30 curated prebuilt studio voices + Extended Voice Library lookup.
   - Style / tone control via `speech_metadata` and inline vocal tags (`<short pause>`, `<sigh>`, `<gasp>`, `<laugh>`).
   - Over 130 languages supported (including English, Hindi, Malayalam, etc.) with automatic language detection.
2. **Google Cloud Text-to-Speech API (`google-cloud-texttospeech`)**
   - Neural2 / WaveNet / Standard voices + **SSML** support.
   - Controls for language code, speaking rate (`0.25`–`4.0`), pitch (`-20` to `+20`), and volume gain.
   - Multi-speaker dialogue stitches each turn cleanly with configurable pause duration (`--pause-ms`).

## Quick Setup (macOS / Linux)

```bash
cd google_tts_studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and add at least one backend:
- **Gemini TTS:** set `GEMINI_API_KEY=...` (get one at https://aistudio.google.com/apikey).
- **Google Cloud TTS (optional):** set `GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json` **or** run `gcloud auth application-default login`.

*(Optional)* Install FFmpeg (`brew install ffmpeg`) if you want automatic MP3 export; WAV works out of the box with zero extra dependencies.

## 1. Launch the Local Web UI

```bash
python3 cli.py serve
```

Open `http://127.0.0.1:8080` in your browser. Every generated audio file is saved inside `outputs/` with a sidecar `.json` metadata file and appears in the History panel.

## 2. CLI Examples

### Single narrator (Gemini TTS)
```bash
python3 cli.py single -f examples/single_narration.txt \
  --backend gemini \
  --voice Charon \
  --style "calm documentary narrator" \
  --out intro.wav
```

### Single narrator (Google Cloud TTS + MP3)
```bash
python3 cli.py single "Welcome to our story." \
  --backend cloud \
  --lang en-IN \
  --voice en-IN-Neural2-B \
  --rate 0.95 \
  --format mp3
```

### Multi-speaker dialogue (Gemini TTS)
```bash
python3 cli.py dialogue -f examples/dialogue_sample.txt \
  --backend gemini \
  --speaker Narrator=Charon \
  --speaker Arjuna=Puck \
  --speaker Maya=Kore \
  --out scene_01.wav
```

### Multi-speaker dialogue (Google Cloud TTS)
```bash
python3 cli.py dialogue -f examples/dialogue_sample.txt \
  --backend cloud \
  --speaker Narrator=en-IN-Neural2-B \
  --speaker Arjuna=en-IN-Neural2-C \
  --speaker Maya=en-IN-Neural2-A \
  --pause-ms 400
```

### List voices
```bash
python3 cli.py voices --backend gemini
python3 cli.py voices --backend gemini --extended --lang hi-IN
python3 cli.py voices --backend cloud --extended --lang ml-IN
```

## Notes
- Long scripts are automatically split on paragraph/sentence boundaries (including Devanagari `।`) and stitched seamlessly back into one WAV/MP3.
- Do not commit `.env` or service-account JSON files to Git.
