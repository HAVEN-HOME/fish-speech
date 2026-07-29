# Minimal TTS UI

Small browser UI to test `POST /api/v1/haven/tts/synthesize` on a local Fish Speech server.

## 1) Start API server

From `fish-speech/`:

```bash
python tools/api_server.py --listen 127.0.0.1:8080
```

If you started with `--api-key`, enter the same key in the UI.

## 2) Serve this folder

### Option A: low-latency stream mode (recommended)

From `fish-speech/`:

```bash
python tools/minimal_tts_ui/server.py --host 0.0.0.0 --port 8787
```

This enables the `Stream (Low Latency)` button in the UI.

### Option B: static-only mode

From `fish-speech/`:

```bash
python -m http.server 8787 --directory tools/minimal_tts_ui
```

This mode only supports the regular `Synthesize` button.

Open:

http://127.0.0.1:8787

## Notes

- The page sends JSON with defaults (`wav`, `chunk_length=150`, `use_memory_cache=on`, `streaming=false`).
- Optional `reference_id` is supported.
- Health button checks `/api/v1/haven/tts/health` based on the API URL field.
- `Stream (Low Latency)` uses `streaming=true` via the local UI proxy server endpoint `/stream-tts`.

## Voice Cloning Quickstart (Felix)

Use this when you have a licensed/paid source voice sample and want a reusable clone.

### 1) Prepare a clean reference clip

- Recommended: 10 to 20 seconds
- Single speaker, minimal noise/reverb/music
- Keep the exact transcript of what is spoken

### 2) Add a persistent reference voice ID (one-time)

This creates `references/felix_paid/` on the server side.

```bash
curl -X POST "http://127.0.0.1:8080/api/v1/haven/tts/references/add?format=json" \
  -F "id=felix_paid" \
  -F "audio=@/absolute/path/to/felix_ref.wav" \
  -F "text=Exact transcript of felix_ref.wav"
```

### 3) Generate TTS with the cloned voice (API)

```bash
curl -X POST "http://127.0.0.1:8080/api/v1/haven/tts/synthesize" \
  -H "content-type: application/json" \
  -d '{"text":"Hello from Felix voice.","reference_id":"felix_paid","format":"wav"}' \
  --output felix_out.wav
```

### 4) Use it in the minimal UI

- Open the UI page
- Set `API URL` to your server, e.g. `http://10.0.1.2:8080/api/v1/haven/tts/synthesize`
- Set `Reference ID` to `felix_paid`
- Enter text and click `Synthesize`

### 5) Verify / manage references

List references:

```bash
curl "http://127.0.0.1:8080/api/v1/haven/tts/references/list?format=json"
```

Delete a reference:

```bash
curl -X DELETE "http://127.0.0.1:8080/api/v1/haven/tts/references/delete?format=json" \
  -H "content-type: application/json" \
  -d '{"reference_id":"felix_paid"}'
```
