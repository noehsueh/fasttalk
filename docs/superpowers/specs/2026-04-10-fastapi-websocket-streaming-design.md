# FastAPI + WebSocket Streaming Design

**Date:** 2026-04-10
**Goal:** Replace Gradio UI with FastAPI + WebSocket for lower-latency real-time audio-to-face streaming.

## Motivation

Gradio's streaming uses HTTP polling (~40ms round-trips), which adds meaningful latency on top of the pipeline's ~320ms first-packet target. WebSocket provides a persistent bidirectional connection, eliminating per-frame HTTP overhead.

## Architecture

```
FastAPI app
├── GET /                → serves static/index.html
├── GET /static/...      → serves JS/CSS assets
├── GET /videos/...      → serves rendered MP4s from demo/video/
└── WS  /ws              → streaming session
```

Model loading (FLAME, renderer, fasttalk model, style list) happens once at startup, same as current `streaming.py`. Pipeline classes (`AudioBuffer`, `FeatureGenerator`, `BlendshapeModel`, `OnlineRenderer`, `StreamingPipeline`, `LiveAudioSource`, `FileAudioSource`) are imported from `streaming.py` unchanged.

## File Structure

```
streaming_server.py      — FastAPI app, WebSocket handler, pipeline wiring
static/
  index.html             — frontend (HTML + inline JS/CSS, no build toolchain)
```

`streaming.py` is not modified.

## WebSocket Protocol

All communication over a single WebSocket. The binary/text frame distinction built into the WebSocket protocol separates control messages (JSON text) from data (binary).

### Client → Server

| Type | Format | Purpose |
|---|---|---|
| Init | JSON text: `{"type": "init", "style": "obama", "mode": "mic"}` | Select style, create pipeline |
| Audio chunk | Binary: 4-byte uint32 LE sample rate + PCM float32 samples | Mic audio streaming |
| File upload | JSON text: `{"type": "file", "filename": "test.wav"}` then binary: entire file bytes | File mode |
| Stop | JSON text: `{"type": "stop"}` | End current stream |

### Server → Client

| Type | Format | Purpose |
|---|---|---|
| Frame | Binary: JPEG bytes | Rendered face frame |
| Status | JSON text: `{"type": "status", "msg": "..."}` | Lifecycle events (`pipeline_started`, `stream_ended`) |
| Styles | JSON text: `{"type": "styles", "list": ["obama", ...]}` | Sent on connect |
| Video ready | JSON text: `{"type": "video_ready", "url": "/videos/file_stream.mp4"}` | File mode: downloadable MP4 |
| Error | JSON text: `{"type": "error", "msg": "..."}` | Error reporting |

## Session Lifecycle

### Mic Mode

1. Client connects to `/ws`
2. Server sends `{"type": "styles", "list": [...]}`
3. Client sends `{"type": "init", "style": "obama", "mode": "mic"}`
4. Server creates pipeline (`LiveAudioSource`, `AudioBuffer`, `FeatureGenerator`, `BlendshapeModel`, `OnlineRenderer`), starts producer + inference threads
5. Server sends `{"type": "status", "msg": "pipeline_started"}`
6. Server starts an async send-loop task that polls `image_queue` and sends JPEG binary frames
7. Client sends binary audio chunks (from `getUserMedia` + `AudioWorklet`)
8. Server pushes each chunk into `LiveAudioSource.push_chunk()`
9. Client sends `{"type": "stop"}` or disconnects
10. Server calls `pipeline.stop()`, cleans up

### File Mode

1-2. Same as mic mode
3. Client sends `{"type": "init", "style": "obama", "mode": "file"}`
4. Client sends `{"type": "file", "filename": "test.wav"}` then binary file bytes
5. Server saves binary to a temp file, creates pipeline with `FileAudioSource`
6. Server starts pipeline, async send-loop streams JPEG frames back
7. Frames are also saved to disk as PNGs for video assembly
8. After stream ends, server runs `build_video_from_frames()` (ffmpeg)
9. Server sends `{"type": "video_ready", "url": "/videos/..."}`
10. Cleanup (delete temp frames dir)

## Concurrency Model

- **Producer thread + inference/render thread**: unchanged from `streaming.py`, CPU/GPU-bound work stays in threads
- **WebSocket send loop**: an `asyncio.Task` created per session. Uses `asyncio.get_event_loop().run_in_executor(None, image_queue.get, timeout)` to avoid blocking the async event loop on the synchronous `queue.Queue.get()`
- **WebSocket receive loop**: the main `websocket_endpoint` coroutine. Receives messages, dispatches to handler. For binary audio chunks, calls `LiveAudioSource.push_chunk()` directly (fast, non-blocking)
- One pipeline instance per WebSocket connection. No shared mutable state between connections.

## Frontend

Single `index.html` with inline JS and minimal CSS. No frameworks, no build step.

### Layout

```
┌─────────────────────────────────────┐
│  fasTTalk Live                      │
│  [Style dropdown]                   │
│  ┌─── Mic Tab ──┬── File Tab ───┐   │
│  │  [Record]    │  [Upload]     │   │
│  │              │  [Stream]     │   │
│  │              │  [ ] RT pace  │   │
│  └──────────────┴───────────────┘   │
│  ┌──────────────────────────────┐   │
│  │     <canvas> for frames      │   │
│  └──────────────────────────────┘   │
│  [Download MP4]  (file mode only)   │
└─────────────────────────────────────┘
```

### Browser APIs

- **Mic capture**: `navigator.mediaDevices.getUserMedia({audio: true})` → `AudioWorklet` that buffers ~40ms chunks of float32 PCM, posts to main thread
- **WebSocket**: single `new WebSocket(url)`. Binary messages → `createImageBitmap(blob)` → draw to `<canvas>`. Text messages → JSON parse, handle status/styles/video_ready
- **File upload**: `FileReader.readAsArrayBuffer()` → send metadata JSON then binary over WebSocket
- **Audio binary format**: 4-byte uint32 LE sample rate prefix, then float32 PCM samples

### Frame rendering

Binary JPEG messages are decoded and drawn to a `<canvas>` element using:
```js
const blob = new Blob([data], {type: 'image/jpeg'});
const bitmap = await createImageBitmap(blob);
ctx.drawImage(bitmap, 0, 0);
```

## Unchanged Components

These are imported from `streaming.py` as-is:
- `AudioSource`, `FileAudioSource`, `LiveAudioSource`
- `AudioBuffer`
- `FeatureGenerator`
- `BlendshapeModel`
- `OnlineRenderer`
- `StreamingPipeline`
- `build_video_from_frames`
- `save_frame_png`
- `FLAME_MODEL`, `FACE_RENDERER`, `load_flame_and_renderer()`
- All streaming constants

## What Gets Replaced

- `main_gradio()` and all Gradio-specific code (`on_audio_stream`, `apply_style`, `run_file_stream`, `process_audio_after_recording`) — these are NOT modified or deleted, they just aren't used by the new server
- The `gradio` dependency is not needed by `streaming_server.py`
