# FastAPI + WebSocket Streaming Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Gradio UI with a FastAPI + WebSocket server and minimal HTML frontend for lower-latency real-time audio-to-face streaming.

**Architecture:** A single FastAPI app (`streaming_server.py`) exposes one WebSocket endpoint (`/ws`) and serves a static HTML frontend. The existing pipeline classes from `streaming.py` are imported unchanged. Each WebSocket connection creates its own pipeline instance. An async send-loop reads rendered frames from `image_queue` and sends them as JPEG binary over the WebSocket.

**Tech Stack:** FastAPI, uvicorn, WebSocket (starlette), OpenCV (JPEG encoding), vanilla HTML/JS frontend

**Spec:** `docs/superpowers/specs/2026-04-10-fastapi-websocket-streaming-design.md`

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `streaming_server.py` | Create | FastAPI app: WebSocket handler, pipeline lifecycle, JPEG encoding, static/video file serving |
| `static/index.html` | Create | Browser frontend: mic capture via AudioWorklet, file upload, WebSocket client, canvas rendering |
| `tests/test_websocket_server.py` | Create | Integration tests for WebSocket protocol using FastAPI TestClient |

`streaming.py` is **not modified**.

---

### Task 1: FastAPI app skeleton with WebSocket echo

**Files:**
- Create: `streaming_server.py`
- Create: `tests/test_websocket_server.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_websocket_server.py`:

```python
"""Tests for the FastAPI WebSocket streaming server."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pytest
from fastapi.testclient import TestClient
from streaming_server import app


def test_websocket_connects_and_receives_styles():
    """On connect, server should send a styles message."""
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        data = ws.receive_text()
        msg = json.loads(data)
        assert msg["type"] == "styles"
        assert isinstance(msg["list"], list)
        assert len(msg["list"]) > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py::test_websocket_connects_and_receives_styles -v`
Expected: FAIL — `streaming_server` module does not exist yet.

- [ ] **Step 3: Write minimal implementation**

Create `streaming_server.py`:

```python
#!/usr/bin/env python
"""
FastAPI + WebSocket server for real-time audio-to-face streaming.

Replaces the Gradio UI from streaming.py with a lower-latency WebSocket interface.
Pipeline classes are imported from streaming.py unchanged.
"""

import os
import json

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# ── Styles (loaded once at startup, no GPU needed) ──────────────
STYLE_DIR = "demo/styles"
STYLE_LIST = sorted(f[:-4] for f in os.listdir(STYLE_DIR) if f.endswith(".npz"))

# ── FastAPI app ─────────────────────────────────────────────────
app = FastAPI(title="fasTTalk WebSocket Server")

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
os.makedirs(STATIC_DIR, exist_ok=True)

VIDEO_DIR = "demo/video"
os.makedirs(VIDEO_DIR, exist_ok=True)

app.mount("/videos", StaticFiles(directory=VIDEO_DIR), name="videos")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    await ws.send_text(json.dumps({"type": "styles", "list": STYLE_LIST}))

    try:
        while True:
            data = await ws.receive_text()
            msg = json.loads(data)
            if msg.get("type") == "stop":
                break
    except WebSocketDisconnect:
        pass
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py::test_websocket_connects_and_receives_styles -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add streaming_server.py tests/test_websocket_server.py
git commit -m "feat: add FastAPI app skeleton with WebSocket styles handshake"
```

---

### Task 2: Model loading and pipeline factory

**Files:**
- Modify: `streaming_server.py`

This task adds model loading at startup and a helper function that creates a pipeline for a given style and mode, keeping the WebSocket handler thin.

- [ ] **Step 1: Add model loading and pipeline factory**

Add the following to `streaming_server.py` after the `STYLE_LIST` block and before the `app` definition:

```python
import queue
import struct
import asyncio
import tempfile
import shutil
import time

import numpy as np
import torch
import cv2
from types import SimpleNamespace
import yaml

def flat_yaml(path):
    raw = yaml.safe_load(open(path))
    return SimpleNamespace(**{k: v for sec in raw.values() if isinstance(sec, dict) for k, v in sec.items()})

# ── Model loading (once at startup) ────────────────────────────
from streaming import (
    DEVICE, FPS, STREAM_OUT_DIR,
    LiveAudioSource, FileAudioSource, AudioBuffer,
    FeatureGenerator, BlendshapeModel, OnlineRenderer,
    StreamingPipeline, build_video_from_frames, save_frame_png,
)
from models import get_model
from base.baseTrainer import load_state_dict

print("[Server] Loading fasttalk model...")
_cfg = flat_yaml("config/joint_data/demo.yaml")
_fasttalk_model = get_model(_cfg).to(DEVICE)
_ckpt = torch.load(_cfg.model_path, map_location="cpu")
load_state_dict(_fasttalk_model, _ckpt["state_dict"], strict=False)
_fasttalk_model.eval()
print("[Server] Model loaded.")


def create_pipeline(style_name: str, mode: str):
    """
    Create a streaming pipeline for the given style.

    Returns:
        dict with keys: pipeline, audio_source, image_queue
    """
    style_fp = os.path.join(STYLE_DIR, style_name + ".npz")
    style_t = torch.load(style_fp, map_location=DEVICE)

    if mode == "mic":
        audio_source = LiveAudioSource(chunk_ms=40)
    else:
        raise ValueError(f"Use create_file_pipeline for file mode")

    audio_buffer = AudioBuffer(chunk_ms=40, max_duration_ms=5000)
    feature_generator = FeatureGenerator(device=str(DEVICE))

    bs_model = BlendshapeModel(_fasttalk_model, style_t)
    feature_generator.audio_encoder = bs_model.model.audio_encoder

    image_queue = queue.Queue()
    renderer = OnlineRenderer(image_queue)

    pipeline = StreamingPipeline(
        audio_source, audio_buffer, feature_generator, bs_model, renderer,
    )

    return {
        "pipeline": pipeline,
        "audio_source": audio_source,
        "image_queue": image_queue,
    }


def create_file_pipeline(style_name: str, audio_path: str):
    """Create a pipeline for file-mode streaming."""
    style_fp = os.path.join(STYLE_DIR, style_name + ".npz")
    style_t = torch.load(style_fp, map_location=DEVICE)

    audio_source = FileAudioSource(audio_path, chunk_ms=40)
    audio_buffer = AudioBuffer(chunk_ms=40, max_duration_ms=5000)
    feature_generator = FeatureGenerator(device=str(DEVICE))

    bs_model = BlendshapeModel(_fasttalk_model, style_t)
    feature_generator.audio_encoder = bs_model.model.audio_encoder

    image_queue = queue.Queue()
    renderer = OnlineRenderer(image_queue)

    pipeline = StreamingPipeline(
        audio_source, audio_buffer, feature_generator, bs_model, renderer,
    )

    return {
        "pipeline": pipeline,
        "audio_source": audio_source,
        "image_queue": image_queue,
    }
```

- [ ] **Step 2: Verify import works**

Run: `conda run -n fasttalk python -c "from streaming_server import create_pipeline; print('OK')"`
Expected: prints `OK` (model loading logs will appear, then OK).

- [ ] **Step 3: Commit**

```bash
git add streaming_server.py
git commit -m "feat: add model loading and pipeline factory functions"
```

---

### Task 3: WebSocket mic-mode streaming

**Files:**
- Modify: `streaming_server.py`
- Modify: `tests/test_websocket_server.py`

This task implements the core mic-mode flow: client sends init, then binary audio chunks; server creates pipeline, starts a send-loop that pushes JPEG frames back.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_websocket_server.py`:

```python
import struct
import numpy as np


def test_mic_mode_init_starts_pipeline():
    """After init with mode=mic, server should send pipeline_started status."""
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        # Receive styles
        ws.receive_text()

        # Send init
        ws.send_text(json.dumps({
            "type": "init",
            "style": _get_first_style(),
            "mode": "mic",
        }))

        # Should get pipeline_started
        data = ws.receive_text()
        msg = json.loads(data)
        assert msg["type"] == "status"
        assert msg["msg"] == "pipeline_started"

        # Send stop
        ws.send_text(json.dumps({"type": "stop"}))


def _get_first_style():
    from streaming_server import STYLE_LIST
    return STYLE_LIST[0]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py::test_mic_mode_init_starts_pipeline -v`
Expected: FAIL — init message is not handled yet.

- [ ] **Step 3: Implement the full WebSocket handler**

Replace the `websocket_endpoint` function in `streaming_server.py` with:

```python
def encode_jpeg(img_np: np.ndarray, quality: int = 80) -> bytes:
    """Encode an RGB uint8 numpy image to JPEG bytes."""
    bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
    _, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


async def _send_loop(ws: WebSocket, image_queue: queue.Queue, stop_event: asyncio.Event):
    """Async loop: pull frames from image_queue, JPEG-encode, send as binary."""
    loop = asyncio.get_event_loop()
    while not stop_event.is_set():
        try:
            img = await loop.run_in_executor(None, image_queue.get, True, 0.5)
        except queue.Empty:
            continue
        if img is None:
            break
        jpeg_bytes = encode_jpeg(img)
        try:
            await ws.send_bytes(jpeg_bytes)
        except Exception:
            break
    await ws.send_text(json.dumps({"type": "status", "msg": "stream_ended"}))


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    await ws.send_text(json.dumps({"type": "styles", "list": STYLE_LIST}))

    session = None
    send_task = None
    stop_event = asyncio.Event()

    try:
        while True:
            message = await ws.receive()

            if message["type"] == "websocket.disconnect":
                break

            # Binary message = audio chunk
            if "bytes" in message and message["bytes"]:
                raw = message["bytes"]
                if session and session.get("mode") == "mic":
                    sr = struct.unpack("<I", raw[:4])[0]
                    samples = np.frombuffer(raw[4:], dtype=np.float32)
                    audio_source = session["audio_source"]
                    audio_source.push_chunk(samples, sr)
                continue

            # Text message = JSON control
            if "text" in message and message["text"]:
                msg = json.loads(message["text"])
                msg_type = msg.get("type")

                if msg_type == "init":
                    # Clean up any existing session
                    if session:
                        session["pipeline"].stop()
                        if send_task:
                            stop_event.set()
                            await send_task
                        stop_event = asyncio.Event()

                    style = msg["style"]
                    mode = msg["mode"]

                    if mode == "mic":
                        session = create_pipeline(style, "mic")
                        session["mode"] = "mic"
                        session["pipeline"].start_non_blocking()
                        send_task = asyncio.create_task(
                            _send_loop(ws, session["image_queue"], stop_event)
                        )
                        await ws.send_text(json.dumps({
                            "type": "status", "msg": "pipeline_started",
                        }))

                    elif mode == "file":
                        session = {"mode": "file", "style": style}
                        await ws.send_text(json.dumps({
                            "type": "status", "msg": "awaiting_file",
                        }))

                elif msg_type == "file" and session and session.get("mode") == "file":
                    session["filename"] = msg.get("filename", "upload.wav")
                    session["awaiting_file_bytes"] = True

                elif msg_type == "stop":
                    break

    except WebSocketDisconnect:
        pass
    finally:
        stop_event.set()
        if send_task:
            send_task.cancel()
            try:
                await send_task
            except asyncio.CancelledError:
                pass
        if session and "pipeline" in session:
            session["pipeline"].stop()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py -v`
Expected: both tests PASS.

- [ ] **Step 5: Commit**

```bash
git add streaming_server.py tests/test_websocket_server.py
git commit -m "feat: implement WebSocket mic-mode streaming with JPEG send loop"
```

---

### Task 4: WebSocket file-mode streaming with MP4 assembly

**Files:**
- Modify: `streaming_server.py`
- Modify: `tests/test_websocket_server.py`

File mode: client sends init with `mode: "file"`, then a `{"type": "file"}` JSON message, then binary file bytes. Server saves to temp, runs pipeline, streams frames back, assembles MP4, sends `video_ready`.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_websocket_server.py`:

```python
import os
import librosa
import soundfile as sf


def _get_test_audio_path():
    """Find or create a short test wav file."""
    audio_dir = "demo/audio"
    if os.path.isdir(audio_dir):
        for f in os.listdir(audio_dir):
            if f.endswith(".wav"):
                return os.path.join(audio_dir, f)
    # Fallback: create a 1-second sine wave
    tmp = "/tmp/test_ws_audio.wav"
    sr = 16000
    t = np.linspace(0, 1, sr, dtype=np.float32)
    sf.write(tmp, np.sin(2 * np.pi * 440 * t), sr)
    return tmp


def test_file_mode_streams_frames_and_produces_video():
    """File mode should stream JPEG frames and then send video_ready."""
    audio_path = _get_test_audio_path()
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()

    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        # Receive styles
        ws.receive_text()

        # Init file mode
        ws.send_text(json.dumps({
            "type": "init",
            "style": _get_first_style(),
            "mode": "file",
        }))
        data = ws.receive_text()
        msg = json.loads(data)
        assert msg["type"] == "status"
        assert msg["msg"] == "awaiting_file"

        # Send file metadata then bytes
        ws.send_text(json.dumps({
            "type": "file",
            "filename": os.path.basename(audio_path),
        }))
        ws.send_bytes(audio_bytes)

        # Collect frames
        frames_received = 0
        video_url = None
        while True:
            try:
                message = ws.receive()
            except Exception:
                break
            if isinstance(message, bytes) or (isinstance(message, dict) and message.get("bytes")):
                frames_received += 1
            elif isinstance(message, str) or (isinstance(message, dict) and message.get("text")):
                text = message if isinstance(message, str) else message["text"]
                m = json.loads(text)
                if m["type"] == "video_ready":
                    video_url = m["url"]
                    break
                elif m["type"] == "status" and m["msg"] == "stream_ended":
                    continue

        assert frames_received > 0, "Should have received at least one JPEG frame"
        assert video_url is not None, "Should have received video_ready message"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py::test_file_mode_streams_frames_and_produces_video -v`
Expected: FAIL — file binary handling not implemented yet.

- [ ] **Step 3: Implement file-mode handling**

In `streaming_server.py`, in the `websocket_endpoint` function, add handling for file binary data. Replace the binary message handling block to support both mic and file modes:

```python
            # Binary message
            if "bytes" in message and message["bytes"]:
                raw = message["bytes"]

                # File mode: receiving file bytes
                if (session and session.get("mode") == "file"
                        and session.get("awaiting_file_bytes")):
                    session["awaiting_file_bytes"] = False
                    # Save to temp file
                    tmp_dir = tempfile.mkdtemp(prefix="fasttalk_upload_")
                    tmp_audio = os.path.join(tmp_dir, session.get("filename", "upload.wav"))
                    with open(tmp_audio, "wb") as f:
                        f.write(raw)

                    # Create file pipeline and run it
                    file_session = create_file_pipeline(session["style"], tmp_audio)
                    session.update(file_session)
                    session["tmp_dir"] = tmp_dir
                    session["tmp_audio"] = tmp_audio
                    session["pipeline"].start_non_blocking()

                    # Start send loop with frame saving for MP4 assembly
                    frame_dir = tempfile.mkdtemp(prefix="fasttalk_frames_")
                    session["frame_dir"] = frame_dir

                    send_task = asyncio.create_task(
                        _send_loop_with_save(
                            ws, session["image_queue"], stop_event,
                            frame_dir, tmp_audio, session.get("filename", "output"),
                        )
                    )
                    continue

                # Mic mode: audio chunk
                if session and session.get("mode") == "mic":
                    sr = struct.unpack("<I", raw[:4])[0]
                    samples = np.frombuffer(raw[4:], dtype=np.float32)
                    session["audio_source"].push_chunk(samples, sr)
                continue
```

Add the `_send_loop_with_save` function before `websocket_endpoint`:

```python
async def _send_loop_with_save(
    ws: WebSocket,
    image_queue: queue.Queue,
    stop_event: asyncio.Event,
    frame_dir: str,
    audio_path: str,
    filename_base: str,
):
    """Send loop that also saves frames to disk for MP4 assembly."""
    loop = asyncio.get_event_loop()
    frame_count = 0
    try:
        while not stop_event.is_set():
            try:
                img = await loop.run_in_executor(None, image_queue.get, True, 0.5)
            except queue.Empty:
                continue
            if img is None:
                break
            # Save frame
            save_frame_png(img, os.path.join(frame_dir, f"{frame_count:06d}.png"))
            frame_count += 1
            # Send JPEG
            jpeg_bytes = encode_jpeg(img)
            try:
                await ws.send_bytes(jpeg_bytes)
            except Exception:
                break

        await ws.send_text(json.dumps({"type": "status", "msg": "stream_ended"}))

        # Assemble MP4
        if frame_count > 0:
            base_name = os.path.splitext(filename_base)[0]
            out_path = os.path.join(STREAM_OUT_DIR, f"{base_name}_stream.mp4")
            try:
                await loop.run_in_executor(
                    None, build_video_from_frames, frame_dir, audio_path, FPS, out_path,
                )
                await ws.send_text(json.dumps({
                    "type": "video_ready",
                    "url": f"/videos/{os.path.basename(out_path)}",
                }))
            except Exception as e:
                await ws.send_text(json.dumps({
                    "type": "error", "msg": f"Video assembly failed: {e}",
                }))
    finally:
        shutil.rmtree(frame_dir, ignore_errors=True)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py -v`
Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add streaming_server.py tests/test_websocket_server.py
git commit -m "feat: implement file-mode streaming with MP4 assembly"
```

---

### Task 5: HTML frontend — layout and WebSocket connection

**Files:**
- Create: `static/index.html`

This task creates the full HTML frontend with tab switching, style dropdown, WebSocket connection, and canvas rendering. Mic capture and file upload are wired in subsequent steps within this same file.

- [ ] **Step 1: Create the frontend**

Create `static/index.html`:

```html
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>fasTTalk Live</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #1a1a2e; color: #eee; padding: 20px; }
  h1 { margin-bottom: 16px; }
  .controls { margin-bottom: 16px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }
  select, button, input[type="file"] {
    padding: 8px 14px; border-radius: 6px; border: 1px solid #444;
    background: #2a2a4a; color: #eee; font-size: 14px; cursor: pointer;
  }
  button:disabled { opacity: 0.4; cursor: not-allowed; }
  button.active { background: #e74c3c; border-color: #e74c3c; }
  .tabs { display: flex; gap: 0; margin-bottom: 12px; }
  .tab { padding: 8px 20px; cursor: pointer; background: #2a2a4a; border: 1px solid #444; }
  .tab.active { background: #3a3a6a; border-bottom-color: #3a3a6a; }
  .tab-content { display: none; }
  .tab-content.active { display: block; }
  .panel { display: flex; gap: 20px; flex-wrap: wrap; }
  .panel-left { min-width: 250px; }
  .panel-right { flex: 1; min-width: 300px; }
  canvas { background: #000; border-radius: 8px; max-width: 100%; }
  label { display: flex; align-items: center; gap: 6px; font-size: 14px; margin-top: 8px; }
  #status { margin-top: 12px; font-size: 13px; color: #aaa; }
  #download-section { margin-top: 12px; display: none; }
  #download-section a { color: #5dade2; }
</style>
</head>
<body>

<h1>fasTTalk Live</h1>

<div class="controls">
  <label>Style:
    <select id="style-select"><option>Loading...</option></select>
  </label>
</div>

<div class="tabs">
  <div class="tab active" data-tab="mic">Microphone</div>
  <div class="tab" data-tab="file">File</div>
</div>

<div id="tab-mic" class="tab-content active">
  <div class="panel">
    <div class="panel-left">
      <button id="mic-btn" disabled>Start Recording</button>
    </div>
  </div>
</div>

<div id="tab-file" class="tab-content">
  <div class="panel">
    <div class="panel-left">
      <input type="file" id="file-input" accept="audio/*">
      <button id="file-stream-btn" disabled>Stream File</button>
      <label><input type="checkbox" id="rt-pacing" checked> Real-time pacing</label>
    </div>
  </div>
</div>

<div class="panel-right">
  <canvas id="canvas" width="512" height="512"></canvas>
</div>

<div id="status">Connecting...</div>
<div id="download-section">
  <a id="download-link" href="#" target="_blank">Download MP4</a>
</div>

<script>
// ── State ──────────────────────────────────────────────────────
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const statusEl = document.getElementById('status');
const styleSelect = document.getElementById('style-select');
const micBtn = document.getElementById('mic-btn');
const fileInput = document.getElementById('file-input');
const fileStreamBtn = document.getElementById('file-stream-btn');
const downloadSection = document.getElementById('download-section');
const downloadLink = document.getElementById('download-link');

let ws = null;
let micStream = null;
let audioContext = null;
let workletNode = null;
let recording = false;

function setStatus(msg) { statusEl.textContent = msg; }

// ── Tabs ───────────────────────────────────────────────────────
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
  });
});

// ── WebSocket ──────────────────────────────────────────────────
function connect() {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/ws`);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    setStatus('Connected');
    micBtn.disabled = false;
    fileStreamBtn.disabled = false;
  };

  ws.onclose = () => {
    setStatus('Disconnected');
    micBtn.disabled = true;
    fileStreamBtn.disabled = true;
    setTimeout(connect, 2000);
  };

  ws.onmessage = async (event) => {
    if (event.data instanceof ArrayBuffer) {
      // Binary = JPEG frame
      const blob = new Blob([event.data], { type: 'image/jpeg' });
      const bitmap = await createImageBitmap(blob);
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
    } else {
      // Text = JSON control message
      const msg = JSON.parse(event.data);
      if (msg.type === 'styles') {
        styleSelect.innerHTML = '';
        msg.list.forEach(s => {
          const opt = document.createElement('option');
          opt.value = s; opt.textContent = s;
          styleSelect.appendChild(opt);
        });
      } else if (msg.type === 'status') {
        setStatus(msg.msg);
      } else if (msg.type === 'video_ready') {
        downloadSection.style.display = 'block';
        downloadLink.href = msg.url;
        setStatus('Video ready');
      } else if (msg.type === 'error') {
        setStatus('Error: ' + msg.msg);
      }
    }
  };
}

// ── Mic Mode ───────────────────────────────────────────────────
micBtn.addEventListener('click', async () => {
  if (!recording) {
    recording = true;
    micBtn.textContent = 'Stop Recording';
    micBtn.classList.add('active');
    downloadSection.style.display = 'none';

    ws.send(JSON.stringify({
      type: 'init',
      style: styleSelect.value,
      mode: 'mic',
    }));

    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    audioContext = new AudioContext();
    const source = audioContext.createMediaStreamSource(micStream);

    // AudioWorklet for chunked capture
    await audioContext.audioWorklet.addModule('/static/audio-processor.js');
    workletNode = new AudioWorkletNode(audioContext, 'audio-chunk-processor');
    workletNode.port.onmessage = (e) => {
      if (!recording || ws.readyState !== WebSocket.OPEN) return;
      const float32 = e.data;
      // Prepend 4-byte sample rate header
      const header = new Uint8Array(4);
      new DataView(header.buffer).setUint32(0, audioContext.sampleRate, true);
      const payload = new Uint8Array(header.length + float32.byteLength);
      payload.set(header, 0);
      payload.set(new Uint8Array(float32.buffer), 4);
      ws.send(payload.buffer);
    };
    source.connect(workletNode);
    workletNode.connect(audioContext.destination);

  } else {
    recording = false;
    micBtn.textContent = 'Start Recording';
    micBtn.classList.remove('active');

    if (workletNode) { workletNode.disconnect(); workletNode = null; }
    if (micStream) { micStream.getTracks().forEach(t => t.stop()); micStream = null; }
    if (audioContext) { audioContext.close(); audioContext = null; }

    ws.send(JSON.stringify({ type: 'stop' }));
  }
});

// ── File Mode ──────────────────────────────────────────────────
fileStreamBtn.addEventListener('click', async () => {
  const file = fileInput.files[0];
  if (!file) { setStatus('Select a file first'); return; }

  fileStreamBtn.disabled = true;
  downloadSection.style.display = 'none';

  ws.send(JSON.stringify({
    type: 'init',
    style: styleSelect.value,
    mode: 'file',
  }));

  // Wait briefly for server to be ready (awaiting_file status)
  await new Promise(r => setTimeout(r, 100));

  ws.send(JSON.stringify({ type: 'file', filename: file.name }));

  const arrayBuf = await file.arrayBuffer();
  ws.send(arrayBuf);

  setStatus('Streaming file...');
  fileStreamBtn.disabled = false;
});

// ── Init ───────────────────────────────────────────────────────
connect();
</script>
</body>
</html>
```

- [ ] **Step 2: Verify the file is served**

Run: `conda run -n fasttalk python -c "
from fastapi.testclient import TestClient
from streaming_server import app
c = TestClient(app)
r = c.get('/')
print(r.status_code, len(r.content))
"`
Expected: `200` and a nonzero content length.

- [ ] **Step 3: Commit**

```bash
git add static/index.html
git commit -m "feat: add HTML frontend with WebSocket client, mic and file modes"
```

---

### Task 6: AudioWorklet processor for mic chunking

**Files:**
- Create: `static/audio-processor.js`

The AudioWorklet runs in a separate thread in the browser, buffering audio into ~40ms chunks of float32 PCM.

- [ ] **Step 1: Create the AudioWorklet processor**

Create `static/audio-processor.js`:

```javascript
/**
 * AudioWorklet processor that buffers audio into ~40ms chunks.
 * Posts Float32Array chunks to the main thread via port.postMessage.
 */
class AudioChunkProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // Buffer targeting ~40ms at whatever sample rate the context uses.
    // At 48kHz: 1920 samples. At 44.1kHz: 1764 samples.
    this.targetSamples = Math.round(sampleRate * 0.04);
    this.buffer = new Float32Array(this.targetSamples);
    this.pos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channel = input[0]; // mono, 128 samples per call

    let offset = 0;
    while (offset < channel.length) {
      const remaining = this.targetSamples - this.pos;
      const toCopy = Math.min(remaining, channel.length - offset);
      this.buffer.set(channel.subarray(offset, offset + toCopy), this.pos);
      this.pos += toCopy;
      offset += toCopy;

      if (this.pos >= this.targetSamples) {
        // Send a copy of the buffer
        this.port.postMessage(new Float32Array(this.buffer));
        this.pos = 0;
      }
    }
    return true;
  }
}

registerProcessor('audio-chunk-processor', AudioChunkProcessor);
```

- [ ] **Step 2: Verify static serving**

Run: `conda run -n fasttalk python -c "
from fastapi.testclient import TestClient
from streaming_server import app
c = TestClient(app)
r = c.get('/static/audio-processor.js')
print(r.status_code, 'AudioChunkProcessor' in r.text)
"`
Expected: `200 True`

- [ ] **Step 3: Commit**

```bash
git add static/audio-processor.js
git commit -m "feat: add AudioWorklet processor for 40ms mic chunk capture"
```

---

### Task 7: Add uvicorn entrypoint

**Files:**
- Modify: `streaming_server.py`

- [ ] **Step 1: Add __main__ block**

Add at the bottom of `streaming_server.py`:

```python
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

- [ ] **Step 2: Verify server starts**

Run: `conda run -n fasttalk timeout 30 python streaming_server.py &`
Wait for "Uvicorn running" in output, then `kill %1`.
Expected: server starts and binds to port 8000.

- [ ] **Step 3: Run full test suite**

Run: `conda run -n fasttalk python -m pytest tests/test_websocket_server.py -v`
Expected: all tests PASS.

- [ ] **Step 4: Commit**

```bash
git add streaming_server.py
git commit -m "feat: add uvicorn entrypoint for streaming server"
```

---

### Task 8: End-to-end manual test

**Files:** None (manual verification)

- [ ] **Step 1: Start the server**

Run: `conda run -n fasttalk python streaming_server.py`
Expected: model loading logs, then `Uvicorn running on http://0.0.0.0:8000`.

- [ ] **Step 2: Test file mode in browser**

Open `http://localhost:8000` in a browser. Select a style. Switch to File tab. Upload a .wav file. Click "Stream File". Verify:
- JPEG frames appear on the canvas
- "Video ready" status and download link appear after streaming

- [ ] **Step 3: Test mic mode in browser**

Switch to Mic tab. Click "Start Recording". Speak into the mic. Verify:
- Frames appear on the canvas in real time
- Click "Stop Recording" — streaming stops cleanly

- [ ] **Step 4: Commit any fixes from manual testing**

```bash
git add -A
git commit -m "fix: address issues found in manual e2e testing"
```
