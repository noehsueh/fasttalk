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
