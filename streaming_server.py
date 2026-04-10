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
