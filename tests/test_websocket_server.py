"""Tests for the FastAPI WebSocket streaming server."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import pytest
from fastapi.testclient import TestClient
from streaming_server import app


import struct
import numpy as np
import soundfile as sf


def test_websocket_connects_and_receives_styles():
    """On connect, server should send a styles message."""
    client = TestClient(app)
    with client.websocket_connect("/ws") as ws:
        data = ws.receive_text()
        msg = json.loads(data)
        assert msg["type"] == "styles"
        assert isinstance(msg["list"], list)
        assert len(msg["list"]) > 0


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
