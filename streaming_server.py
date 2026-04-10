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
