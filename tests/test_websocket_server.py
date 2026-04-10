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
