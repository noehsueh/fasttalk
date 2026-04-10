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
