"""
Test BlendshapeModel chunked reset state management.
Uses a lightweight mock to avoid loading the full fasttalk model.
Run: python tests/test_blendshape_model_state.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ---------------------------------------------------------------------------
# Stub out GPU-heavy / environment-dependent modules BEFORE importing streaming.
# streaming.py runs load_flame_and_renderer() at module level, which calls
# FLAMEModel(...).to(DEVICE) and Renderer(...).to(DEVICE).  Replacing those
# classes with MagicMock lets the top-level call complete on CPU with no GPU.
# ---------------------------------------------------------------------------
from unittest.mock import MagicMock
from types import SimpleNamespace

# Replace heavy local packages with mocks so their constructors don't touch GPU
_mock_flame_module = MagicMock()
_mock_renderer_module = MagicMock()
_mock_models_module = MagicMock()
_mock_base_module = MagicMock()
_mock_models_utils = MagicMock()

sys.modules.setdefault("models", _mock_models_module)
sys.modules.setdefault("base", _mock_base_module)
sys.modules.setdefault("base.baseTrainer", MagicMock())
sys.modules.setdefault("models.utils", _mock_models_utils)
sys.modules.setdefault("flame_model", MagicMock())
sys.modules.setdefault("flame_model.FLAME", _mock_flame_module)
sys.modules.setdefault("renderer", MagicMock())
sys.modules.setdefault("renderer.renderer", _mock_renderer_module)

import torch

# enc_dec_mask is called inside predict(); return a plausible causal mask mock
_mock_models_utils.enc_dec_mask = MagicMock(return_value=None)

# Import streaming now (triggers load_flame_and_renderer with mocked classes),
# then override DEVICE to cpu so BlendshapeModel never touches a GPU in tests.
import streaming
streaming.DEVICE = torch.device("cpu")

import torch.nn.functional as F


def make_mock_model(feature_dim=1024, device="cpu"):
    """Build a minimal mock that satisfies BlendshapeModel's constructor and predict()."""
    model = MagicMock()
    model.args = SimpleNamespace(feature_dim=feature_dim)
    model.eval.return_value = model

    # audio_feature_map: (1, 2, feat) -> (1, 2, feat)
    model.audio_feature_map = MagicMock(side_effect=lambda x: x)

    # pos_enc: identity
    model.pos_enc = MagicMock(side_effect=lambda x: x)

    # biased_mask: large enough causal mask (zeros = no bias for test)
    model.biased_mask = torch.zeros(1, 600, 600)

    # dataset for enc_dec_mask
    model.dataset = "multi"

    # transformer_decoder: returns input tgt unchanged
    model.transformer_decoder = MagicMock(
        side_effect=lambda tgt, memory, tgt_mask, memory_mask, style: tgt
    )

    # feat_map: identity
    model.feat_map = MagicMock(side_effect=lambda x: x)

    # autoencoder.decode: returns tensor of shape (1, T, 58)
    def mock_decode(x):
        T = x.shape[1]
        return torch.randn(1, T, 58)
    model.autoencoder.decode = MagicMock(side_effect=mock_decode)

    # blendshapes_map: (1, 58) -> (1, 1024)
    model.blendshapes_map = MagicMock(
        side_effect=lambda x: torch.randn(x.shape[0], feature_dim)
    )

    return model


def test_no_reset_before_chunk_size():
    """State grows normally within a chunk."""
    from streaming import BlendshapeModel

    mock = make_mock_model()
    bm = BlendshapeModel(mock, style_t=None)

    for i in range(10):
        features = torch.randn(1, 2, 1024)
        bm.predict(features)

    # 1 initial zero + 10 appended = 11
    assert bm.past_blendshapes.shape[1] == 11, (
        f"Expected 11, got {bm.past_blendshapes.shape[1]}"
    )
    # 10 * 2 = 20 memory frames
    assert bm.memory.shape[1] == 20, (
        f"Expected 20, got {bm.memory.shape[1]}"
    )
    assert bm.frame_index == 10
    print("PASS: test_no_reset_before_chunk_size")


def test_reset_at_chunk_boundary():
    """At frame_index == chunk_size, state is trimmed to overlap."""
    from streaming import BlendshapeModel

    mock = make_mock_model()
    bm = BlendshapeModel(mock, style_t=None)
    bm.chunk_size = 20  # small chunk for fast test
    bm.overlap = 4

    # Run exactly chunk_size frames
    for i in range(20):
        features = torch.randn(1, 2, 1024)
        bm.predict(features)

    assert bm.frame_index == 20

    # The 21st predict() triggers reset at the start
    features = torch.randn(1, 2, 1024)
    bm.predict(features)

    # After reset: overlap(4) + 1 new = 5 blendshape embeddings
    assert bm.past_blendshapes.shape[1] == 5, (
        f"Expected 5, got {bm.past_blendshapes.shape[1]}"
    )
    # After reset: overlap*2(8) + 2 new = 10 memory frames
    assert bm.memory.shape[1] == 10, (
        f"Expected 10, got {bm.memory.shape[1]}"
    )
    print("PASS: test_reset_at_chunk_boundary")


def test_multiple_resets():
    """State stays bounded across multiple chunk boundaries."""
    from streaming import BlendshapeModel

    mock = make_mock_model()
    bm = BlendshapeModel(mock, style_t=None)
    bm.chunk_size = 20
    bm.overlap = 4

    max_bs = 0
    max_mem = 0
    for i in range(100):
        features = torch.randn(1, 2, 1024)
        bm.predict(features)
        bs_len = bm.past_blendshapes.shape[1]
        mem_len = bm.memory.shape[1]
        if bs_len > max_bs:
            max_bs = bs_len
        if mem_len > max_mem:
            max_mem = mem_len

    # Max blendshapes: 1 initial + chunk_size(20) = 21, then reset to overlap(4)+1
    # So max is 21 (right before reset triggers on next call)
    assert max_bs <= 22, f"Blendshapes grew to {max_bs}, expected <= 22"
    # Max memory: chunk_size*2(40) then reset to overlap*2(8)+2
    assert max_mem <= 42, f"Memory grew to {max_mem}, expected <= 42"
    assert bm.frame_index == 100
    print("PASS: test_multiple_resets")


def test_reset_method_clears_frame_index():
    """Calling reset() zeroes frame_index along with buffers."""
    from streaming import BlendshapeModel

    mock = make_mock_model()
    bm = BlendshapeModel(mock, style_t=None)

    for i in range(10):
        bm.predict(torch.randn(1, 2, 1024))

    bm.reset()
    assert bm.frame_index == 0
    assert bm.past_blendshapes.shape[1] == 1
    assert bm.memory is None
    print("PASS: test_reset_method_clears_frame_index")


def test_memory_bounded_after_many_resets():
    """Memory and blendshapes stay bounded even after many resets."""
    from streaming import BlendshapeModel

    mock = make_mock_model()
    bm = BlendshapeModel(mock, style_t=None)
    bm.chunk_size = 20
    bm.overlap = 4

    # Run well past several chunk boundaries
    for i in range(200):
        bm.predict(torch.randn(1, 2, 1024))

    # After 200 frames with chunk_size=20, we've had 10 resets.
    # Current chunk started at frame 200 — reset triggers at START of
    # the next predict() call, so right now we're at the boundary.
    # Blendshapes: at most overlap + chunk_size + 1 (initial zero on first chunk only)
    bs_len = bm.past_blendshapes.shape[1]
    mem_len = bm.memory.shape[1]
    max_expected_bs = bm.chunk_size + bm.overlap + 1
    max_expected_mem = max_expected_bs * 2

    assert bs_len <= max_expected_bs, (
        f"Blendshapes {bs_len} exceeds bound {max_expected_bs}"
    )
    assert mem_len <= max_expected_mem, (
        f"Memory {mem_len} exceeds bound {max_expected_mem}"
    )
    print("PASS: test_memory_bounded_after_many_resets")


if __name__ == "__main__":
    test_no_reset_before_chunk_size()
    test_reset_at_chunk_boundary()
    test_multiple_resets()
    test_reset_method_clears_frame_index()
    test_memory_bounded_after_many_resets()
    print("\nAll tests passed!")
