# Streaming Chunked Reset (C2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix long-audio degradation in `BlendshapeModel` by replacing ad-hoc buffer truncation with periodic state reset that keeps constant compute and correct positional alignment.

**Architecture:** Replace `_remove_past_context()` with `_maybe_reset_chunk()` that hard-resets decoder state every 100 frames, carrying 16 frames of overlap context across boundaries. Per-frame autoregressive streaming behavior is unchanged.

**Tech Stack:** PyTorch, existing fasttalk model (no weight changes)

**Spec:** `docs/superpowers/specs/2026-04-07-streaming-chunked-reset-design.md`

---

### File Map

| File | Action | Responsibility |
|------|--------|---------------|
| `streaming.py` | Modify (class `BlendshapeModel`, lines 227-336) | Replace truncation with chunked reset |
| `tests/test_blendshape_model_state.py` | Create | Verify state management logic without GPU model |

---

### Task 1: Add state management test

**Files:**
- Create: `tests/test_blendshape_model_state.py`

This test exercises the reset logic in isolation using a mock model object, no GPU required.

- [ ] **Step 1: Create test file with mock and state tests**

```python
"""
Test BlendshapeModel chunked reset state management.
Uses a lightweight mock to avoid loading the full fasttalk model.
Run: python tests/test_blendshape_model_state.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from unittest.mock import MagicMock, patch
from types import SimpleNamespace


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python tests/test_blendshape_model_state.py`

Expected: `AttributeError` — `BlendshapeModel` has no `frame_index` attribute (or `_maybe_reset_chunk` not found). This confirms the tests are exercising the new behavior.

- [ ] **Step 3: Commit test file**

```bash
git add tests/test_blendshape_model_state.py
git commit -m "test: add BlendshapeModel chunked reset state tests (red)"
```

---

### Task 2: Implement chunked reset in BlendshapeModel

**Files:**
- Modify: `streaming.py:227-336` (class `BlendshapeModel`)

- [ ] **Step 1: Update constructor — replace max_blendshape_len with chunk params**

In `streaming.py`, in `BlendshapeModel.__init__`, replace:

```python
        self.past_blendshapes = torch.zeros(1,1,1024).to(self.device)
        self.memory = None
        self.max_blendshape_len = 100 # keep inference fast; truncates at ~4s of context
```

with:

```python
        self.past_blendshapes = torch.zeros(1,1,1024).to(self.device)
        self.memory = None
        self.chunk_size = 100   # frames per chunk (~4s at 25fps)
        self.overlap = 16       # frames carried across chunk boundaries
        self.frame_index = 0    # counts predict() calls since last reset()
```

- [ ] **Step 2: Replace _remove_past_context with _maybe_reset_chunk**

In `streaming.py`, replace the entire `_remove_past_context` method:

```python
    def _remove_past_context(self):
        # por cada embedding tengo 2 frames de memoria/audio
        # when tgt_mask size exceeds max len, remove past context 100 frames
        frames_to_remove = 100
        memory_frames_to_remove = frames_to_remove * 2
        if self.past_blendshapes.size(1) > self.max_blendshape_len:
            # print(f"[BlendshapeModel] Removing past context")
            # print(f'Before removing shapes size: {self.past_blendshapes.size()}, memory size: {self.memory.size()}')
            self.past_blendshapes = self.past_blendshapes[:, frames_to_remove:, :].detach()
            self.memory = self.memory[:, memory_frames_to_remove:, :].detach()
            # print(f'After removing shapes size: {self.past_blendshapes.size()}, memory size: {self.memory.size()}')
```

with:

```python
    def _maybe_reset_chunk(self):
        """Reset state at chunk boundaries, keeping overlap frames for continuity."""
        if self.frame_index > 0 and self.frame_index % self.chunk_size == 0:
            self.past_blendshapes = self.past_blendshapes[:, -self.overlap:, :].detach()
            self.memory = self.memory[:, -self.overlap * 2:, :].detach()
```

- [ ] **Step 3: Update predict() — call new method and track frame_index**

In `streaming.py`, in `BlendshapeModel.predict()`, replace the line:

```python
        self._remove_past_context()
```

with:

```python
        self._maybe_reset_chunk()
```

Then, at the end of `predict()`, just before the `if debug:` / `return blendshapes` lines, add:

```python
        self.frame_index += 1
```

The end of `predict()` should look like:

```python
        # update internal state
        self.memory = self.memory.detach()
        blendshape_emb = self.model.blendshapes_map(blendshapes).unsqueeze(1)  # (1,1,1024)
        self.past_blendshapes = torch.cat(
            [self.past_blendshapes, blendshape_emb], dim=1
        ).detach()
        self.frame_index += 1
        if debug:
            return blendshapes, feat_out
        return blendshapes
```

- [ ] **Step 4: Update reset() — clear frame_index**

In `streaming.py`, replace:

```python
    def reset(self):
        self.past_blendshapes = torch.zeros(1,1,1024).to(self.device)
        self.memory = None
```

with:

```python
    def reset(self):
        self.past_blendshapes = torch.zeros(1,1,1024).to(self.device)
        self.memory = None
        self.frame_index = 0
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python tests/test_blendshape_model_state.py`

Expected:
```
PASS: test_no_reset_before_chunk_size
PASS: test_reset_at_chunk_boundary
PASS: test_multiple_resets
PASS: test_reset_method_clears_frame_index
PASS: test_2to1_ratio_preserved_after_reset

All tests passed!
```

- [ ] **Step 6: Commit**

```bash
git add streaming.py tests/test_blendshape_model_state.py
git commit -m "feat: replace ad-hoc truncation with chunked state reset in BlendshapeModel

Fixes long-audio degradation (latency growth + quality drift) by resetting
decoder state every 100 frames with 16-frame overlap for continuity."
```

---

### Task 3: Manual integration smoke test

**Files:** None modified — validation only.

This verifies the change works end-to-end with the real model on GPU.

- [ ] **Step 1: Run the streaming app with a short audio file**

```bash
python streaming.py
```

In the Gradio UI (File tab): upload any demo audio from `demo/` and generate. Verify:
- Video renders without errors
- Face motion looks reasonable
- No crash or hang

- [ ] **Step 2: Test with a long audio file (>30 seconds)**

Upload or use a longer audio file. Verify:
- Inference completes without latency spiking
- No visual glitches at ~4s intervals (chunk boundaries)
- Memory usage stays flat (check with `nvidia-smi` in another terminal)

- [ ] **Step 3: Commit with confirmation note**

Only if issues are found, fix and commit. Otherwise, no commit needed — the implementation is already committed in Task 2.
