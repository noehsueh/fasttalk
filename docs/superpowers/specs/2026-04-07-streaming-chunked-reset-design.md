# Streaming Chunked Reset (C2) — Design Spec

## Problem

`BlendshapeModel` in `streaming.py` degrades on long audio in two ways:

1. **Latency growth**: `past_blendshapes` and `memory` grow every frame. The transformer decoder's self-attention is O(T^2), so inference time increases with audio length.
2. **Quality drift**: `_remove_past_context()` truncates buffers by removing the oldest 100 frames, but this breaks positional encoding alignment (`PeriodicPositionalEncoding` indexes from 0) and `enc_dec_mask`'s 2:1 decoder-to-memory mapping. After truncation, positions and cross-attention alignment are wrong, causing visual artifacts.

## Solution: Per-frame AR with Periodic State Reset

Keep the existing per-frame autoregressive streaming (emit a frame every ~80ms) but replace the ad-hoc `_remove_past_context()` with a scheduled hard reset every `chunk_size` frames, carrying `overlap` frames of context across the boundary.

### Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `chunk_size` | 100 | ~4 seconds at 25fps. Matches ARTalk's native chunk. Well under `max_seq_len=600`. |
| `overlap` | 16 | 0.64s of context. 2x the AE decoder window (`AE_WINDOW=8`). ALiBi slopes already downweight frames beyond ~16. |

### Reset Mechanism

At the start of each `predict()` call, check if `frame_index > 0 and frame_index % chunk_size == 0`. If so:

1. Keep last `overlap` entries of `past_blendshapes` (shape becomes `[1, overlap, 1024]`)
2. Keep last `overlap * 2` entries of `memory` (preserves 2:1 ratio for `enc_dec_mask`)
3. Detach both tensors from the computation graph

After reset, the decoder sees a sequence starting from length `overlap`, growing to `chunk_size + overlap` before the next reset. Positions stay in `[0, chunk_size + overlap]`, always valid.

### What Changes

**File:** `streaming.py`, class `BlendshapeModel` only (~15 lines changed)

**Constructor:**
- Remove: `self.max_blendshape_len = 100`
- Add: `self.chunk_size = 100`, `self.overlap = 16`, `self.frame_index = 0`

**Remove:** `_remove_past_context()` method

**Add:** `_maybe_reset_chunk()` method:
```python
def _maybe_reset_chunk(self):
    if self.frame_index > 0 and self.frame_index % self.chunk_size == 0:
        self.past_blendshapes = self.past_blendshapes[:, -self.overlap:, :].detach()
        self.memory = self.memory[:, -self.overlap * 2:, :].detach()
```

**In `predict()`:**
- Replace `self._remove_past_context()` with `self._maybe_reset_chunk()`
- Add `self.frame_index += 1` at end of method

**In `reset()`:**
- Add `self.frame_index = 0`

### What Doesn't Change

- `FeatureGenerator`, `OnlineRenderer`, `StreamingPipeline`, `AudioSource`, `AudioBuffer`
- Gradio UI and callbacks
- Frame emission timing and threading model
- Model weights / no retraining needed

### Why This Fixes Both Problems

**Latency:** Sequence length is bounded at `chunk_size + overlap = 116`. Self-attention cost is O(116^2) per frame, constant regardless of total audio length.

**Quality:** Positions always index from 0 within a valid range. `enc_dec_mask`'s 2:1 mapping stays correct because `memory` and `past_blendshapes` are truncated in sync. The overlap provides continuity context so the decoder doesn't cold-start at boundaries.

### Edge Cases

- **First chunk**: `frame_index=0` never triggers reset. Behaves identically to current code.
- **Audio ends mid-chunk**: No special handling needed.
- **Boundary artifacts**: If visible, increase `overlap` (24 or 32). Even `overlap=50` keeps total sequence at 150, well under 600.

### Inspired By

ARTalk's `BitwiseARModel.inference()` (`/home/lab0/SpeechAvatars/ARTalk/app/models.py:63-120`) processes audio in fixed chunks with a sliding `prev_attn_feat` window. This design adapts the same principle to fasttalk's per-frame streaming architecture.
