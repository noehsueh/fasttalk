# Streaming Real-Time Inference for fasTTalk

**Date:** 2026-04-08
**Status:** Approved
**Goal:** Enable conversational real-time audio-driven facial animation in a Gradio UI, without retraining the model.

## Problem

The current `gradio_app.py` processes audio offline: the full audio file must be available before inference begins, and the entire animation is rendered before display. This prevents real-time use cases like live avatar animation during a conversation.

Two bottlenecks block streaming:
1. **Wav2Vec2 is bidirectional** — it needs future audio context to produce good features at any position.
2. **Rendering is offline** — matplotlib FuncAnimation + ffmpeg mux produces a video file, not a frame stream.

The AR decoder itself is streaming-compatible: each frame depends only on past blendshapes + audio features at the current position.

## Approach: Chunk-Stride Pipeline

Accumulate audio in mini-chunks, run Wav2Vec2 on a sliding window with lookahead, decode frames autoregressively, batch-render, and drain frames to the UI at 25fps.

### Why this approach

- Wav2Vec2 runs 2.5x/sec (once per 400ms chunk) instead of 25x/sec (per frame), keeping GPU utilization ~16%.
- FLAME + PyTorch3D rendering is batched (10 frames/chunk), more efficient than per-frame.
- AR decoder state carries over between chunks naturally.
- No model changes required — uses existing weights and architecture as-is.

## Architecture

### 1. Sliding Window Audio Encoder

Maintain a rolling audio buffer. Run Wav2Vec2 on a fixed-size window each time a chunk is ready.

**Parameters:**
- `LOOKAHEAD_MS = 400` — future audio for good Wav2Vec2 features
- `CHUNK_MS = 400` — new audio accumulated before processing (10 frames at 25fps)
- `CONTEXT_MS = 2000` — past audio context (must be >= decoder sliding window of 50 frames)
- `DECODER_WINDOW = 50` — sliding context window for AR decoder (frames)
- Total Wav2Vec2 window: 2800ms = 44,800 samples at 16kHz
- Wav2Vec2 output: ~140 audio features, of which 20 correspond to the 10 new chunk frames

```
Audio buffer:
[====past 2000ms====|==chunk 400ms==|==lookahead 400ms==]
                     ◄── features extracted for these 10 frames

Wav2Vec2 output (140 audio features):
[---past 100---|-chunk 20-|-look 20-]
     ▲                         
     └── decoder window (50 frames = 100 features) 
         slides across this region
```

**Audio-to-decoder alignment:**
The existing `enc_dec_mask` maps tgt frame `i` to memory positions `[2i, 2i+1]`, assuming memory starts at the same absolute position as the tgt. To preserve this alignment in streaming:
- After Wav2Vec2, **slice** the audio features to match the decoder's 50-frame window. If the decoder covers absolute frames `[f-49, ..., f]`, extract audio features `[2*(f-49)-window_audio_offset, ..., 2*f+1-window_audio_offset]` from the Wav2Vec2 output.
- Pass this slice as `memory` to the decoder. The standard `enc_dec_mask(T=50, S=100)` then works unchanged.
- This requires `CONTEXT_MS >= DECODER_WINDOW * 40ms = 2000ms` so that audio features exist for all frames in the decoder window.

**First-packet ramp-up:**
To reduce first-packet latency from ~880ms to ~320ms, the first chunks use smaller sizes and reduced lookahead:

| Chunk | Audio needed | Lookahead | Frames produced | Cumulative latency |
|-------|-------------|-----------|-----------------|-------------------|
| 0     | 40ms        | 200ms     | 1               | ~320ms            |
| 1     | 200ms       | 300ms     | 5               | ~580ms            |
| 2+    | 400ms       | 400ms     | 10              | steady state      |

**Edge cases:**
- Start of stream: left-pad with zeros until enough past context accumulates.
- End of stream: right-pad with zeros for the final chunk (no lookahead available).

### 2. AR Decoder Streaming

Use a **sliding context window** of the last 50 blendshape frames (matching the model's `interactive_window` config). No KV caching needed for MVP.

**Per-frame decode step:**
1. Take last 49 predicted blendshapes + current input frame -> `[50, 58]`
2. Project through `blendshapes_map` -> `[50, 1024]`
3. Add positional encoding
4. Run transformer decoder with:
   - `tgt`: `[1, 50, 1024]`
   - `memory`: audio features for the current window
   - `tgt_mask`: `biased_mask[:50, :50]`
   - `memory_mask`: standard `enc_dec_mask(T=50, S=100)` — works unchanged because the memory tensor is pre-sliced to align with the decoder window (see Section 1, Audio-to-decoder alignment)
   - `style`: precomputed `style_vec`
5. Take last frame output -> `feat_map` -> `autoencoder.decode` -> 1 blendshape `[58]`
   - **First frame special case** (`absolute_frame == 0`): the autoencoder's decoder transformer cannot produce meaningful output from a single frame. Duplicate `feat_out` via `torch.cat([feat_out, feat_out], dim=1)`, decode, then take only `[:,0]`. This matches the existing `predict_no_quantizer` behavior.
   - Subsequent frames: `autoencoder.decode(feat_out)` on the full sliding window, take last frame.
6. Append to blendshape history, advance

**Why sliding window, not KV caching:**
- No model code changes required
- The `biased_mask` with `period=25` already decays attention to distant frames
- 50-frame decoder pass is ~1-2ms per step — negligible
- KV caching is a clear optimization for later

**Style vector:** precomputed once at session start from the selected style `.npz` file. No per-frame cost.

### 3. Rendering Pipeline

Reuse existing FLAME + PyTorch3D renderer, but batch-render per chunk instead of the full sequence.

**Per-chunk render (10 frames in steady state):**
```
10 blendshapes [10, 58]
  -> split into expr/gpose/jaw/eyelids
  -> verts_from_bs (batched) -> [10, V, 3]
  -> renderer (batched) -> [10, 3, H, W]
  -> transpose + uint8 -> 10 numpy images [H, W, 3]
  -> enqueue for display
```

**Timing:** FLAME forward ~2ms + PyTorch3D rasterize ~20ms for 10 frames batched = ~25ms total.

**Frame queue:** `collections.deque` holds rendered frames. A playback loop drains at 25fps (40ms interval). If the queue runs dry (inference hiccup), hold the last frame rather than skip.

### 4. Gradio UI

**Layout:**
```
+---------------------------------------------+
|  fasTTalk - Streaming Demo                   |
+----------------------+-----------------------+
|  Audio Input         |  Rendered Avatar      |
|  [Microphone stream] |  [gr.Image, 25fps]   |
|  [Upload .wav]       |                       |
|                      |                       |
|  Style selector      |  Status / latency    |
|  [radio buttons]     |  [text display]       |
+----------------------+-----------------------+
```

**Components:**
- `gr.Audio(sources=["microphone"], streaming=True)` — mic input, pushes chunks to ring buffer
- `gr.Audio(type="filepath")` + `gr.Button("Start")` — file upload mode
- `gr.Checkbox("Real-time pacing")` — toggle real-time vs fast-as-possible for file mode
- `gr.Image` — rendered frame display, updated via streaming generator
- `gr.Radio` — style selector (same styles as current app)
- `gr.Textbox` — status display (latency, frame count, queue depth)

**Mic streaming callback:** receives audio chunks -> pushes to ring buffer -> triggers inference when chunk is ready -> yields rendered frames.

**File mode:** `AudioFileFeeder` loads wav, resamples to 16kHz, slices into 640-sample packets, pushes one every 40ms (real-time pacing) or as fast as possible (benchmark mode). Same ring buffer, same pipeline.

### 5. Session State

```python
class StreamingSession:
    audio_buffer: RingBuffer      # rolling audio samples (16kHz)
    blendshape_history: deque     # last N predicted blendshapes
    frame_queue: deque            # rendered frames waiting for display
    style_vec: torch.Tensor       # precomputed style embedding
    chunk_index: int              # current chunk number (for ramp-up)
    absolute_frame: int           # total frames produced so far
    running: bool                 # session active flag
```

Created on "Start" / mic activation. Destroyed on "Stop".

## End-to-End Timing

**Per steady-state chunk (400ms = 10 frames):**

| Stage | Time | Frequency |
|-------|------|-----------|
| Wav2Vec2 on 2.8s window | ~25ms | 2.5x/sec |
| AR decode (10 steps) | ~15ms | 2.5x/sec |
| FLAME + render (10 frames) | ~30ms | 2.5x/sec |
| **Total compute** | **~70ms** | **per 400ms of audio** |
| GPU utilization | ~16% | |

**Latency:**

| Scenario | Latency |
|----------|---------|
| First packet | ~320ms (1 frame + 200ms lookahead + compute) |
| Steady state | ~480ms (400ms lookahead + ~80ms compute) |

## Out of MVP Scope

- KV caching for AR decoder (optimization)
- WebSocket output for external consumers (Unity, Unreal)
- Multiple concurrent sessions
- Dynamic style switching mid-stream
- Audio echo cancellation or VAD
- Head pose stabilization / smoothing beyond what the model produces
