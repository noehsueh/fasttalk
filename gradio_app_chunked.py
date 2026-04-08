"""Chunked inference wrapper for long audio support."""
import torch


SAMPLES_PER_FRAME = 640   # 16kHz sample rate / 25fps
CHUNK_FRAMES = 500        # max frames per chunk (~20s)
OVERLAP_FRAMES = 50       # overlap between chunks (~2s)


def predict_chunked(model, audio, target_style=None,
                    chunk_frames=CHUNK_FRAMES, overlap_frames=OVERLAP_FRAMES):
    """Run predict_no_quantizer on arbitrarily long audio via chunking.

    Args:
        model: fasTTalk stage2 model with predict_no_quantizer method.
        audio: raw normalized waveform tensor [B, L] or [1, L].
        target_style: style tensor passed to each chunk.
        chunk_frames: max output frames per chunk (default 500).
        overlap_frames: frames of overlap between adjacent chunks (default 50).

    Returns:
        Blendshapes tensor [1, total_frames, 58], same format as
        predict_no_quantizer.
    """
    L = audio.shape[-1]
    total_frames = L // SAMPLES_PER_FRAME

    # Short audio: no chunking needed
    if total_frames <= chunk_frames:
        return model.predict_no_quantizer(audio, target_style=target_style)

    chunk_samples = chunk_frames * SAMPLES_PER_FRAME
    overlap_samples = overlap_frames * SAMPLES_PER_FRAME
    stride_samples = chunk_samples - overlap_samples

    # Build chunk boundaries with a simple stride loop
    chunk_starts = []
    start = 0
    while start < L:
        chunk_starts.append(start)
        end = start + chunk_samples
        if end >= L:
            break
        start += stride_samples

    # Post-process: if the last chunk is too short (< 100 frames), absorb it
    # into the previous chunk by extending that chunk's end to cover through L
    if len(chunk_starts) > 1:
        last_start = chunk_starts[-1]
        last_frames = (L - last_start) // SAMPLES_PER_FRAME
        if last_frames < 100:
            chunk_starts.pop()

    chunks_audio = []
    for i, s in enumerate(chunk_starts):
        if i < len(chunk_starts) - 1:
            e = min(s + chunk_samples, L)
        else:
            e = L  # last chunk extends to end of audio
        chunks_audio.append(audio[:, s:e])

    # Run inference per chunk
    chunk_outputs = []
    for chunk_audio in chunks_audio:
        out = model.predict_no_quantizer(chunk_audio, target_style=target_style)
        chunk_outputs.append(out.squeeze(0))  # [T_chunk, 58]

    # Single chunk after merging (only one chunk generated or last chunk absorbed)
    if len(chunk_outputs) == 1:
        return chunk_outputs[0].unsqueeze(0)

    # Stitch with crossfade
    result_parts = []
    for i, chunk_bs in enumerate(chunk_outputs):
        if i == 0:
            # First chunk: keep everything except the second half of overlap
            result_parts.append(chunk_bs[:-overlap_frames])
        elif i == len(chunk_outputs) - 1:
            # Last chunk: blend the overlap region, then keep the rest
            prev_tail = chunk_outputs[i - 1][-overlap_frames:]
            curr_head = chunk_bs[:overlap_frames]
            weights = torch.linspace(0, 1, overlap_frames, device=chunk_bs.device).unsqueeze(1)
            blended = (1 - weights) * prev_tail + weights * curr_head
            result_parts.append(blended)
            result_parts.append(chunk_bs[overlap_frames:])
        else:
            # Middle chunk: blend overlap, keep body (excluding tail overlap)
            prev_tail = chunk_outputs[i - 1][-overlap_frames:]
            curr_head = chunk_bs[:overlap_frames]
            weights = torch.linspace(0, 1, overlap_frames, device=chunk_bs.device).unsqueeze(1)
            blended = (1 - weights) * prev_tail + weights * curr_head
            result_parts.append(blended)
            result_parts.append(chunk_bs[overlap_frames:-overlap_frames])

    result = torch.cat(result_parts, dim=0)
    return result.unsqueeze(0)  # [1, total_frames, 58]
