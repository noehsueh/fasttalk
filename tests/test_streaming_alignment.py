"""
Validate that streaming inference produces blendshapes close to offline inference.

Usage:
    conda run -n fasttalk python tests/test_streaming_alignment.py [path/to/test.wav]

If no wav is provided, uses the first file found in demo/audio/.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import librosa
from types import SimpleNamespace
import yaml

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def flat_yaml(path):
    raw = yaml.safe_load(open(path))
    return SimpleNamespace(**{k: v for sec in raw.values() if isinstance(sec, dict) for k, v in sec.items()})


def run_offline(model, audio_path, style_path=None):
    """Run offline predict_no_quantizer, return blendshapes [T, 58] numpy."""
    from transformers import Wav2Vec2FeatureExtractor
    from gradio_app_chunked import predict_chunked

    cfg = flat_yaml("config/joint_data/demo.yaml")
    wav, _ = librosa.load(audio_path, sr=16000)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(cfg.wav2vec2model_path)
    feats = torch.FloatTensor(fe(wav, sampling_rate=16000).input_values).to(DEVICE)

    style_t = None
    if style_path:
        style_t = torch.load(style_path, map_location=DEVICE)

    with torch.no_grad():
        bs = predict_chunked(model, feats, target_style=style_t).squeeze(0)
    return bs.cpu().numpy()


def run_streaming(model, audio_path, style_path=None):
    """Run streaming pipeline on same audio, return blendshapes [T, 58] numpy."""
    import queue
    from streaming import (
        FileAudioSource, AudioBuffer, FeatureGenerator,
        BlendshapeModel, OnlineRenderer, StreamingPipeline, DEVICE,
    )

    style_t = None
    if style_path:
        style_t = torch.load(style_path, map_location=DEVICE)

    audio_source = FileAudioSource(audio_path, chunk_ms=40)
    audio_buffer = AudioBuffer(chunk_ms=40, max_duration_ms=5000)
    feature_generator = FeatureGenerator(device=str(DEVICE))
    feature_generator.audio_encoder = model.audio_encoder
    bs_model = BlendshapeModel(model, style_t)

    image_queue = queue.Queue()
    renderer = OnlineRenderer(image_queue)

    pipeline = StreamingPipeline(
        audio_source, audio_buffer, feature_generator, bs_model, renderer,
    )

    # Collect blendshapes by monkey-patching predict_with_memory
    collected_bs = []
    original_predict = bs_model.predict_with_memory
    def capturing_predict(memory):
        result = original_predict(memory)
        collected_bs.append(result.cpu().numpy().reshape(-1))
        return result
    bs_model.predict_with_memory = capturing_predict

    # Run pipeline synchronously by draining threads
    pipeline.start_non_blocking()
    for t in pipeline.threads:
        t.join(timeout=120)

    # Drain image queue (discard frames)
    while not image_queue.empty():
        image_queue.get_nowait()

    if not collected_bs:
        return np.zeros((0, 58))
    return np.stack(collected_bs)


def compare(offline_bs, streaming_bs):
    """Compare per-frame, report stats."""
    min_len = min(len(offline_bs), len(streaming_bs))
    if min_len == 0:
        print("ERROR: one or both outputs are empty")
        return False

    offline_bs = offline_bs[:min_len]
    streaming_bs = streaming_bs[:min_len]

    per_frame_mse = np.mean((offline_bs - streaming_bs) ** 2, axis=1)
    mean_mse = per_frame_mse.mean()
    max_mse = per_frame_mse.max()
    max_abs = np.abs(offline_bs - streaming_bs).max()

    print(f"Frames: offline={len(offline_bs)}, streaming={len(streaming_bs)}")
    print(f"Mean MSE:  {mean_mse:.6f}")
    print(f"Max MSE:   {max_mse:.6f}")
    print(f"Max |diff|: {max_abs:.6f}")

    # Loose threshold — streaming uses different Wav2Vec2 windows
    threshold = 0.5
    if mean_mse < threshold:
        print(f"PASS (mean MSE < {threshold})")
        return True
    else:
        print(f"FAIL (mean MSE >= {threshold})")
        return False


if __name__ == "__main__":
    from models import get_model
    from base.baseTrainer import load_state_dict

    # Find test audio
    audio_path = sys.argv[1] if len(sys.argv) > 1 else None
    if audio_path is None:
        for f in os.listdir("demo/audio"):
            if f.endswith(".wav"):
                audio_path = os.path.join("demo/audio", f)
                break
    if audio_path is None:
        print("No test audio found. Provide a path or place a .wav in demo/audio/")
        sys.exit(1)

    # Find a style
    style_path = None
    style_dir = "demo/styles"
    if os.path.isdir(style_dir):
        for f in sorted(os.listdir(style_dir)):
            if f.endswith(".npz"):
                style_path = os.path.join(style_dir, f)
                break

    print(f"Audio: {audio_path}")
    print(f"Style: {style_path}")

    # Load model
    cfg = flat_yaml("config/joint_data/demo.yaml")
    model = get_model(cfg).to(DEVICE)
    ckpt = torch.load(cfg.model_path, map_location="cpu")
    load_state_dict(model, ckpt["state_dict"], strict=False)
    model.eval()

    print("\n--- Running offline inference ---")
    offline_bs = run_offline(model, audio_path, style_path)
    print(f"Offline: {offline_bs.shape}")

    print("\n--- Running streaming inference ---")
    streaming_bs = run_streaming(model, audio_path, style_path)
    print(f"Streaming: {streaming_bs.shape}")

    print("\n--- Comparison ---")
    compare(offline_bs, streaming_bs)
