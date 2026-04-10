/**
 * AudioWorklet processor that buffers audio into ~40ms chunks.
 * Posts Float32Array chunks to the main thread via port.postMessage.
 */
class AudioChunkProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    // Buffer targeting ~40ms at whatever sample rate the context uses.
    // At 48kHz: 1920 samples. At 44.1kHz: 1764 samples.
    this.targetSamples = Math.round(sampleRate * 0.04);
    this.buffer = new Float32Array(this.targetSamples);
    this.pos = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0]) return true;
    const channel = input[0]; // mono, 128 samples per call

    let offset = 0;
    while (offset < channel.length) {
      const remaining = this.targetSamples - this.pos;
      const toCopy = Math.min(remaining, channel.length - offset);
      this.buffer.set(channel.subarray(offset, offset + toCopy), this.pos);
      this.pos += toCopy;
      offset += toCopy;

      if (this.pos >= this.targetSamples) {
        // Send a copy of the buffer
        this.port.postMessage(new Float32Array(this.buffer));
        this.pos = 0;
      }
    }
    return true;
  }
}

registerProcessor('audio-chunk-processor', AudioChunkProcessor);
