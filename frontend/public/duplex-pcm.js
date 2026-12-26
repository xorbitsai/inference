// AudioWorklet runs in a mono 16 kHz context. Send one 40 ms PCM16 frame at a time.
class DuplexPcm extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new Int16Array(640);
    this.offset = 0;
  }
  process(inputs, outputs) {
    // A track can temporarily supply no channels (e.g. a device handoff).
    // Keep model time advancing for typed messages using the silent output.
    const samples = inputs[0]?.[0] ?? outputs[0][0];
    for (const sample of samples) {
      this.frame[this.offset++] = Math.round(Math.max(-1, Math.min(1, sample)) * 32767);
      if (this.offset === this.frame.length) {
        this.port.postMessage(this.frame.buffer, [this.frame.buffer]);
        this.frame = new Int16Array(640);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('duplex-pcm', DuplexPcm);
