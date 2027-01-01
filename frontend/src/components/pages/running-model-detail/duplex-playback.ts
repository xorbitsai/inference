// The first decoded packet can be much shorter than the model's audio clock.
// Give it enough lead to reach the next packet. Once primed, use a single
// Web Audio timeline rather than adding a delay to each packet.
export class DuplexPlayback {
  private nextPlay = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private priming = true;
  private firstPlay = 0;
  underruns = 0;

  constructor(private context: AudioContext) {}

  get playing() {
    return this.context.currentTime >= this.firstPlay && this.context.currentTime < this.nextPlay;
  }

  get queued() {
    return Math.max(0, this.nextPlay - this.context.currentTime);
  }

  enqueue(encoded: string, rate: number, unitMs: number) {
    const bytes = atob(encoded);
    if (bytes.length % 2) throw new Error('Invalid PCM16 packet');
    const pcm = new Int16Array(bytes.length / 2);
    const raw = new Uint8Array(pcm.buffer);
    for (let i = 0; i < bytes.length; i++) raw[i] = bytes.charCodeAt(i);
    if (!pcm.length) return 0;

    const ctx = this.context;
    const buffer = ctx.createBuffer(1, pcm.length, rate);
    const values = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) values[i] = pcm[i] / 32768;
    const now = ctx.currentTime;
    if (!this.priming && this.nextPlay < now) {
      this.underruns++;
      this.priming = true;
    }
    const interval = Math.min(1, unitMs / 1000);
    const margin = 0.06 + interval * 0.1;
    const lead = this.priming ? Math.max(0.04, interval + margin - buffer.duration) : 0;
    const start = Math.max(this.nextPlay, now + lead);
    if (start - now > 15) throw new Error('backpressure');
    if (this.nextPlay <= now) this.firstPlay = start;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    this.sources.add(source);
    source.onended = () => this.sources.delete(source);
    source.start(start);
    this.nextPlay = start + buffer.duration;
    this.priming = false;
    return buffer.duration;
  }

  endTurn() {
    // A completed reply may still be playing. Keep its scheduled tail.
    this.priming = true;
  }

  stop() {
    for (const source of this.sources) source.stop();
    this.sources.clear();
    this.priming = true;
    this.nextPlay = 0;
  }
}
