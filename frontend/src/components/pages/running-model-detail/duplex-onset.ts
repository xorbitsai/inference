export const SPEECH_RMS = 0.005;

// Only the start of a browser call waits for input. Once someone speaks or
// types, forward every 40 ms block (including silence) for the native clock.
export class DuplexOnset {
  private pending: ArrayBuffer[] = [];
  private levels: boolean[] = [];
  started = false;

  resetPending() {
    this.pending.length = 0;
    this.levels.length = 0;
  }

  start() {
    this.started = true;
    this.resetPending();
  }

  push(frame: ArrayBuffer, rms: number): ArrayBuffer[] {
    if (this.started) return [frame];
    // Retain 400 ms to include soft consonants before onset. A single
    // transient (for example a mouse click) must not open the stream.
    this.pending.push(frame);
    if (this.pending.length > 10) this.pending.shift();
    this.levels.push(rms >= SPEECH_RMS);
    if (this.levels.length > 4) this.levels.shift();
    if (this.levels.filter(Boolean).length < 3) return [];
    const frames = this.pending.slice();
    this.start();
    return frames;
  }
}
