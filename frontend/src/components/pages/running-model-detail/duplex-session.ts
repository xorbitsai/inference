import { NO_AUTH } from '@/constants';
import { getAccessToken } from '@/lib/auth-storage';
import { refreshAccessTokenIfExpiring } from '@/lib/request';

export interface DuplexCapabilities {
  input: string[];
  interrupt: boolean;
  unit_ms: number;
  output_audio_rate: number;
}

interface Output {
  type: string;
  text?: string;
  audio?: string;
  yielded?: boolean;
  playback?: string;
  end_of_turn?: boolean;
}

export interface DuplexHandlers {
  ready: (caps: DuplexCapabilities) => void;
  text: (chunk: string) => void;
  activity: (input: number, output: number, peak: number) => void;
  interrupted: () => void;
  closed: (reason?: string) => void;
}

export class DuplexSession {
  private capture = new AudioContext({ sampleRate: 16000 });
  private playback = new AudioContext();
  private ws?: WebSocket;
  private mic?: MediaStream;
  private worklet?: AudioWorkletNode;
  private deadline?: number;
  private caps?: DuplexCapabilities;
  private ended = false;
  private sent = 0;
  private received = 0;
  private nextPlay = 0;
  private sources = new Set<AudioBufferSourceNode>();
  private interrupting = false;
  muted = false;

  constructor(private handlers: DuplexHandlers) {}

  async start(endpoint: string) {
    try {
      await Promise.all([
        this.capture.resume(),
        this.playback.resume(),
        refreshAccessTokenIfExpiring(30000),
      ]);
      if (this.ended) return;
      const protocol = 'xinference.realtime.v1';
      const ws = new WebSocket(endpoint, protocol);
      this.ws = ws;
      this.deadline = window.setTimeout(() => this.close('timeout'), 75000);
      ws.onopen = () => {
        if (this.ended || ws.protocol !== protocol) return this.close('protocol');
        const token = getAccessToken();
        this.send({ event: 'session.authenticate', token: token === NO_AUTH ? null : token });
        this.send({
          event: 'session.start',
          task: 'full_duplex',
          protocol_version: 1,
          input: { audio: { encoding: 'pcm_s16le', sample_rate: 16000, channels: 1 } },
        });
      };
      ws.onclose = (e) => this.close(String(e.code));
      ws.onmessage = async (e) => {
        if (this.ended) return;
        try {
          const msg = JSON.parse(e.data);
          if (msg.event === 'session.started') await this.startMic(msg.capabilities);
          else if (msg.event === 'output') this.output(msg.data);
          else if (msg.event === 'error') this.close(msg.detail || msg.code);
          else if (msg.event === 'session.closed')
            this.close(msg.reason === 'completed' ? undefined : msg.reason);
        } catch (error) {
          this.close(String(error));
        }
      };
    } catch (error) {
      this.close(String(error));
    }
  }

  private async startMic(caps: DuplexCapabilities) {
    if (!caps.input.includes('audio') || this.caps) return this.close('audio');
    this.caps = caps;
    await this.capture.audioWorklet.addModule('/duplex-pcm.js');
    if (this.ended) return;
    const mic = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    if (this.ended) {
      mic.getTracks().forEach((track) => track.stop());
      return;
    }
    this.mic = mic;
    mic.getAudioTracks()[0].onended = () => this.close('microphone');
    const worklet = new AudioWorkletNode(this.capture, 'duplex-pcm');
    this.worklet = worklet;
    worklet.onprocessorerror = () => this.close('microphone');
    let frames = 0,
      peak = 0;
    worklet.port.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
      if (this.ended || this.ws?.readyState !== WebSocket.OPEN) return;
      if (this.ws.bufferedAmount > 96000) return this.close('backpressure');
      const pcm = new Int16Array(data);
      if (this.muted) pcm.fill(0);
      for (const sample of pcm) peak = Math.max(peak, Math.abs(sample) / 32768);
      this.ws.send(data);
      this.sent += pcm.length / 16000;
      if (++frames % 5 === 0) {
        this.handlers.activity(this.sent, this.received, peak);
        peak = 0;
      }
    };
    this.capture.createMediaStreamSource(mic).connect(worklet).connect(this.capture.destination);
    window.clearTimeout(this.deadline);
    this.handlers.ready(caps);
  }

  private output(data: Output) {
    if (
      data.type === 'response.interrupted' ||
      data.yielded ||
      ['stop', 'pause'].includes(data.playback || '')
    ) {
      this.stopPlayback();
      if (data.type === 'response.interrupted') this.interrupting = false;
      this.handlers.interrupted();
    }
    if (this.interrupting) return;
    if (data.text) this.handlers.text(data.text);
    if (data.end_of_turn) this.handlers.text('\n');
    if (!data.audio || !this.caps) return;
    const pcm = new Int16Array(Uint8Array.from(atob(data.audio), (c) => c.charCodeAt(0)).buffer);
    if (!pcm.length) return;
    const ctx = this.playback;
    const buffer = ctx.createBuffer(1, pcm.length, this.caps.output_audio_rate);
    const values = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) values[i] = pcm[i] / 32768;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    this.sources.add(source);
    source.onended = () => this.sources.delete(source);
    const start = Math.max(ctx.currentTime + 0.02, this.nextPlay);
    if (start - ctx.currentTime > 15) return this.close('backpressure');
    source.start(start);
    this.nextPlay = start + buffer.duration;
    this.received += buffer.duration;
  }

  private stopPlayback() {
    for (const source of this.sources) source.stop();
    this.sources.clear();
    this.nextPlay = 0;
  }

  private send(event: object) {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(event));
  }

  sendText(text: string) {
    if (this.caps?.input.includes('text')) this.send({ event: 'input.text', text });
  }

  interrupt() {
    if (!this.caps?.interrupt || this.interrupting) return;
    this.interrupting = true;
    this.stopPlayback();
    this.send({ event: 'response.interrupt' });
  }

  close(reason?: string) {
    if (this.ended) return;
    this.ended = true;
    window.clearTimeout(this.deadline);
    this.stopPlayback();
    this.mic?.getTracks().forEach((track) => track.stop());
    this.worklet?.port.close();
    this.worklet?.disconnect();
    void this.capture.close();
    void this.playback.close();
    this.send({ event: 'session.cancel' });
    this.ws?.close();
    this.handlers.closed(reason);
  }
}
