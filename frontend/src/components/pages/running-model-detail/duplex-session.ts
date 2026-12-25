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
  unit_done?: boolean;
  listening?: boolean;
  text?: string;
  audio?: string;
  yielded?: boolean;
  playback?: string;
  end_of_turn?: boolean;
}

export interface DuplexActivity {
  input: number;
  processed: number;
  output: number;
  peak: number;
  quiet: boolean;
}

export interface Microphones {
  selected: string;
  devices: { deviceId: string; label: string }[];
}

export interface DuplexHandlers {
  ready: (caps: DuplexCapabilities) => void;
  text: (chunk: string) => void;
  activity: (stats: DuplexActivity) => void;
  microphones: (inputs: Microphones) => void;
  interrupted: () => void;
  closed: (reason?: string) => void;
}

export class DuplexSession {
  private capture = new AudioContext({ sampleRate: 16000 });
  private playback = new AudioContext();
  private ws?: WebSocket;
  private mic?: MediaStream;
  private source?: MediaStreamAudioSourceNode;
  private micRequest = 0;
  private worklet?: AudioWorkletNode;
  private deadline?: number;
  private caps?: DuplexCapabilities;
  private ended = false;
  private sent = 0;
  private processed = 0;
  private quietFrames = 0;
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

  private refreshMicrophones = async () => {
    const track = this.mic?.getAudioTracks()[0];
    if (!track || this.ended) return;
    const selected = track.getSettings().deviceId ?? '';
    const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
    if (this.ended || track !== this.mic?.getAudioTracks()[0]) return;
    const inputs = devices.filter((device) => device.kind === 'audioinput' && device.deviceId);
    this.handlers.microphones({
      selected,
      devices: inputs.some((device) => device.deviceId === selected)
        ? inputs
        : [{ deviceId: selected, label: track.label }, ...inputs],
    });
  };

  async selectMicrophone(deviceId?: string) {
    if (this.ended || !this.worklet) return;
    const request = ++this.micRequest;
    const mic = await navigator.mediaDevices.getUserMedia({
      audio: {
        ...(deviceId && { deviceId: { exact: deviceId } }),
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    if (this.ended || request !== this.micRequest) {
      mic.getTracks().forEach((track) => track.stop());
      return;
    }
    // Keep the original input running until the replacement is ready.
    let source;
    try {
      source = this.capture.createMediaStreamSource(mic);
      source.connect(this.worklet);
    } catch (error) {
      mic.getTracks().forEach((track) => track.stop());
      throw error;
    }
    this.source?.disconnect();
    this.mic?.getTracks().forEach((track) => track.stop());
    this.source = source;
    this.mic = mic;
    this.quietFrames = 0;
    mic.getAudioTracks()[0].onended = () => {
      if (this.mic === mic) this.close('microphone');
    };
    await this.refreshMicrophones();
  }

  private async startMic(caps: DuplexCapabilities) {
    if (!caps.input.includes('audio') || this.caps) return this.close('audio');
    this.caps = caps;
    await this.capture.audioWorklet.addModule('/duplex-pcm.js');
    if (this.ended) return;
    const worklet = new AudioWorkletNode(this.capture, 'duplex-pcm', {
      channelCount: 1,
      channelCountMode: 'explicit',
      outputChannelCount: [1],
    });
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
        // Three seconds below -50 dBFS suggests a silent or very weak input.
        this.quietFrames = this.muted || peak >= 0.00316 ? 0 : this.quietFrames + 1;
        this.handlers.activity({
          input: this.sent,
          processed: this.processed,
          output: this.received,
          peak,
          quiet: this.quietFrames >= 15,
        });
        peak = 0;
      }
    };
    await this.selectMicrophone();
    if (this.ended) return;
    navigator.mediaDevices.addEventListener('devicechange', this.refreshMicrophones);
    worklet.connect(this.capture.destination);
    window.clearTimeout(this.deadline);
    this.handlers.ready(caps);
  }

  private output(data: Output) {
    // Omni engines acknowledge each unit separately. Clocked models return a
    // listening decision with each step. Text/audio deltas alone aren't acks.
    if (this.caps && (data.unit_done || data.listening !== undefined)) {
      this.processed += this.caps.unit_ms / 1000;
    }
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
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(event));
    return true;
  }

  sendText(text: string) {
    return !!this.caps?.input.includes('text') && this.send({ event: 'input.text', text });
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
    navigator.mediaDevices.removeEventListener('devicechange', this.refreshMicrophones);
    this.source?.disconnect();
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
