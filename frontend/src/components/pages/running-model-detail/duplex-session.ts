import { DuplexOnset } from './duplex-onset';
import { DuplexPlayback } from './duplex-playback';
import { NO_AUTH } from '@/constants';
import { getAccessToken } from '@/lib/auth-storage';
import { refreshAccessTokenIfExpiring } from '@/lib/request';

export interface DuplexCapabilities {
  input: string[];
  initial_text_silence_ms?: number;
  tools?: boolean;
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
  elapsed: number;
  interval: number;
  processed: number;
  output: number;
  peak: number;
  rms: number;
  quiet: boolean;
  playing: boolean;
  queued: number;
  underruns: number;
}

export interface Microphones {
  selected: string;
  devices: { deviceId: string; label: string }[];
}

async function microphoneInputs() {
  const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
  const inputs = devices.filter((device) => device.kind === 'audioinput' && device.deviceId);
  // Some browsers expose the system alias with an opaque device ID.
  const preferred =
    inputs.find((d) => d.deviceId === 'default') ??
    inputs.find((d) =>
      /^(?:default|系统默认|默认|系統預設|預設|デフォルト|기본값)\s*[-–—]\s*/i.test(d.label)
    );
  return {
    preferred: preferred?.deviceId,
    inputs: preferred ? [preferred, ...inputs.filter((d) => d !== preferred)] : inputs,
  };
}

function openMicrophone(deviceId?: string) {
  return navigator.mediaDevices.getUserMedia({
    audio: {
      deviceId: deviceId ? { exact: deviceId } : { ideal: 'default' },
      channelCount: 1,
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
}

export interface DuplexHandlers {
  ready: (caps: DuplexCapabilities) => void;
  reply: (chunk: string, seconds: number) => void;
  endReply: () => void;
  activity: (stats: DuplexActivity) => void;
  microphones: (inputs: Microphones) => void;
  interrupted: () => void;
  inputRejected?: () => void;
  closed: (reason?: string) => void;
}

export class DuplexSession {
  private capture = new AudioContext({ sampleRate: 16000 });
  private playback = new AudioContext();
  private ws?: WebSocket;
  private mic?: MediaStream;
  private micId?: string;
  private source?: MediaStreamAudioSourceNode;
  private micRequest = 0;
  private worklet?: AudioWorkletNode;
  private deadline?: number;
  private caps?: DuplexCapabilities;
  private ended = false;
  private sent = 0;
  private elapsed = 0;
  private onset = new DuplexOnset();
  private processed = 0;
  private quietFrames = 0;
  private received = 0;
  private player = new DuplexPlayback(this.playback);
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
    const { inputs } = await microphoneInputs();
    if (this.ended || track !== this.mic?.getAudioTracks()[0]) return;
    const selected = track.getSettings().deviceId || this.micId || '';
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
    const stale = () => this.ended || request !== this.micRequest;
    let target = deviceId || (await microphoneInputs()).preferred;
    if (stale()) return;
    let mic = await openMicrophone(target);
    if (!target && !stale()) {
      // Permission can reveal the alias for the first time. Resolve it before
      // attaching any microphone to the worklet, even for the first frame.
      const { preferred } = await microphoneInputs();
      if (preferred && !stale() && mic.getAudioTracks()[0].getSettings().deviceId !== preferred) {
        const initial = mic;
        target = preferred;
        try {
          mic = await openMicrophone(target);
        } finally {
          initial.getTracks().forEach((track) => track.stop());
        }
      }
    }
    if (stale()) {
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
    this.micId = target;
    this.onset.resetPending();
    this.quietFrames = 0;
    mic.getAudioTracks()[0].onended = () => {
      if (this.mic === mic) this.close('microphone');
    };
    await this.refreshMicrophones();
  }

  private async startMic(caps: DuplexCapabilities) {
    if (caps.tools) return this.close('tools_required');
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
    let power = 0,
      samples = 0;
    let frames = 0,
      peak = 0;
    worklet.port.onmessage = ({ data }: MessageEvent<ArrayBuffer>) => {
      if (this.ended || this.ws?.readyState !== WebSocket.OPEN) return;
      if (this.ws.bufferedAmount > 96000) return this.close('backpressure');
      const pcm = new Int16Array(data);
      if (this.muted) pcm.fill(0);
      let framePower = 0;
      for (const sample of pcm) {
        const value = sample / 32768;
        peak = Math.max(peak, Math.abs(value));
        framePower += value * value;
      }
      samples += pcm.length;
      power += framePower;
      this.elapsed += pcm.length / 16000;
      const rms = Math.sqrt(framePower / pcm.length);
      const opening = !this.onset.started;
      if (opening && this.muted) {
        this.onset.resetPending();
      } else {
        for (const frame of this.onset.push(data, rms)) this.sendAudio(this.ws, frame);
      }
      // Publish the first voice bubble immediately, even when a short word
      // straddles two activity updates and its average level is below threshold.
      const firstVoice = opening && this.onset.started;
      if (++frames === 5 || firstVoice) {
        frames = 0;
        // Three seconds below -50 dBFS suggests a silent or very weak input.
        this.quietFrames = this.muted || peak >= 0.00316 ? 0 : this.quietFrames + 1;
        this.handlers.activity({
          input: this.sent,
          elapsed: this.elapsed,
          interval: samples / 16000,
          rms: firstVoice ? rms : Math.sqrt(power / samples),
          processed: this.processed,
          output: this.received,
          peak,
          quiet: this.quietFrames >= 15,
          playing: this.player.playing,
          queued: this.player.queued,
          underruns: this.player.underruns,
        });
        samples = 0;
        power = 0;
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
    if (data.type === 'input.rejected') return this.handlers.inputRejected?.();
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
      this.player.stop();
      this.handlers.endReply();
      if (data.type === 'response.interrupted') {
        this.interrupting = false;
        this.handlers.interrupted();
      }
      return;
    }
    if (this.interrupting || !this.caps) return;
    const duration = data.audio
      ? this.player.enqueue(data.audio, this.caps.output_audio_rate, this.caps.unit_ms)
      : 0;
    this.received += duration;
    if (data.text || duration) this.handlers.reply(data.text || '', duration);
    if (data.end_of_turn) {
      this.player.endTurn();
      this.handlers.endReply();
    }
  }

  private send(event: object) {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    this.ws.send(JSON.stringify(event));
    return true;
  }

  private sendAudio(ws: WebSocket, frame: ArrayBuffer) {
    ws.send(frame);
    this.sent += frame.byteLength / 32000;
  }

  sendText(text: string) {
    if (!this.caps?.input.includes('text') || this.ws?.readyState !== WebSocket.OPEN) return false;
    // Only after the user submits text. Never flush unvoiced microphone data.
    const initialPauseMs = this.caps.initial_text_silence_ms ?? 0;
    if (!this.onset.started && initialPauseMs > 0) {
      this.sendAudio(this.ws, new ArrayBuffer(32 * Math.min(initialPauseMs, 2000)));
    }
    if (!this.send({ event: 'input.text', text })) return false;
    this.onset.start();
    return true;
  }

  interrupt() {
    if (!this.caps?.interrupt || this.interrupting) return;
    this.interrupting = true;
    this.player.stop();
    this.send({ event: 'response.interrupt' });
  }

  close(reason?: string) {
    if (this.ended) return;
    this.ended = true;
    this.onset.resetPending();
    window.clearTimeout(this.deadline);
    this.player.stop();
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
