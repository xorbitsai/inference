/* eslint-disable @typescript-eslint/no-require-imports -- Install browser stubs before loading the session. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'node:test';
import { runInNewContext } from 'node:vm';
import type { DuplexActivity, Microphones } from './duplex-session';

const sockets: FakeSocket[] = [];
class FakeSocket {
  static OPEN = 1;
  readyState = 1;
  bufferedAmount = 0;
  sent: (string | ArrayBuffer)[] = [];
  onopen!: () => void;
  onmessage!: (message: { data: string }) => Promise<void>;
  constructor(
    public url: string,
    public protocol: string
  ) {
    sockets.push(this);
  }
  send(data: string | ArrayBuffer) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
  }
  message(data: object) {
    return this.onmessage({ data: JSON.stringify(data) });
  }
}

const worklets: FakeWorklet[] = [];
class FakeWorklet {
  port = { onmessage: (() => {}) as (event: { data: ArrayBuffer }) => void, close() {} };
  constructor() {
    worklets.push(this);
  }
  connect() {}
  disconnect() {}
}
let stopped = 0;
let played = 0;
class FakeAudio {
  audioWorklet = { addModule: async () => {} };
  currentTime = 0;
  async resume() {}
  async close() {}
  createMediaStreamSource() {
    return { connect() {}, disconnect() {} };
  }
  createBuffer() {
    return { duration: 0.2, getChannelData: () => new Float32Array(1) };
  }
  createBufferSource() {
    return {
      connect() {},
      start() {
        played++;
      },
      stop() {
        stopped++;
      },
    };
  }
}

Object.assign(globalThis, {
  window: globalThis,
  WebSocket: FakeSocket,
  AudioContext: FakeAudio,
  AudioWorkletNode: FakeWorklet,
});
let released = 0;
const devices = ['headset', 'built-in'].map((deviceId) => ({
  kind: 'audioinput',
  deviceId,
  label: deviceId,
}));
const mediaDevices = Object.assign(new EventTarget(), {
  enumerateDevices: async () => devices,
  getUserMedia: async ({ audio }: { audio: { deviceId?: { exact: string } } }) => {
    const deviceId = audio.deviceId?.exact ?? 'headset';
    if (!devices.some((d) => d.deviceId === deviceId)) throw new Error('missing');
    const track = { getSettings: () => ({ deviceId }), stop: () => released++ };
    return { getTracks: () => [track], getAudioTracks: () => [track] };
  },
});
Object.defineProperty(globalThis, 'navigator', {
  configurable: true,
  value: { mediaDevices },
});
for (const [name, exports] of Object.entries({
  '@/lib/auth-storage': { getAccessToken: () => 'browser-test' },
  '@/lib/request': { refreshAccessTokenIfExpiring: async () => {} },
})) {
  const filename = require.resolve(name);
  require.cache[filename] = { exports } as NodeJS.Module;
}
const { DuplexSession } = require('./duplex-session') as typeof import('./duplex-session');

it('authenticates before opening the mic, streams both ways, and releases playback and capture', async () => {
  let ready = false;
  const replies: string[] = [];
  const session = new DuplexSession({
    ready: () => {
      ready = true;
    },
    activity() {},
    microphones() {},
    interrupted() {},
    text: (chunk) => replies.push(chunk),
    closed() {},
  });
  await session.start('ws://localhost/live');
  const [socket] = sockets;
  socket.onopen();
  assert.equal(socket.url, 'ws://localhost/live');
  assert.equal(socket.protocol, 'xinference.realtime.v1');
  assert.deepEqual(JSON.parse(socket.sent[0] as string), {
    event: 'session.authenticate',
    token: 'browser-test',
  });
  assert.equal(JSON.parse(socket.sent[1] as string).task, 'full_duplex');
  assert.equal(ready, false);
  await socket.message({
    event: 'session.started',
    capabilities: {
      input: ['audio', 'text'],
      output_audio_rate: 48000,
      unit_ms: 80,
      interrupt: false,
    },
  });
  assert.equal(ready, true);
  const [worklet] = worklets;
  const pcm = new Int16Array([8, 16]);
  worklet.port.onmessage({ data: pcm.buffer });
  assert.equal(socket.sent[2], pcm.buffer);
  await socket.message({ event: 'output', data: { audio: 'AAA=', text: 'hello' } });
  assert.equal(played, 1);
  assert.deepEqual(replies, ['hello']);
  session.interrupt();
  assert.equal(socket.sent.length, 3);
  assert.equal(session.sendText('continue'), true);
  assert.deepEqual(JSON.parse(socket.sent[3] as string), { event: 'input.text', text: 'continue' });
  session.muted = true;
  worklet.port.onmessage({ data: pcm.buffer });
  assert.deepEqual([...new Int16Array(socket.sent[4] as ArrayBuffer)], [0, 0]);
  await socket.message({ event: 'output', data: { yielded: true } });
  assert.equal(stopped, 1);
  session.close();
  session.close();
  assert.equal(released, 1);
  assert.equal(socket.readyState, 3);
  assert.equal(JSON.parse(socket.sent[5] as string).event, 'session.cancel');
  assert.equal(session.sendText('after close'), false);
});

it('reports real audio progress and switches microphones without reopening or unmuting', async () => {
  const stats: DuplexActivity[] = [];
  const inputs: Microphones[] = [];
  const initialReleased = released;
  const session = new DuplexSession({
    ready() {},
    activity: (value) => stats.push(value),
    microphones: (value) => inputs.push(value),
    interrupted() {},
    text() {},
    closed() {},
  });
  await session.start('ws://localhost/live');
  const socket = sockets.at(-1)!;
  socket.onopen();
  await socket.message({
    event: 'session.started',
    capabilities: { input: ['audio', 'text'], unit_ms: 80, output_audio_rate: 48000 },
  });
  const worklet = worklets.at(-1)!;
  const feed = (value: number, count = 5) => {
    for (let i = 0; i < count; i++) {
      worklet.port.onmessage({ data: new Int16Array(640).fill(value).buffer });
    }
  };
  try {
    assert.deepEqual(inputs[0], { selected: 'headset', devices });
    await socket.message({ event: 'output', data: { unit_done: true, listening: true } });
    await socket.message({ event: 'output', data: { text: 'hello' } });
    await socket.message({ event: 'output', data: { listening: false } });
    feed(0, 75);
    assert.equal(stats.at(-1)?.quiet, true);
    assert.equal(stats.at(-1)?.processed, 0.16);
    await assert.rejects(session.selectMicrophone('missing'), /missing/);
    assert.equal(released, initialReleased);
    session.muted = true;
    await session.selectMicrophone('built-in');
    feed(16384, 75);
    assert.equal(released, initialReleased + 1);
    assert.equal(inputs.at(-1)?.selected, 'built-in');
    assert.equal(stats.at(-1)?.quiet, false);
    assert.equal(stats.at(-1)?.peak, 0);
    assert.equal(session.sendText('你好'), true);
    assert.deepEqual(JSON.parse(socket.sent.at(-1) as string), {
      event: 'input.text',
      text: '你好',
    });
    session.muted = false;
    feed(16384);
    assert.equal(stats.at(-1)?.peak, 0.5);
    assert.equal(sockets.at(-1), socket);
    const pending = session.selectMicrophone('headset');
    session.close();
    await pending;
    assert.equal(released, initialReleased + 3);
  } finally {
    session.close();
  }
});

it('keeps the PCM clock running through missing input channels', () => {
  const sent: ArrayBuffer[] = [];
  const code = readFileSync(resolve(__dirname, '../../../../public/duplex-pcm.js'), 'utf8');
  const processor = runInNewContext(code, {
    AudioWorkletProcessor: class {
      port = { postMessage: (data: ArrayBuffer) => sent.push(data) };
    },
    registerProcessor: (_name: string, Worklet: new () => unknown) => new Worklet(),
  });
  const output = [[new Float32Array(128)]];
  for (let i = 0; i < 5; i++) processor.process([[]], output);
  assert.deepEqual(new Int16Array(sent[0]), new Int16Array(640));
  for (let i = 0; i < 5; i++) processor.process([[new Float32Array(128).fill(0.5)]], output);
  assert.deepEqual(new Int16Array(sent[1]), new Int16Array(640).fill(16384));
});
