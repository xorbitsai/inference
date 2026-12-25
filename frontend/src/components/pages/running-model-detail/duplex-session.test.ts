/* eslint-disable @typescript-eslint/no-require-imports -- Install browser stubs before loading the session. */
import assert from 'node:assert/strict';
import { it } from 'node:test';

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
    return { connect: () => worklets[0] };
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
const mic = { getTracks: () => [{ stop: () => released++ }], getAudioTracks: () => [{}] };
Object.defineProperty(globalThis, 'navigator', {
  configurable: true,
  value: { mediaDevices: { getUserMedia: async () => mic } },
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
  session.sendText('continue');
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
});
