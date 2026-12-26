/* eslint-disable @typescript-eslint/no-require-imports -- Install browser stubs before loading the session. */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { it } from 'node:test';
import { runInNewContext } from 'node:vm';
import type { DuplexActivity, Microphones } from './duplex-session';

const amphionCapabilities = {
  input: ['audio', 'text'],
  unit_ms: 80,
  output_audio_rate: 48000,
  initial_text_silence_ms: 2000,
};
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
  value: { mediaDevices, userAgent: 'jsdom' },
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
    endReply() {},
    reply: (chunk) => replies.push(chunk),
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
  const pcm = new Int16Array(640).fill(4096);
  for (let i = 0; i < 3; i++) worklet.port.onmessage({ data: pcm.buffer });
  assert.equal(socket.sent[2], pcm.buffer);
  await socket.message({ event: 'output', data: { audio: 'AAA=', text: 'hello' } });
  assert.equal(played, 1);
  assert.deepEqual(replies, ['hello']);
  session.interrupt();
  assert.equal(socket.sent.length, 5);
  assert.equal(session.sendText('continue'), true);
  assert.deepEqual(JSON.parse(socket.sent[5] as string), { event: 'input.text', text: 'continue' });
  session.muted = true;
  worklet.port.onmessage({ data: new Int16Array([8, 16]).buffer });
  assert.deepEqual([...new Int16Array(socket.sent[6] as ArrayBuffer)], [0, 0]);
  await socket.message({ event: 'output', data: { yielded: true } });
  assert.equal(stopped, 1);
  session.close();
  session.close();
  assert.equal(released, 1);
  assert.equal(socket.readyState, 3);
  assert.equal(JSON.parse(socket.sent[7] as string).event, 'session.cancel');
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
    endReply() {},
    reply() {},
    closed() {},
  });
  await session.start('ws://localhost/live');
  const socket = sockets.at(-1)!;
  socket.onopen();
  await socket.message({
    event: 'session.started',
    capabilities: amphionCapabilities,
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
    assert.equal(stats.at(-1)?.input, 0);
    assert.equal(socket.sent.length, 2);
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
    assert.equal(socket.sent.length, 2);
    assert.equal(session.sendText('你好'), true);
    assert.deepEqual(socket.sent[2], new ArrayBuffer(64000));
    assert.deepEqual(JSON.parse(socket.sent.at(-1) as string), {
      event: 'input.text',
      text: '你好',
    });
    feed(16384);
    assert.deepEqual(new Int16Array(socket.sent.at(-1) as ArrayBuffer), new Int16Array(640));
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

const { DuplexPlayback } = require('./duplex-playback') as typeof import('./duplex-playback');
const { DuplexChat } = require('./duplex-chat') as typeof import('./duplex-chat');

function playbackClock() {
  const starts: number[] = [];
  let cancelled = 0;
  const clock = {
    currentTime: 0,
    createBuffer(_channels: number, length: number, rate: number) {
      return { duration: length / rate, getChannelData: () => new Float32Array(length) };
    },
    createBufferSource() {
      return {
        connect() {},
        start(at: number) {
          starts.push(at);
        },
        stop() {
          cancelled++;
        },
      };
    },
  };
  const player = new DuplexPlayback(clock as unknown as AudioContext);
  function enqueue(at: number, seconds: number, unit = 1000, rate = 24000) {
    clock.currentTime = at;
    player.enqueue(Buffer.alloc(Math.round(seconds * rate) * 2).toString('base64'), rate, unit);
  }
  return { clock, player, starts, enqueue, cancelled: () => cancelled };
}

it('bridges a short MiniCPM-o first packet and schedules subsequent audio sample-contiguously', () => {
  const { player, starts, enqueue, clock } = playbackClock();
  // Measured SGLang-Omni timing: 160 ms of audio, then a 1.08 s wait.
  enqueue(6.052, 0.16);
  assert.equal(player.playing, false);
  enqueue(7.1364, 1);
  assert.equal(player.playing, true);
  enqueue(8.0552, 0.72);
  assert.equal(starts[1], starts[0] + 0.16);
  assert.equal(starts[2], starts[1] + 1);
  assert.equal(player.underruns, 0);
  player.endTurn();
  clock.currentTime = 10;
  assert.equal(player.playing, false);
  enqueue(11, 0.84);
  assert.ok(starts[3] - 11 < 0.4);
  enqueue(12.05, 1);
  assert.equal(starts[4], starts[3] + 0.84);
  assert.equal(player.underruns, 0);
});

it('keeps the 80 ms clock responsive, recovers from starvation and cancels pending starts', () => {
  const { player, enqueue, starts, cancelled } = playbackClock();
  enqueue(1, 0.074, 80, 48000);
  assert.ok(starts[0] < 1.1);
  enqueue(1.13, 0.16, 80, 48000);
  assert.equal(starts[1], starts[0] + 0.074);
  enqueue(2, 0.16, 80, 48000);
  assert.equal(player.underruns, 1);
  player.stop();
  assert.equal(cancelled(), 3);
  assert.equal(player.queued, 0);
  enqueue(2.01, 0.16, 80, 48000);
  assert.ok(starts[3] < 2.1);
  assert.equal(player.underruns, 1);
});

it('keeps overlapping speech and typed messages separate without fabricating microphone text', () => {
  let items: import('./duplex-chat').DuplexMessage[] = [];
  const chat = new DuplexChat((value) => {
    items = value;
  });
  chat.microphone(0, 0.2);
  assert.equal(items.length, 0);
  chat.microphone(0.2, 0.2);
  const first = items;
  chat.append('one', 0);
  chat.microphone(0.15, 0.2);
  chat.send('switch');
  chat.append(' two', 1);
  chat.endReply();
  chat.microphone(0, 0.6);
  chat.microphone(0.2, 0.2);
  chat.append('三', 0.8);
  assert.equal(first.length, 1);
  assert.equal(first[0].seconds, 0.2);
  assert.deepEqual(
    items.map((m) => [m.role, m.text, m.seconds]),
    [
      ['user', '', 0.4],
      ['assistant', 'one two', 1],
      ['user', 'switch', 0],
      ['user', '', 0.2],
      ['assistant', '三', 0.8],
    ]
  );
  for (let i = 0; i < 250; i++) chat.send(String(i));
  assert.equal(items.length, 200);
  chat.clear();
  assert.deepEqual(items, []);
});

for (const hidden of [false, true]) {
  it(
    'opens the system input ahead of virtual devices ' +
      (hidden ? 'after permission' : 'on first request'),
    async (t) => {
      const systemId = hidden ? 'opaque-alias' : 'default';
      const list = [
        { deviceId: 'lark', label: 'LarkAudioDevice (Virtual)' },
        { deviceId: 'airpods', label: 'AirPods (Bluetooth)' },
        { deviceId: systemId, label: 'Default - AirPods (Bluetooth)' },
      ].map((d) => ({ ...d, kind: 'audioinput' }));
      const opened: string[] = [];
      const stopped: string[] = [];
      const inputs: Microphones[] = [];
      t.mock.method(mediaDevices, 'enumerateDevices', async () =>
        hidden && !opened.length ? [] : list
      );
      t.mock.method(mediaDevices, 'getUserMedia', async ({ audio }: MediaStreamConstraints) => {
        const id =
          ((audio as MediaTrackConstraints).deviceId as ConstrainDOMStringParameters)?.exact ??
          'lark';
        assert.ok(typeof id === 'string');
        opened.push(id);
        const track = { getSettings: () => ({ deviceId: id }), stop: () => stopped.push(id) };
        return { getAudioTracks: () => [track], getTracks: () => [track] };
      });
      const source = t.mock.method(FakeAudio.prototype, 'createMediaStreamSource');
      const session = new DuplexSession({
        ready() {},
        activity() {},
        interrupted() {},
        endReply() {},
        reply() {},
        closed() {},
        microphones: (value) => inputs.push(value),
      });
      try {
        await session.start('ws://localhost/mini');
        const socket = sockets.at(-1)!;
        socket.onopen();
        await socket.message({
          event: 'session.started',
          capabilities: { input: ['audio'], unit_ms: 1000, output_audio_rate: 24000 },
        });
        assert.deepEqual(opened, hidden ? ['lark', systemId] : [systemId]);
        assert.deepEqual(stopped, hidden ? ['lark'] : []);
        assert.equal(source.mock.callCount(), 1);
        assert.equal(inputs[0].selected, systemId);
        assert.equal(inputs[0].devices[0].deviceId, systemId);
        await session.selectMicrophone('airpods');
        mediaDevices.dispatchEvent(new Event('devicechange'));
        await new Promise((resolve) => setTimeout(resolve, 0));
        assert.equal(inputs.at(-1)?.selected, 'airpods');
        assert.equal(opened.at(-1), 'airpods');
      } finally {
        session.close();
      }
      assert.deepEqual(stopped, opened);
    }
  );
}

it('waits through opening silence and clicks, preserves onset and never gates the live clock', () => {
  const { DuplexOnset } = require('./duplex-onset') as typeof import('./duplex-onset');
  const onset = new DuplexOnset();
  const blocks = Array.from({ length: 310 }, () => new ArrayBuffer(1280));
  for (let i = 0; i < 300; i++) {
    assert.deepEqual(onset.push(blocks[i], i === 12 ? 0.7 : 0.001), []);
  }
  assert.deepEqual(onset.push(blocks[300], 0.12), []);
  assert.deepEqual(onset.push(blocks[301], 0.06), []);
  const sent = onset.push(blocks[302], 0.05);
  assert.equal(sent.length, 10);
  sent.forEach((b, i) => assert.equal(b, blocks[293 + i]));
  for (let i = 303; i < 310; i++) assert.equal(onset.push(blocks[i], 0)[0], blocks[i]);
  onset.resetPending();
  assert.equal(onset.push(blocks[0], 0)[0], blocks[0]);
});

it('publishes a quiet first word across meter updates and never prepends a pause after voice', async () => {
  const stats: DuplexActivity[] = [];
  const session = new DuplexSession({
    ready() {},
    activity: (value) => stats.push(value),
    microphones() {},
    interrupted() {},
    endReply() {},
    reply() {},
    closed() {},
  });
  await session.start('ws://localhost/live');
  const socket = sockets.at(-1)!;
  socket.onopen();
  await socket.message({
    event: 'session.started',
    capabilities: amphionCapabilities,
  });
  try {
    for (const sample of [0, 0, 0, 170, 170, 170]) {
      worklets.at(-1)!.port.onmessage({ data: new Int16Array(640).fill(sample).buffer });
    }
    assert.equal(stats[0].input, 0);
    assert.ok(stats[1].input > 0 && stats[1].rms >= 0.005);
    assert.equal(session.sendText('more'), true);
    assert.equal(socket.sent.length, 2 + 6 + 1);
  } finally {
    session.close();
  }
});

it('discards the microphone prefix and voice evidence on mute or device change', () => {
  const { DuplexOnset } = require('./duplex-onset') as typeof import('./duplex-onset');
  const onset = new DuplexOnset();
  const old = new ArrayBuffer(1280);
  const current = new ArrayBuffer(1280);
  onset.push(old, 0.1);
  onset.push(old, 0.1);
  onset.resetPending();
  assert.deepEqual(onset.push(current, 0.1), []);
  assert.deepEqual(onset.push(current, 0.1), []);
  const sent = onset.push(current, 0.1);
  assert.equal(sent.length, 3);
  assert.ok(sent.every((frame) => frame === current));
});

it('gates tools before capture and uses the custom model clock and prefix for text', async () => {
  const { JSDOM } = require('jsdom');
  const dom = new JSDOM('<body></body>', { url: 'https://localhost' });
  Object.assign(dom.window, { isSecureContext: true, AudioContext: FakeAudio });
  Object.assign(globalThis, {
    window: dom.window,
    document: dom.window.document,
    HTMLElement: dom.window.HTMLElement,
    IS_REACT_ACT_ENVIRONMENT: true,
  });
  const { act, createElement } = require('react') as typeof import('react');
  const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
  const labels = {
    'runningModels.detail.duplexPrefix': 'Please reply: ',
    'runningModels.detail.duplexExample': 'What time is it?',
  };
  const t = (key: keyof typeof labels) => labels[key] ?? key;
  require.cache[require.resolve('@/contexts/i18n-context')] = {
    exports: { useI18n: () => ({ t }) },
  } as NodeJS.Module;
  const { DuplexPanel } =
    require('./panels/duplex-panel') as typeof import('./panels/duplex-panel');
  const root = createRoot(document.body);
  const click = (text: string) =>
    act(async () =>
      Array.from(document.querySelectorAll('button'))
        .find((b) => b.textContent === text)!
        .click()
    );
  try {
    await act(async () =>
      root.render(createElement(DuplexPanel, { modelName: 'custom-voice', modelUid: 'live' }))
    );
    await click('runningModels.detail.duplexStart');
    const delegation = sockets.at(-1)!;
    const previousWorklets = worklets.length;
    delegation.onopen();
    await act(async () =>
      delegation.message({
        event: 'session.started',
        capabilities: { ...amphionCapabilities, tools: true, tool_names: ['delegate'] },
      })
    );
    assert.equal(
      document.querySelector('[role="alert"]')?.textContent,
      'runningModels.detail.duplexToolsRequired'
    );
    assert.deepEqual(JSON.parse(delegation.sent.at(-1) as string), { event: 'session.cancel' });
    assert.equal(worklets.length, previousWorklets);
    await click('runningModels.detail.duplexStart');
    const socket = sockets.at(-1)!;
    socket.onopen();
    await act(async () =>
      socket.message({
        event: 'session.started',
        capabilities: amphionCapabilities,
      })
    );
    await click('What time is it?');
    const field = document.querySelector('textarea')!;
    await act(async () => {
      Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value')!.set!.call(
        field,
        ' Next question '
      );
      field.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
    });
    await act(async () => field.form!.requestSubmit());
    assert.deepEqual(socket.sent[2], new ArrayBuffer(64000));
    assert.deepEqual(
      socket.sent.slice(3).map((frame) => JSON.parse(frame as string)),
      [
        { event: 'input.text', text: 'Please reply: What time is it?' },
        { event: 'input.text', text: 'Please reply: Next question' },
      ]
    );
    await act(async () => socket.message({ event: 'output', data: { type: 'input.rejected' } }));
    assert.equal(
      document.querySelector('[role="alert"]')?.textContent,
      'runningModels.detail.duplexInputRejected'
    );
    assert.equal(socket.readyState, FakeSocket.OPEN);
  } finally {
    await act(async () => root.unmount());
    dom.window.close();
    Object.assign(globalThis, { window: globalThis });
  }
});
