import assert from 'node:assert/strict';
import { it } from 'node:test';
import { EventStreamController, postEventStreamFetcher } from './eventStream';

for (const [name, newline] of [
  ['LF', '\n'],
  ['CRLF', '\r\n'],
]) {
  it('reads ' + name + ' events split across network and UTF-8 boundaries', async (t) => {
    const bytes = new TextEncoder().encode(
      [': keep-alive', 'data: {"text":"你好"}', 'data: {"text":"world"}', 'data: [DONE]', ''].join(
        newline + newline
      )
    );
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        for (const byte of bytes) controller.enqueue(Uint8Array.of(byte));
        controller.close();
      },
    });
    t.mock.method(globalThis, 'fetch', async () => new Response(stream));
    const seen: string[] = [];
    await postEventStreamFetcher<{ text: string }>(
      {
        url: '/v1/chat/completions',
        data: { stream: true },
        options: {
          onData: (value) => seen.push(value.text),
          onError: (msg) => seen.push(msg),
          onEnd: () => seen.push('done'),
        },
      },
      new EventStreamController()
    );
    assert.deepEqual(seen, ['你好', 'world', 'done']);
  });
}

it('handles multiple upstream events in one read, including structured errors', async (t) => {
  t.mock.method(
    globalThis,
    'fetch',
    async () =>
      new Response('data: {"text":"one"}\r\n\r\ndata: {"error":{"message":"unavailable"}}\n\n')
  );
  const seen: string[] = [];
  await postEventStreamFetcher<{ text: string }>(
    {
      url: '/v1/chat/completions',
      data: { stream: true },
      options: { onData: (value) => seen.push(value.text), onError: (msg) => seen.push(msg) },
    },
    new EventStreamController()
  );
  assert.deepEqual(seen, ['one', 'unavailable']);
});

it('reports a gateway error returned before streaming starts', async (t) => {
  t.mock.method(globalThis, 'fetch', async () =>
    Response.json({ error: { message: 'Provider failed' } }, { status: 502 })
  );
  const seen: string[] = [];
  await postEventStreamFetcher(
    {
      url: '/v1/chat/completions',
      data: { stream: true },
      options: { onData: () => assert.fail(), onError: (msg) => seen.push(msg) },
    },
    new EventStreamController()
  );
  assert.deepEqual(seen, ['Provider failed']);
});
