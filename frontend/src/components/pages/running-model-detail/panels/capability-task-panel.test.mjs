import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import test from 'node:test';
import { runInThisContext } from 'node:vm';
import React, { act } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { JSDOM } from 'jsdom';
import ts from 'typescript';

const require = createRequire(import.meta.url);
const source = readFileSync(new URL('./capability-task-panel.tsx', import.meta.url), 'utf8');
const { outputText } = ts.transpileModule(source, {
  compilerOptions: {
    module: ts.ModuleKind.CommonJS,
    jsx: ts.JsxEmit.ReactJSX,
    esModuleInterop: true,
  },
});

test('image and video requests apply the selected Lightning mode and its step defaults', () => {
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  try {
    const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
    for (const ability of [
      'text2image',
      'image2image',
      'inpainting',
      'text2video',
      'image2video',
      'firstlastframe2video',
    ]) {
      const { transformValues } = CAPABILITY_CONFIGS[ability];
      for (const [model, enabled, expected] of [
        [{ lightning_inference_steps: 4 }, true, { use_lightning: true }],
        [
          { lightning_inference_steps: null },
          true,
          { use_lightning: true, num_inference_steps: 25 },
        ],
        [
          { lightning_inference_steps: 4 },
          false,
          { use_lightning: false, num_inference_steps: 25 },
        ],
        [{}, true, { num_inference_steps: 25 }],
      ]) {
        const request = transformValues({
          model,
          modelUid: 'video-model',
          values: { prompt: 'test', use_lightning: enabled, num_inference_steps: 25 },
        });
        const kwargs = request instanceof FormData ? request.get('kwargs') : request.kwargs;
        assert.deepEqual(JSON.parse(kwargs), expected);
      }
    }
  } finally {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  }
});

test('Try API selects the model transport and generates typed Python and Java payloads', (t) => {
  const Module = require('node:module');
  const drawerPath = require.resolve('../components/try-api-drawer.tsx');
  const originalRequire = Module.prototype.require;
  const previousCssLoader = require.extensions['.css'];
  const passThrough = ({ children }) => children;
  const empty = () => null;
  let language = 'python';
  let code;
  const mocks = {
    react: { ...React, useState: () => [language, empty] },
    'next/navigation': { useRouter: () => ({}) },
    '@/hooks/use-menu-auth': { useMenuAuth: () => ({ canAccessKeysPage: true }) },
    '@/contexts/i18n-context': { useI18n: () => ({ t: (key) => key }) },
    '@/components/ui/sheet': {
      Sheet: passThrough,
      SheetClose: passThrough,
      SheetContent: passThrough,
      SheetDescription: passThrough,
      SheetHeader: passThrough,
      SheetTitle: passThrough,
    },
    '@/components/ui/tabs': {
      Tabs: passThrough,
      TabsContent: passThrough,
      TabsList: empty,
      TabsTrigger: empty,
    },
    '@/components/ui/json-syntax-highlighter': {
      JSONSyntaxHighlighter: (props) => {
        code = props.code;
        return null;
      },
    },
  };
  Module.prototype.require = function (id) {
    return this.filename === drawerPath && Object.hasOwn(mocks, id)
      ? mocks[id]
      : originalRequire.call(this, id);
  };
  require.extensions['.css'] = empty;
  t.after(() => {
    Module.prototype.require = originalRequire;
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
    delete require.cache[drawerPath];
  });

  const { getTryApiAbility, TryApiDrawer } = require(drawerPath);
  const distilled = { width: 960, height: 544, num_frames: 121, fps: 24, seed: 11 };
  const phaiDefaults = { ...distilled, width: 768, height: 512 };
  const phaiModels = [
    ['Phai-M1-distilled', phaiDefaults],
    ['Phai-M1-dev', { ...phaiDefaults, num_inference_steps: 30, guidance_scale: 3 }],
  ];
  const otherVideo = {
    width: 512,
    height: 512,
    num_frames: 16,
    fps: 8,
    num_inference_steps: 25,
    guidance_scale: 7.5,
    seed: 11,
  };
  for (const [ability, endpoint, files] of [
    ['text2video', '/v1/video/generations', []],
    ['image2video', '/v1/video/generations/image', ['image']],
    ['firstlastframe2video', '/v1/video/generations/flf', ['first_frame', 'last_frame']],
  ]) {
    for (const [modelName, expected] of [
      ['LTX-2.5', distilled],
      ['LTX-2.5-Dev', { ...distilled, num_inference_steps: 30, guidance_scale: 3 }],
      ...(ability === 'firstlastframe2video' ? [] : phaiModels),
      ['Wan2.2-A14B', otherVideo],
    ]) {
      code = undefined;
      renderToStaticMarkup(
        React.createElement(TryApiDrawer, {
          open: true,
          ability,
          modelName,
          modelUid: 'custom-video-uid',
          onOpenChange: empty,
        })
      );
      assert.ok(code.includes(`${endpoint}"`));
      assert.ok(code.includes('"model": "custom-video-uid"'));
      assert.ok(code.includes(files.length ? 'data=data, files=files' : 'json=data'));
      for (const file of files) assert.ok(code.includes(`"${file}": open(`));
      const kwargs = code.match(/^\s*"kwargs": json\.dumps\((.*)\),/m);
      assert.ok(kwargs, `${ability}: ${modelName} should include generation kwargs`);
      assert.deepEqual(JSON.parse(kwargs[1]), expected, `${ability}: ${modelName}`);
    }
  }

  const { I18nProvider } = require('@/contexts/i18n-context');
  const streamingAbility = getTryApiAbility(['audio2text', 'audio2text_streaming_only']);
  assert.equal(streamingAbility, 'audio2text_streaming_only');
  const renderAudio = (ability) =>
    renderToStaticMarkup(
      React.createElement(
        I18nProvider,
        null,
        React.createElement(TryApiDrawer, {
          open: true,
          ability,
          modelUid: 'custom#asr',
          onOpenChange: empty,
        })
      )
    );
  code = undefined;
  const streaming = renderAudio(streamingAbility);
  assert.match(streaming, /\/v1\/models\/custom%23asr\/realtime/);
  assert.match(streaming, /session.start/);
  assert.match(streaming, /pcm_s16le/);
  assert.equal(code, undefined);
  renderAudio(getTryApiAbility(['audio2text']));
  assert.match(code, /\/v1\/audio\/transcriptions/);

  assert.equal(getTryApiAbility(['vision', 'decision']), 'decision');
  assert.equal(getTryApiAbility(['decision', 'chat']), 'chat');
  code = undefined;
  renderToStaticMarkup(
    React.createElement(TryApiDrawer, {
      open: true,
      ability: 'decision',
      modelUid: 'decision-uid',
      onOpenChange: empty,
    })
  );
  assert.match(code, /\/v1\/systemone"/);
  assert.match(code, /"model": "decision-uid"/);
  assert.match(code, /"state": "My order was charged twice\./);
  assert.match(code, /"questions": \{[\s\S]*"type": "choice"/);
  assert.match(code, /"type": "noul"/);
  assert.match(code, /"type": "score"/);
  assert.match(code, /"billing",\s*"shipping"/);
  assert.match(code, /json=data/);

  language = 'java';
  const renderJava = (ability) => {
    code = undefined;
    renderToStaticMarkup(
      React.createElement(TryApiDrawer, {
        open: true,
        ability,
        modelUid: 'decision-uid',
        onOpenChange: empty,
      })
    );
    return code;
  };
  const javaDecision = renderJava('decision');
  const questions = javaDecision.match(
    /^data\.put\("questions", objectMapper\.readValue\(("(?:\\.|[^"\\])*"), Object\.class\)\);$/m
  );
  assert.ok(questions);
  const payload = JSON.parse(JSON.parse(questions[1]));
  assert.deepEqual(payload.team.criteria, ['billing', 'shipping']);
  assert.equal(payload.refund.type, 'noul');
  assert.equal(payload.urgency.type, 'score');
  assert.match(
    javaDecision,
    /HttpClient\.newBuilder\(\)\.version\(HttpClient\.Version\.HTTP_1_1\)/
  );

  const kwargs = renderJava('text2image').match(/^data\.put\("kwargs", ("(?:\\.|[^"\\])*")\);/m);
  assert.ok(kwargs);
  assert.deepEqual(JSON.parse(JSON.parse(kwargs[1])), {
    guidance_scale: 7.5,
    num_inference_steps: 25,
    seed: [11],
  });
});

function mountTestDom(t) {
  const dom = new JSDOM('<!doctype html><div id="root"></div>', {
    url: 'http://localhost',
    pretendToBeVisual: true,
  });
  const previous = {};
  for (const [key, value] of Object.entries({
    window: dom.window,
    document: dom.window.document,
    navigator: dom.window.navigator,
    sessionStorage: dom.window.sessionStorage,
    localStorage: dom.window.localStorage,
    indexedDB: new (require('fake-indexeddb').IDBFactory)(),
    Element: dom.window.Element,
    HTMLElement: dom.window.HTMLElement,
    Event: dom.window.Event,
    getComputedStyle: dom.window.getComputedStyle,
    requestAnimationFrame: dom.window.requestAnimationFrame,
    cancelAnimationFrame: dom.window.cancelAnimationFrame,
    ResizeObserver: class {
      observe() {}
      unobserve() {}
    },
    IS_REACT_ACT_ENVIRONMENT: true,
  })) {
    previous[key] = Object.getOwnPropertyDescriptor(globalThis, key);
    Object.defineProperty(globalThis, key, { configurable: true, writable: true, value });
  }
  const { createRoot } = require('react-dom/client');
  const root = createRoot(document.getElementById('root'));
  t.after(async () => {
    await act(async () => root.unmount());
    dom.window.close();
    for (const [key, descriptor] of Object.entries(previous)) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else delete globalThis[key];
    }
  });
  return { dom, root };
}

test('video forms apply variant defaults and omit fixed sampling controls', async (t) => {
  const { dom, root } = mountTestDom(t);
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  t.after(() => {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  });
  const { I18nProvider } = require('@/contexts/i18n-context');
  const request = require('@/lib/request').default;
  const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
  const CapabilityTaskPanel = require('./capability-task-panel.tsx').default;
  const post = t.mock.method(request, 'post', async () => ({ data: [] }));
  const file = new File(['image'], 'frame.png', { type: 'image/png' });
  const ltxDefaults = { width: 960, height: 544, num_frames: 121, fps: 24, seed: -1 };
  const phaiDefaults = { ...ltxDefaults, width: 768, height: 512 };
  const phaiModels = [
    ['Phai-M1-dev', { ...phaiDefaults, num_inference_steps: 30, guidance_scale: 3 }],
    ['Phai-M1-distilled', phaiDefaults],
  ];

  for (const [ability, uploadFields] of [
    ['text2video', []],
    ['image2video', ['image']],
    ['firstlastframe2video', ['first_frame', 'last_frame']],
  ]) {
    const { formPanel: VideoPanel, ...capability } = CAPABILITY_CONFIGS[ability];
    let form;
    const config = {
      ...capability,
      formPanel: (props) => {
        form = props.form;
        return React.createElement(VideoPanel, props);
      },
    };

    for (const [model_name, expectedKwargs] of [
      [
        'Wan2.2',
        {
          width: 512,
          height: 512,
          num_frames: 16,
          fps: 8,
          num_inference_steps: 25,
          guidance_scale: 7.5,
          seed: -1,
        },
      ],
      ['LTX-2.5-Dev', { ...ltxDefaults, num_inference_steps: 30, guidance_scale: 3 }],
      ['LTX-2.5', ltxDefaults],
      ...(ability === 'firstlastframe2video' ? [] : phaiModels),
    ]) {
      await act(async () => {
        root.render(
          React.createElement(
            I18nProvider,
            null,
            React.createElement(CapabilityTaskPanel, {
              key: ability,
              config,
              model: { model_name, model_type: 'video' },
              modelUid: 'video-uid',
            })
          )
        );
      });
      await act(async () => {
        form.setFieldValue('prompt', 'A cat in a garden');
        for (const field of uploadFields) {
          form.setFieldValue(field, [{ file }]);
        }
      });
      const submitAndAssert = async () => {
        await act(async () => {
          document
            .querySelector('form')
            .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
        });
        assert.equal(post.mock.callCount(), 1, `${ability}: ${model_name}`);
        const [endpoint, body] = post.mock.calls[0].arguments;
        post.mock.resetCalls();
        assert.equal(endpoint, capability.requestApi);
        assert.equal(body instanceof FormData, uploadFields.length > 0);
        for (const field of uploadFields) assert.equal(await body.get(field).text(), 'image');
        const { request_id, ...kwargs } = JSON.parse(
          body instanceof FormData ? body.get('kwargs') : body.kwargs
        );
        assert.match(request_id, /^request-/);
        assert.deepEqual(kwargs, expectedKwargs, `${ability}: ${model_name}`);
      };
      await submitAndAssert();

      if (!Object.hasOwn(expectedKwargs, 'num_inference_steps')) {
        assert.equal(form.hasFieldValue('num_inference_steps'), false);
        assert.equal(form.hasFieldValue('guidance_scale'), false);
        await act(async () =>
          form.setFieldsValue({ num_inference_steps: 25, guidance_scale: 7.5 })
        );
        await submitAndAssert();
      }
    }
  }
});

test('running Decision model detail submits to System One and displays the decision', async (t) => {
  const { dom, root } = mountTestDom(t);
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  t.after(() => {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  });
  const { AppRouterContext } = require('next/dist/shared/lib/app-router-context.shared-runtime');
  const { GlobalProvider } = require('@/contexts/global-context');
  const { I18nProvider } = require('@/contexts/i18n-context');
  const RunningModelDetail = require('../index.tsx').default;
  const request = require('@/lib/request').default;
  t.mock.method(request, 'get', async () => ({
    model_name: 'd3-nano',
    model_type: 'decision',
    model_ability: ['vision', 'decision'],
  }));
  const post = t.mock.method(request, 'post', async () => ({
    answers: {
      team: { type: 'choice', choice: 'billing', probabilities: { billing: 0.8, shipping: 0.2 } },
    },
  }));
  await act(async () => {
    root.render(
      React.createElement(
        AppRouterContext.Provider,
        { value: {} },
        React.createElement(
          GlobalProvider,
          { initClusterAuth: { auth: false } },
          React.createElement(
            I18nProvider,
            null,
            React.createElement(RunningModelDetail, {
              modelUid: 'decision-uid',
            })
          )
        )
      )
    );
  });
  assert.equal(
    document.querySelector('input[type="file"]').accept,
    'image/png,image/jpeg,image/webp'
  );
  assert.equal(document.querySelector('h2').textContent, 'Decision');
  const state = document.querySelector('textarea[aria-label="State"]');
  const questionName = document.querySelector('input[aria-label="Question name"]');
  const instructions = document.querySelector('textarea[aria-label="Instructions"]');
  const options = document.querySelector('textarea[aria-label="Options"]');
  const filledFields = [
    [state, 'Where is my order?'],
    [questionName, 'team'],
    [instructions, 'Which team should handle this request?'],
    [options, 'billing\nshipping'],
  ];
  for (const [field] of filledFields) assert.equal(field.value, '');
  const submit = () =>
    act(async () => {
      document
        .querySelector('form')
        .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
    });
  await submit();
  assert.equal(post.mock.callCount(), 0);
  await act(async () => {
    for (const [field, value] of filledFields) {
      const setValue = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), 'value').set;
      setValue.call(field, value);
      field.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
    }
  });
  await submit();
  assert.equal(post.mock.callCount(), 1);
  const [endpoint, payload] = post.mock.calls[0].arguments;
  assert.equal(endpoint, '/v1/systemone');
  assert.equal(payload.model, 'decision-uid');
  assert.equal(payload.state, 'Where is my order?');
  assert.deepEqual(payload.questions.team.criteria, ['billing', 'shipping']);
  assert.equal('images' in payload, false);
  const answer = Array.from(document.querySelectorAll('section > h3')).find(
    (heading) => heading.textContent === 'team'
  );
  assert.equal(answer?.nextElementSibling.textContent, 'billing');
  const add = Array.from(document.querySelectorAll('button')).find(
    (button) => button.textContent === 'Add question'
  );
  await act(async () => add.click());
  for (const label of ['Question name', 'Instructions', 'Options']) {
    const fields = document.querySelectorAll(`[aria-label="${label}"]`);
    assert.equal(fields.length, 2);
    assert.equal(fields[1].value, '');
  }
  await act(async () => document.querySelector('button[aria-label="Reset"]').click());
  for (const [field] of filledFields) assert.equal(field.value, '');

  const json = Array.from(document.querySelectorAll('[role="radio"]')).find(
    (option) => option.textContent === 'JSON'
  );
  await act(async () => json.click());
  await submit();
  assert.match(document.body.textContent, /Enter a JSON object or array/);
  const loadExample = Array.from(document.querySelectorAll('button')).find(
    (button) => button.textContent === 'Load example'
  );
  await act(async () => loadExample.click());
  assert.doesNotMatch(document.body.textContent, /Enter a JSON object or array/);
  assert.match(state.value, /My order was charged twice/);
  assert.deepEqual(
    Array.from(
      document.querySelectorAll('input[aria-label="Question name"]'),
      (field) => field.value
    ),
    ['team', 'refund', 'urgency']
  );
  assert.equal(post.mock.callCount(), 1);
  await submit();
  assert.equal(post.mock.callCount(), 2);
  assert.deepEqual(
    Object.values(post.mock.calls[1].arguments[1].questions).map((question) => question.type),
    ['choice', 'noul', 'score']
  );
});

test('running 3D model detail previews the mesh below the Results header and download menu', async (t) => {
  const { dom, root } = mountTestDom(t);
  dom.window.customElements.define('model-viewer', class extends dom.window.HTMLElement {});
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  t.after(() => {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  });
  const { AppRouterContext } = require('next/dist/shared/lib/app-router-context.shared-runtime');
  const { GlobalProvider } = require('@/contexts/global-context');
  const { I18nProvider } = require('@/contexts/i18n-context');
  const RunningModelDetail = require('../index.tsx').default;
  const request = require('@/lib/request').default;
  const get = t.mock.method(request, 'get', async () => ({
    model_name: 'example-3d',
    model_type: '3d',
    model_ability: ['image_to_mesh'],
    supports_mesh_texture: true,
  }));
  const glb = new Blob(['glTF'], { type: 'model/gltf-binary' });
  const post = t.mock.method(request, 'post', async () => glb);
  const createUrl = t.mock.method(URL, 'createObjectURL');
  const revokeUrl = t.mock.method(URL, 'revokeObjectURL');
  await act(async () => {
    root.render(
      React.createElement(
        AppRouterContext.Provider,
        { value: {} },
        React.createElement(
          GlobalProvider,
          { initClusterAuth: { auth: false } },
          React.createElement(
            I18nProvider,
            null,
            React.createElement(RunningModelDetail, { modelUid: 'mesh-uid' })
          )
        )
      )
    );
  });
  assert.equal(get.mock.calls[0].arguments[0], '/v1/models/mesh-uid');
  assert.doesNotMatch(document.body.textContent, /No supported interactive capability/);
  assert.match(document.body.textContent, /Image to 3D Mesh/);
  const [whiteMesh, texturedMesh] = document.querySelectorAll('[role="radiogroup"] [role="radio"]');
  assert.equal(whiteMesh.textContent, 'White mesh');
  assert.equal(whiteMesh.getAttribute('aria-checked'), 'true');
  assert.equal(texturedMesh.textContent, 'Textured mesh');
  assert.equal(texturedMesh.getAttribute('aria-checked'), 'false');
  assert.equal(document.querySelector('model-viewer'), null);
  assert.equal(document.querySelector('a[download="mesh.glb"]'), null);
  const upload = document.querySelector('input[type="file"]');
  assert.equal(upload.getAttribute('accept'), 'image/*');
  await act(async () => {
    Object.defineProperty(upload, 'files', {
      value: [new File(['reference'], 'reference.png', { type: 'image/png' })],
    });
    upload.dispatchEvent(new dom.window.Event('change', { bubbles: true }));
  });
  const setValue = Object.getOwnPropertyDescriptor(
    dom.window.HTMLInputElement.prototype,
    'value'
  ).set;
  await act(async () => {
    for (const [selector, value] of [
      ['input[type="number"][min="-1"]', '0'],
      ['input[type="number"][max="50"]', '12'],
    ]) {
      const input = document.querySelector(selector);
      setValue.call(input, value);
      input.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
    }
  });
  const submit = () =>
    act(async () => {
      document
        .querySelector('form')
        .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
    });
  await submit();

  assert.equal(post.mock.callCount(), 1);
  const [endpoint, body, options] = post.mock.calls[0].arguments;
  assert.equal(endpoint, '/v1/meshes/generations');
  assert.equal(body.get('model'), 'mesh-uid');
  assert.equal(await body.get('image').text(), 'reference');
  assert.equal(body.get('seed'), '0');
  assert.equal(body.get('num_inference_steps'), '12');
  assert.equal(body.has('textured'), false);
  assert.match(body.get('request_id'), /^request-/);
  assert.equal(options.responseType, 'blob');
  const resultTitle = [...document.querySelectorAll('h3')].find(
    (heading) => heading.textContent === 'Results'
  );
  assert.ok(resultTitle);
  const resultHeader = resultTitle.closest('header');
  const resultSection = resultTitle.closest('section');
  const buttons = resultHeader.querySelectorAll('button');
  assert.equal(buttons.length, 1);
  const [downloadButton] = buttons;
  assert.equal(downloadButton.textContent, 'Download');
  assert.equal(downloadButton.getAttribute('aria-haspopup'), 'menu');
  assert.equal(resultHeader.querySelector('a[download]'), null);
  const glbUrls = createUrl.mock.calls.filter(({ arguments: args }) => args[0] === glb);
  assert.equal(glbUrls.length, 1);
  const previewUrl = glbUrls[0].result;
  assert.match(previewUrl, /^blob:/);

  const preview = document.querySelector('model-viewer');
  assert.ok(resultSection.contains(preview), 'Results section contains the preview');
  assert.equal(resultHeader.contains(preview), false);
  assert.equal(preview.getAttribute('src'), previewUrl);
  assert.equal(preview.getAttribute('alt'), 'Generated 3D mesh');
  assert.ok(preview.hasAttribute('camera-controls'));
  assert.match(document.querySelector('[role="status"]').textContent, /Loading/);
  await act(async () => preview.dispatchEvent(new dom.window.Event('load')));
  assert.equal(document.querySelector('[role="status"]'), null);

  await act(async () => preview.dispatchEvent(new dom.window.Event('error')));
  assert.equal(document.querySelector('model-viewer'), null);
  assert.match(document.querySelector('[role="status"]').textContent, /3D preview unavailable/);
  assert.equal(resultHeader.querySelector('button'), downloadButton);
  assert.equal(
    revokeUrl.mock.calls.some(({ arguments: args }) => args[0] === previewUrl),
    false
  );
  await act(async () => texturedMesh.click());
  assert.equal(texturedMesh.getAttribute('aria-checked'), 'true');
  await submit();
  assert.equal(post.mock.callCount(), 2);
  assert.equal(post.mock.calls[1].arguments[1].get('textured'), 'true');

  await act(async () => whiteMesh.click());
  assert.equal(whiteMesh.getAttribute('aria-checked'), 'true');
  await submit();
  assert.equal(post.mock.callCount(), 3);
  assert.equal(post.mock.calls[2].arguments[1].has('textured'), false);

  await act(async () => root.render(null));
  assert.equal(
    revokeUrl.mock.calls.filter(({ arguments: args }) => args[0] === previewUrl).length,
    1
  );
});

test('mesh models without texture support hide the choice and omit the multipart field', async (t) => {
  const { root } = mountTestDom(t);
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  t.after(() => {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  });
  const { Form } = require('@/components/ui/form');
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { createForm } = require('@/hooks/use-form');
  const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
  const {
    formPanel: ImageToMeshPanel,
    initialValues,
    transformValues,
  } = CAPABILITY_CONFIGS.image_to_mesh;
  const form = createForm();
  for (const supports_mesh_texture of [false, undefined]) {
    const model = { model_name: 'example-3d', supports_mesh_texture };
    await act(async () => {
      root.render(
        React.createElement(
          I18nProvider,
          null,
          React.createElement(
            Form,
            { form, initialValues },
            React.createElement(ImageToMeshPanel, { form, model, modelUid: 'mesh-uid' })
          )
        )
      );
    });
    assert.equal(document.querySelector('[role="radiogroup"]'), null);
    assert.equal(
      transformValues({ model, modelUid: 'mesh-uid', values: { textured: 'true' } }).has(
        'textured'
      ),
      false
    );
  }
});

test('keeps GLB and other downloads available without WebGL2 and discards stale exports', async (t) => {
  const { dom, root } = mountTestDom(t);
  const getContext = t.mock.method(
    dom.window.HTMLCanvasElement.prototype,
    'getContext',
    () => null
  );
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { toast } = require('sonner');
  const exportPath = require.resolve('./mesh-export');
  const menuPath = require.resolve('@/components/ui/dropdown-menu');
  const panelPath = require.resolve('./mesh-result-panel.tsx');
  const previousModules = [exportPath, menuPath, panelPath].map((path) => [
    path,
    require.cache[path],
  ]);
  t.after(() => {
    for (const [path, module] of previousModules) {
      if (module) require.cache[path] = module;
      else delete require.cache[path];
    }
  });
  const passThrough = ({ children }) => children;
  require.cache[menuPath] = {
    filename: menuPath,
    loaded: true,
    exports: {
      DropdownMenu: passThrough,
      DropdownMenuTrigger: passThrough,
      DropdownMenuContent: passThrough,
      DropdownMenuItem: ({ children, disabled, onSelect }) =>
        React.createElement(
          'button',
          { type: 'button', role: 'menuitem', disabled, onClick: onSelect },
          children
        ),
    },
  };
  const exports = [];
  require.cache[exportPath] = {
    filename: exportPath,
    loaded: true,
    exports: {
      exportMesh: (blob, format) =>
        new Promise((resolve, reject) => exports.push({ blob, format, resolve, reject })),
    },
  };
  delete require.cache[panelPath];
  const { MeshResultPanel } = require(panelPath);
  const errors = t.mock.method(toast, 'error', () => {});
  const download = t.mock.method(dom.window.HTMLAnchorElement.prototype, 'click', function () {
    assert.equal(this.isConnected, true);
  });
  const createUrl = t.mock.method(URL, 'createObjectURL');
  const revokeUrl = t.mock.method(URL, 'revokeObjectURL');
  t.mock.timers.enable({ apis: ['setTimeout'] });

  const trigger = () => document.querySelector('header button:not([role="menuitem"])');
  const menuItems = () => [...document.querySelectorAll('[role="menuitem"]')];
  const blobUrl = (blob) => createUrl.mock.calls.find((call) => call.arguments[0] === blob).result;
  const renderHeader = (action) => React.createElement('header', null, action);
  const render = (blob) =>
    act(async () =>
      root.render(
        React.createElement(
          I18nProvider,
          null,
          React.createElement(MeshResultPanel, { blob, renderHeader })
        )
      )
    );
  async function choose(format) {
    await act(async () =>
      menuItems()
        .find((entry) => entry.textContent === format)
        .click()
    );
  }

  const original = new Blob(['glTF'], { type: 'model/gltf-binary' });
  await render(original);
  assert.equal(getContext.mock.calls[0].arguments[0], 'webgl2');
  assert.equal(document.querySelector('model-viewer'), null);
  assert.match(document.querySelector('[role="status"]').textContent, /3D preview unavailable/);
  assert.equal(trigger().textContent, 'Download');
  assert.deepEqual(
    menuItems().map((entry) => entry.textContent),
    ['GLB', 'OBJ', 'FBX', 'STL']
  );
  const glbUrl = blobUrl(original);
  assert.match(glbUrl, /^blob:/);

  await choose('OBJ');
  assert.equal(trigger().getAttribute('aria-busy'), 'true');
  assert.deepEqual(
    menuItems().map((item) => item.disabled),
    [false, true, true, true]
  );
  assert.match(document.querySelector('header [role="status"]').textContent, /Preparing download/);
  assert.equal(exports[0].blob, original);
  assert.equal(exports[0].format, 'obj');

  await choose('GLB');
  assert.equal(download.mock.callCount(), 1);
  assert.equal(download.mock.calls[0].this.download, 'mesh.glb');
  assert.equal(download.mock.calls[0].this.href, glbUrl);
  assert.equal(createUrl.mock.callCount(), 1);
  assert.equal(exports.length, 1);

  await act(async () =>
    exports[0].resolve({ blob: new Blob(['OBJ ZIP']), filename: 'mesh-obj.zip' })
  );
  assert.equal(download.mock.callCount(), 2);
  const exported = download.mock.calls[1].this;
  assert.equal(exported.download, 'mesh-obj.zip');
  assert.equal(exported.isConnected, false);
  assert.equal(trigger().getAttribute('aria-busy'), 'false');
  await act(async () => t.mock.timers.tick(1000));
  assert.ok(revokeUrl.mock.calls.some(({ arguments: args }) => args[0] === exported.href));
  assert.equal(
    revokeUrl.mock.calls.some(({ arguments: args }) => args[0] === glbUrl),
    false
  );

  await choose('FBX');
  assert.equal(exports[1].blob, original);
  assert.equal(exports[1].format, 'fbx');
  assert.equal(trigger().getAttribute('aria-busy'), 'true');
  await act(async () => exports[1].reject(new Error('Invalid mesh')));
  assert.equal(errors.mock.calls[0].arguments[0], 'Could not export FBX.');
  assert.equal(trigger().getAttribute('aria-busy'), 'false');

  await choose('FBX');
  const replacement = new Blob(['new GLB'], { type: 'model/gltf-binary' });
  await render(replacement);
  await act(async () => exports[2].resolve({ blob: new Blob(['stale']), filename: 'mesh.fbx' }));
  assert.notEqual(blobUrl(replacement), glbUrl);
  assert.ok(revokeUrl.mock.calls.some(({ arguments: args }) => args[0] === glbUrl));
  assert.equal(trigger().getAttribute('aria-busy'), 'false');
  assert.equal(download.mock.callCount(), 2);
  assert.equal(errors.mock.callCount(), 1);

  await choose('FBX');
  assert.equal(exports[3].blob, replacement);
  assert.equal(exports[3].format, 'fbx');
  await act(async () => exports[3].resolve({ blob: new Blob(['FBX']), filename: 'mesh.fbx' }));
  assert.equal(download.mock.calls[2].this.download, 'mesh.fbx');

  await choose('STL');
  assert.equal(exports[4].format, 'stl');
  await act(async () => exports[4].resolve({ blob: new Blob(['STL']), filename: 'mesh.stl' }));
  assert.equal(download.mock.calls[3].this.download, 'mesh.stl');
  await act(async () => t.mock.timers.tick(1000));
});

function enablePcmPlayback(
  window,
  AudioContext = class {
    createMediaStreamDestination() {}
  }
) {
  window.AudioContext = AudioContext;
  Object.defineProperty(window.HTMLMediaElement.prototype, 'srcObject', { configurable: true });
}

test('switching ZONOS3-Mini formats and engines clears unavailable streaming', async (t) => {
  const { dom, root } = mountTestDom(t);
  const { Form } = require('@/components/ui/form');
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { createForm } = require('@/hooks/use-form');
  const { SpeechPanel } = require('./form-panels.tsx');
  enablePcmPlayback(dom.window);

  const model = { model_name: 'ZONOS3-Mini', model_ability: ['text2audio'], model_lang: ['en'] };
  const form = createForm();
  const initialValues = { response_format: 'mp3', stream: false };
  const render = (model_engine) =>
    act(async () => {
      root.render(
        React.createElement(
          I18nProvider,
          null,
          React.createElement(
            Form,
            { form, initialValues },
            React.createElement(SpeechPanel, { form, model: { ...model, model_engine } })
          )
        )
      );
    });
  const set = (name, value) => act(async () => form.setFieldValue(name, value));
  const streaming = () => document.querySelector('[role="switch"]');

  await render('GGML');
  assert.equal(streaming(), null);
  await set('response_format', 'pcm');
  assert.ok(streaming());
  await set('stream', true);
  assert.equal(streaming().getAttribute('aria-checked'), 'true');
  await set('response_format', 'wav');
  assert.equal(streaming(), null);
  assert.notEqual(form.getFieldValue('stream'), true);

  await set('response_format', 'pcm');
  assert.equal(streaming().getAttribute('aria-checked'), 'false');
  await set('stream', true);
  await render('transformers');
  assert.equal(streaming(), null);
  assert.notEqual(form.getFieldValue('stream'), true);
  assert.equal(form.getFieldValue('response_format'), 'mp3');
});

test('ZONOS3-Mini JSON and upload requests omit engine-incompatible values', (t) => {
  const { dom } = mountTestDom(t);
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  t.after(() => {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  });
  const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
  enablePcmPlayback(dom.window);
  const { transformValues } = CAPABILITY_CONFIGS.text2audio;
  const values = {
    input: 'test',
    response_format: 'pcm',
    stream: true,
    language: 'zh',
    prompt_text: 'stale transcript',
    speed: 2,
    seed: 17,
  };
  for (const engine of ['transformers', 'SGLang-Omni', 'MLX', 'GGML']) {
    const model = {
      model_name: 'ZONOS3-Mini',
      model_ability: ['text2audio', 'text2audio_voice_cloning'],
      model_engine: engine,
    };
    const { response_format, stream, speed, kwargs } = transformValues({
      modelUid: 'tts',
      model,
      values,
    });
    assert.equal(response_format, engine === 'transformers' ? 'mp3' : 'pcm');
    assert.equal(stream, engine !== 'transformers');
    assert.equal(speed, 1);
    const expectedKwargs = engine === 'SGLang-Omni' ? { seed: 17 } : { seed: 17, language: 'zh' };
    assert.deepEqual(JSON.parse(kwargs), expectedKwargs);

    const upload = transformValues({
      modelUid: 'tts',
      model,
      values: { ...values, prompt_speech: [{ file: new File(['sample'], 'reference.wav') }] },
    });
    assert.equal(upload.get('response_format'), response_format);
    assert.equal(upload.get('stream'), String(stream));
    assert.equal(upload.get('speed'), '1');
    assert.equal(upload.get('prompt_speech').name, 'reference.wav');
    assert.deepEqual(JSON.parse(upload.get('kwargs')), expectedKwargs);

    const wav = transformValues({
      modelUid: 'tts',
      model,
      values: { ...values, response_format: 'wav' },
    });
    assert.equal(wav.stream, false);
  }

  delete dom.window.AudioContext;
  const fallback = transformValues({
    modelUid: 'tts',
    model: { model_name: 'ZONOS3-Mini', model_ability: ['text2audio'], model_engine: 'MLX' },
    values,
  });
  assert.equal(fallback.stream, false);
  assert.equal(fallback.response_format, 'mp3');
});

test('ACE-Music forwards instrumental and song settings through the speech API', (t) => {
  const previousCssLoader = require.extensions['.css'];
  require.extensions['.css'] = () => {};
  t.after(() => {
    if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
    else delete require.extensions['.css'];
  });
  const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
  const config = CAPABILITY_CONFIGS.text2music;
  assert.equal(config.responseType, 'audio-stream');
  const model = { model_name: 'ACE-Music-V1-Flash', model_ability: ['text2music'] };
  const extra = { abc: true, bpm: 120, sampling: { music: { top_k: 70 } } };
  const values = {
    ...config.initialValues,
    duration: '',
    response_format: 'pcm',
    stream: true,
    seed: 0,
    instruct: '电子音乐',
    model_kwargs: JSON.stringify(extra),
  };
  const request = config.transformValues({ modelUid: 'song', model, values });
  assert.equal(request.input, '');
  assert.equal(request.stream, true);
  assert.equal(request.response_format, 'pcm');
  assert.deepEqual(JSON.parse(request.kwargs), { ...extra, instruct: values.instruct, seed: 0 });
  const lyrics = '[Verse]\nGood morning';
  const song = config.transformValues({
    modelUid: 'song',
    model,
    values: { ...values, input: lyrics, stream: false, duration: 30 },
  });
  assert.equal(song.input, lyrics);
  assert.equal(song.stream, false);
  assert.equal(JSON.parse(song.kwargs).duration, 30);
});

test('ACE-Music deinterleaves split stereo PCM frames live and saves 48 kHz WAV', async (t) => {
  const { dom } = mountTestDom(t);
  const { AudioStreamSession, pcmAudioToWav } = require('../audio-stream.ts');
  const { getSpeechOptions } = require('../speech-options.ts');
  const model = { model_name: 'ACE-Music-V1-Flash', model_ability: ['text2music'] };
  const { responseFormat, pcmSampleRate, pcmChannels } = getSpeechOptions(model, 'pcm');
  const buffers = [];
  enablePcmPlayback(
    dom.window,
    class {
      currentTime = 0;
      async resume() {}
      async close() {}
      createMediaStreamDestination() {
        return { stream: { getTracks: () => [] } };
      }
      createBuffer(channels, frames, rate) {
        const data = Array.from({ length: channels }, () => new Float32Array(frames));
        buffers.push({ data, rate });
        return { duration: frames / rate, getChannelData: (channel) => data[channel] };
      }
      createBufferSource() {
        return { connect() {}, disconnect() {}, start() {} };
      }
    }
  );
  const session = new AudioStreamSession(responseFormat, pcmSampleRate, pcmChannels);
  t.after(() => session.dispose());
  const samples = Uint8Array.of(0, 128, 0, 64, 0, 32, 255, 127);
  let controller;
  const wavPromise = session.consume(
    new ReadableStream({
      start: (c) => {
        controller = c;
      },
    })
  );
  controller.enqueue(samples.slice(0, 2));
  controller.enqueue(samples.slice(2, 7));
  await new Promise((resolve) => setImmediate(resolve));
  assert.deepEqual(
    buffers[0].data.map((channel) => [...channel]),
    [[-1], [0.5]]
  );
  assert.equal(buffers[0].rate, 48000);
  controller.enqueue(samples.slice(7));
  controller.close();
  const wav = await wavPromise;
  assert.deepEqual(
    buffers[1].data.map((channel) => [...channel]),
    [[0.25], [32767 / 32768]]
  );
  const file = Buffer.from(await wav.arrayBuffer());
  assert.equal(file.readUInt16LE(22), 2);
  assert.equal(file.readUInt32LE(24), 48000);
  assert.equal(file.readUInt32LE(28), 192000);
  assert.equal(file.readUInt16LE(32), 4);
  assert.deepEqual(file.subarray(44), Buffer.from(samples));
  assert.throws(() => pcmAudioToWav(new Blob([samples.slice(0, 2)]), 48000, 2), /Incomplete PCM/);
});

test('ZONOS3-Mini PCM chunks play live and produce a 44.1 kHz mono 16-bit WAV', async (t) => {
  const { dom } = mountTestDom(t);
  const { AudioStreamSession } = require('../audio-stream.ts');
  const sources = [];
  const buffers = [];
  const mediaStream = { getTracks: () => [{ stop: () => {} }] };
  let closed = false;
  let started = false;
  enablePcmPlayback(
    dom.window,
    class {
      currentTime = 0;
      async resume() {
        started = true;
      }
      async close() {
        closed = true;
      }
      createMediaStreamDestination() {
        return { stream: mediaStream };
      }
      createBuffer(channels, sampleCount, rate) {
        const samples = new Float32Array(sampleCount);
        buffers.push({ channels, samples, rate });
        return { duration: sampleCount / rate, getChannelData: () => samples };
      }
      createBufferSource() {
        const source = {
          connect() {},
          disconnect() {},
          start(time) {
            this.time = time;
          },
        };
        sources.push(source);
        return source;
      }
    }
  );

  const session = new AudioStreamSession('pcm', 44100);
  assert.equal(session.result().playbackStream, mediaStream);
  assert.equal(started, true);
  const samples = Uint8Array.of(0, 128, 0, 64, 255, 127);
  let controller;
  const input = new ReadableStream({
    start: (streamController) => {
      controller = streamController;
    },
  });
  const wavPromise = session.consume(input);
  controller.enqueue(samples.slice(0, 3));
  await Promise.resolve();
  assert.deepEqual(Array.from(buffers[0].samples), [-1]);
  controller.enqueue(samples.slice(3));
  controller.close();

  const wav = await wavPromise;
  assert.equal(wav.type, 'audio/wav');
  assert.deepEqual(
    buffers.map((buffer) => [buffer.channels, buffer.rate]),
    [
      [1, 44100],
      [1, 44100],
    ]
  );
  assert.deepEqual(Array.from(buffers[1].samples), [0.5, 32767 / 32768]);
  assert.equal(sources[1].time, sources[0].time + 1 / 44100);
  assert.equal(session.result().playbackStream, mediaStream);
  sources[0].onended();
  assert.equal(closed, false);
  sources[1].onended();
  assert.equal(closed, true);
  assert.equal(session.result().playbackStream, undefined);

  const file = Buffer.from(await wav.arrayBuffer());
  assert.equal(file.toString('ascii', 0, 4), 'RIFF');
  assert.equal(file.toString('ascii', 8, 12), 'WAVE');
  assert.equal(file.readUInt16LE(22), 1);
  assert.equal(file.readUInt32LE(24), 44100);
  assert.equal(file.readUInt16LE(34), 16);
  assert.equal(file.readUInt32LE(40), samples.length);
  assert.deepEqual(file.subarray(44), Buffer.from(samples));
});

test('a custom Lightning checkpoint requires steps while Lightning is enabled', async (t) => {
  const { dom, root } = mountTestDom(t);
  const { Form } = require('@/components/ui/form');
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { createForm } = require('@/hooks/use-form');
  const { TextToVideoPanel } = require('./form-panels.tsx');
  const form = createForm();
  const model = { lightning_inference_steps: null };
  const submissions = [];
  const initialValues = { prompt: 'test', use_lightning: true, num_inference_steps: '' };
  await act(async () => {
    root.render(
      React.createElement(
        I18nProvider,
        null,
        React.createElement(
          Form,
          { form, initialValues, onFinish: (values) => submissions.push(values) },
          React.createElement(TextToVideoPanel, { form, model })
        )
      )
    );
  });
  const submit = () =>
    act(async () => {
      document
        .querySelector('form')
        .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
    });

  await submit();
  assert.equal(submissions.length, 0);
  await act(async () => form.setFieldValue('num_inference_steps', 1.5));
  await submit();
  assert.equal(submissions.length, 0);
  await act(async () => form.setFieldValue('num_inference_steps', 8));
  await submit();
  assert.equal(submissions[0].num_inference_steps, 8);
  await act(async () => {
    form.setFieldValue('num_inference_steps', '');
    form.setFieldValue('use_lightning', false);
  });
  await submit();
  assert.equal(submissions[1].use_lightning, false);
});

async function mountPanel(
  t,
  {
    stream = true,
    transformValues = () => ({ stream: true }),
    showProgress = false,
    getProgress = async () => ({ progress: 0.5 }),
  } = {}
) {
  const { dom, root } = mountTestDom(t);
  const streams = [];
  const errors = [];
  const sleeps = [];
  let resultProps;
  const mocks = {
    'lucide-react': { Copy: () => null, RotateCcw: () => null, Sparkles: () => null },
    '@/components/ui/button': {
      Button: ({ loading, disabled, type, onClick, children }) =>
        React.createElement('button', { type, onClick, disabled: disabled || loading }, children),
    },
    '@/components/ui/form': {
      Form: ({ onFinish, children }) =>
        React.createElement(
          'form',
          {
            onSubmit: (event) => {
              event.preventDefault();
              onFinish();
            },
          },
          children
        ),
    },
    '@/constants': {
      ModelAbility: { Generate: 'generate' },
      ModelType: { World: 'world' },
      RequestEvents: {},
    },
    '@/contexts/i18n-context': {
      useI18n: () => ({
        t: (key) => (key === 'runningModels.detail.latency' ? 'Latency' : key),
      }),
    },
    '@/hooks/use-form': { createForm: () => ({ getFieldsValue: () => ({}), resetFields() {} }) },
    '@/lib/request': {
      __esModule: true,
      default: { post: () => new Promise(() => {}), get: getProgress },
    },
    '@/lib/eventStream': {
      EventStreamController: class {
        signal = new AbortController();
        terminate() {
          this.signal.abort();
        }
        getSignal() {
          return this.signal.signal;
        }
      },
      postEventStreamFetcher: ({ options }, controller) => {
        streams.push({ options, controller });
      },
    },
    '@/lib/event-bus': { eventBus: { emit: (...args) => errors.push(args) } },
    '@/lib/utils': {
      cn: () => '',
      copyToClipboard() {},
      sleep: () => new Promise((resolve) => sleeps.push(resolve)),
    },
    '@/lib/is': { isNumber: (value) => typeof value === 'number' },
    '../audio-stream': {},
    '../utils': {
      createId: () => 'test',
      stringValue: (value) => value ?? '',
      booleanValue: Boolean,
    },
  };
  const compiledModule = { exports: {} };
  runInThisContext(`(function(require, module, exports) { ${outputText}\n})`)(
    (name) => mocks[name] ?? require(name),
    compiledModule,
    compiledModule.exports
  );
  await act(async () =>
    root.render(
      React.createElement(compiledModule.exports.default, {
        model: { model_name: 'test' },
        modelUid: 'test',
        config: {
          ability: 'generate',
          stream,
          showProgress,
          transformValues,
          icon: () => null,
          formPanel: ({ actions }) => actions,
          resultPanel: (props) => {
            resultProps = props;
            return null;
          },
        },
      })
    )
  );
  return {
    streams,
    errors,
    result: () => resultProps,
    poll: () => act(async () => sleeps.shift()()),
    reset: () => document.querySelector('button[type="button"]'),
    submit: () =>
      act(async () => {
        document
          .querySelector('form')
          .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
      }),
    unmount: () => act(async () => root.unmount()),
  };
}

test('generation polls pass backend elapsed and ETA to the result panel', async (t) => {
  let fail = false;
  const panel = await mountPanel(t, {
    stream: false,
    showProgress: true,
    getProgress: async () => {
      if (fail) throw new Error('temporarily unavailable');
      return { progress: 0.5, elapsed_seconds: 12, eta_seconds: 6 };
    },
  });
  await panel.submit();
  assert.equal(panel.result().progressTiming.eta_seconds, null);
  await panel.poll();
  assert.equal(panel.result().progress, 50);
  assert.deepEqual(panel.result().progressTiming, {
    elapsed_seconds: 12,
    eta_seconds: 6,
  });
  fail = true;
  await panel.poll();
  assert.equal(panel.result().progressTiming.eta_seconds, null);
  assert.equal(panel.result().progress, 50);
  await act(async () => panel.reset().click());
  assert.equal(panel.result().progressTiming, undefined);
});

test('a late progress response cannot restore timing after reset', async (t) => {
  let resolve;
  const response = new Promise((done) => {
    resolve = done;
  });
  const panel = await mountPanel(t, {
    stream: false,
    showProgress: true,
    getProgress: () => response,
  });
  await panel.submit();
  await panel.poll();
  await act(async () => panel.reset().click());
  await act(async () => resolve({ progress: 0.8, elapsed_seconds: 12, eta_seconds: 3 }));
  assert.equal(panel.result().progress, undefined);
  assert.equal(panel.result().progressTiming, undefined);
});

test('Reset aborts a completion before its first token and ignores late callbacks', async (t) => {
  const panel = await mountPanel(t);
  await panel.submit();
  assert.equal(panel.streams.length, 1);
  assert.equal(panel.result().loading, true);
  assert.equal(panel.result().result, undefined);
  assert.equal(panel.reset().disabled, false);
  const { controller, options } = panel.streams[0];
  await act(async () => panel.reset().click());
  assert.equal(controller.getSignal().aborted, true);
  await act(async () => {
    options.onData({ choices: [{ text: 'late token' }] });
    options.onError('late error');
    options.onEnd();
  });
  assert.equal(panel.result().loading, false);
  assert.equal(panel.result().result, undefined);
  assert.deepEqual(panel.errors, []);
});

test('a controller created after async input preparation enables Reset before any token', async (t) => {
  let finishTransform;
  const panel = await mountPanel(t, {
    transformValues: () =>
      new Promise((resolve) => {
        finishTransform = resolve;
      }),
  });
  await panel.submit();
  assert.equal(panel.streams.length, 0);
  await act(async () => finishTransform({ stream: true }));
  assert.equal(panel.streams.length, 1);
  assert.equal(panel.reset().disabled, false);
  await act(async () => panel.reset().click());
  assert.equal(panel.streams[0].controller.getSignal().aborted, true);
});

test('unmount while preparing a completion does not start an orphan stream', async (t) => {
  let finishTransform;
  const panel = await mountPanel(t, {
    transformValues: () =>
      new Promise((resolve) => {
        finishTransform = resolve;
      }),
  });
  await panel.submit();
  await panel.unmount();
  await act(async () => finishTransform({ stream: true }));
  assert.equal(panel.streams.length, 0);
});

test('non-streaming requests without progress keep Reset disabled while loading', async (t) => {
  const panel = await mountPanel(t, { stream: false });
  await panel.submit();
  assert.equal(panel.reset().disabled, true);
});

test('ending an old stream does not disable Reset for a new stream', async (t) => {
  const panel = await mountPanel(t);
  await panel.submit();
  const oldStream = panel.streams[0];
  await act(async () => panel.reset().click());
  await panel.submit();
  await act(async () => {
    oldStream.options.onData({ choices: [{ text: 'stale' }] });
    oldStream.options.onEnd();
  });
  assert.equal(panel.result().loading, true);
  assert.equal(panel.result().result, undefined);
  assert.equal(panel.reset().disabled, false);
  await act(async () => {
    panel.streams[1].options.onData({ choices: [{ text: 'new' }] });
  });
  assert.equal(panel.result().result.choices[0].text, 'new');
  await panel.unmount();
  assert.equal(panel.streams[1].controller.getSignal().aborted, true);
});

test('latency is shown only for a successful completion and cleared by Reset', async (t) => {
  const panel = await mountPanel(t);
  await panel.submit();
  await act(async () => {
    panel.streams[0].options.onData({ choices: [{ text: 'complete' }] });
    panel.streams[0].options.onEnd();
  });
  assert.equal(panel.result().loading, false);
  assert.match(document.body.textContent, /Latency/);
  await act(async () => panel.reset().click());
  assert.doesNotMatch(document.body.textContent, /Latency/);
  await panel.submit();
  await act(async () => {
    panel.streams[1].options.onError('failed');
    panel.streams[1].options.onEnd();
  });
  assert.equal(panel.result().loading, false);
  assert.doesNotMatch(document.body.textContent, /Latency/);
});

for (const [ability, type, mime] of [
  ['text2image', 'text_to_image', 'image/png'],
  ['text2video', 'text_to_video', 'video/mp4'],
]) {
  test(
    ability + ' submits once, restores progress and retrieves the result after remount',
    async (t) => {
      const { dom, root } = mountTestDom(t);
      const previousCssLoader = require.extensions['.css'];
      require.extensions['.css'] = () => {};
      t.after(() => {
        if (previousCssLoader) require.extensions['.css'] = previousCssLoader;
        else delete require.extensions['.css'];
      });
      const { I18nProvider } = require('@/contexts/i18n-context');
      const { GenerationContext } = require('@/components/layout/generation-context');
      const { generationApi } = require('@/lib/generation-tasks');
      const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
      const Panel = require('./capability-task-panel.tsx').default;
      const { formPanel: FormPanel, ...settings } = CAPABILITY_CONFIGS[ability];
      const model = {
        model_type: ability === 'text2video' ? 'video' : 'image',
        model_name: 'demo',
      };
      let task, form;
      const config = {
        ...settings,
        formPanel: (props) => {
          form = props.form;
          return React.createElement(FormPanel, props);
        },
      };
      const create = t.mock.method(generationApi, 'create', async (body) => {
        task = {
          ...body,
          task_id: 'my-task',
          model_uid: 'uid',
          created_at: 100,
          status: 'running',
          progress: 0.35,
          elapsed_seconds: 4,
          eta_seconds: 7,
          artifacts: [],
        };
        return task;
      });
      const cancel = t.mock.method(generationApi, 'cancel', async () => {});
      const detail = t.mock.method(generationApi, 'detail', async () => task);
      const file = t.mock.method(
        generationApi,
        'url',
        async () => new Blob(['media'], { type: mime })
      );
      const context = { watch: () => () => {}, update: () => {}, refresh: () => {}, tasks: [] };
      const render = async (key) =>
        act(async () => {
          const items = task ? [{ ...task, parameters: undefined, progress: null }] : [];
          root.render(
            React.createElement(
              I18nProvider,
              null,
              React.createElement(
                GenerationContext.Provider,
                { value: { ...context, tasks: items } },
                React.createElement(Panel, { config, model, modelUid: 'uid', key })
              )
            )
          );
        });
      if (ability === 'text2image') {
        model.model_name = 'Ideogram-4.6-dev';
        await render('ideogram');
        assert.equal(document.querySelectorAll('textarea').length, 1);
        model.model_name = 'demo';
      }
      await render('before');
      await act(async () =>
        form.setFieldsValue({ prompt: 'mountains', negative_prompt: 'blurry', seed: '31' })
      );
      await act(async () => {
        document
          .querySelector('form')
          .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }));
      });
      assert.equal(create.mock.callCount(), 1);
      assert.equal(task.type, type);
      assert.equal(task.parameters.model, 'uid');
      assert.ok(task.client_request_id);
      await render('before');
      await act(async () => root.render(null));
      assert.equal(cancel.mock.callCount(), 0);
      await render('after');
      assert.ok(detail.mock.callCount() > 0);
      assert.equal(form.getFieldValue('prompt'), 'mountains');
      assert.equal(form.getFieldValue('negative_prompt'), 'blurry');
      assert.equal(String(form.getFieldValue('seed')), '31');
      assert.equal(document.querySelector('button[type=submit]').disabled, true);
      await act(async () => form.setFieldValue('prompt', 'next prompt'));
      task = {
        ...task,
        status: 'succeeded',
        progress: 1,
        artifacts: [{ id: '0', mime_type: mime, url: '/result' }],
      };
      await render('after');
      assert.equal(form.getFieldValue('prompt'), 'next prompt');
      assert.equal(document.querySelector('button[type=submit]').disabled, false);
      assert.ok(document.querySelector('a[download]'));
      assert.equal(file.mock.callCount(), 1);
      assert.match(document.body.textContent, /Duration|耗时/);
      const completed = task;
      task = undefined;
      await render('after');
      assert.ok(document.querySelector('a[download]'));
      task = completed;
      task = {
        ...task,
        task_id: 'other-tab',
        status: 'running',
        artifacts: [],
        parameters: { prompt: 'remote prompt' },
      };
      await render('after');
      assert.equal(form.getFieldValue('prompt'), 'next prompt');
      assert.equal(document.querySelector('button[type=submit]').disabled, true);
      let resolveDetail;
      detail.mock.mockImplementation(
        () =>
          new Promise((resolve) => {
            resolveDetail = resolve;
          })
      );
      await render('seed-before-restore');
      const seedButton = [...document.querySelectorAll('button')].find((button) =>
        button.textContent.includes('🎲')
      );
      await act(async () => seedButton.click());
      const chosenSeed = form.getFieldValue('seed');
      assert.ok(String(chosenSeed).length > 0);
      await act(async () => resolveDetail(task));
      assert.equal(form.getFieldValue('seed'), chosenSeed);
      assert.equal(form.getFieldValue('prompt') || '', '');
      await render('swap-before-restore');
      await act(async () => form.setFieldsValue({ width: 512, height: 768 }));
      await act(async () =>
        document.querySelector('button .lucide-arrow-left-right').closest('button').click()
      );
      await act(async () => resolveDetail(task));
      assert.equal(Number(form.getFieldValue('width')), 768);
      assert.equal(Number(form.getFieldValue('height')), 512);
      await render('slow-restore');
      const input = document.querySelector('textarea');
      await act(async () => {
        Object.getOwnPropertyDescriptor(dom.window.HTMLTextAreaElement.prototype, 'value').set.call(
          input,
          'typed during recovery'
        );
        input.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
      });
      assert.equal(form.getFieldValue('prompt'), 'typed during recovery');
      await act(async () => resolveDetail(task));
      assert.equal(form.getFieldValue('prompt'), 'typed during recovery');
      task = { ...completed, status: 'running', artifacts: [] };
      detail.mock.mockImplementation(async () => completed);
      await render('stale');
      assert.equal(form.getFieldValue('prompt') || '', '');
      assert.equal(document.querySelector('a[download]'), null);
      assert.equal(file.mock.callCount(), 1);
      task = { ...task, task_id: 'replacement', parameters: { prompt: 'new active task' } };
      detail.mock.mockImplementation(async () => task);
      await render('stale');
      assert.equal(form.getFieldValue('prompt'), 'new active task');
      const reads = detail.mock.callCount();
      for (const status of ['succeeded', 'failed', 'cancelled']) {
        task = { ...task, status };
        await render('returned-' + status);
        assert.equal(form.getFieldValue('prompt') || '', '');
        assert.equal(form.getFieldValue('negative_prompt') || '', '');
        assert.equal(document.querySelector('a[download]'), null);
        assert.equal(document.querySelector('button[type=submit]').disabled, false);
        assert.equal(detail.mock.callCount(), reads);
        assert.equal(file.mock.callCount(), 1);
      }
      assert.equal(create.mock.callCount(), 1);
      assert.equal(cancel.mock.callCount(), 0);
    }
  );
}

for (const watching of [true, false]) {
  test('generation failure stays inline without a toast, watching=' + watching, async (t) => {
    const { root } = mountTestDom(t);
    const { I18nProvider } = require('@/contexts/i18n-context');
    const { GenerationProvider } = require('@/components/layout/generation-tasks');
    const { useGenerationTasks } = require('@/components/layout/generation-context');
    const { TaskOutput } = require('@/components/layout/generation-drawer');
    const { generationApi } = require('@/lib/generation-tasks');
    const { toast } = require('sonner');
    const notify = t.mock.method(toast, 'custom', () => {});
    let task = { task_id: 'task', model_name: 'demo', status: 'running' };
    const list = t.mock.method(generationApi, 'list', async () => ({ items: [task] }));
    t.mock.timers.enable({ apis: ['setTimeout'] });
    function View() {
      const { watch, tasks } = useGenerationTasks();
      const taskId = tasks?.[0]?.task_id ?? 'task';
      React.useEffect(() => (watching ? watch(taskId) : undefined), [watch, taskId]);
      return tasks?.length ? React.createElement(TaskOutput, { task: tasks[0] }) : null;
    }
    await act(async () =>
      root.render(
        React.createElement(
          I18nProvider,
          null,
          React.createElement(GenerationProvider, null, React.createElement(View))
        )
      )
    );
    assert.equal(list.mock.callCount(), 1);
    // A hidden tab still polls and refreshes on visibility changes.
    Object.defineProperty(document, 'hidden', { configurable: true, value: true });
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'));
    });
    assert.equal(list.mock.callCount(), 2);
    await act(async () => {
      t.mock.timers.tick(4999);
    });
    assert.equal(list.mock.callCount(), 2);
    await act(async () => {
      t.mock.timers.tick(1);
    });
    assert.equal(list.mock.callCount(), 3);
    Object.defineProperty(document, 'hidden', { configurable: true, value: false });
    task = { ...task, status: 'failed', error: 'index 51 is out of bounds' };
    await act(async () => {
      document.dispatchEvent(new Event('visibilitychange'));
    });
    assert.equal(list.mock.callCount(), 4);
    assert.ok(document.body.textContent.includes(task.error));
    await act(async () => {
      t.mock.timers.tick(29999);
    });
    assert.equal(list.mock.callCount(), 4);
    await act(async () => {
      t.mock.timers.tick(1);
    });
    assert.equal(list.mock.callCount(), 5);
    assert.equal(notify.mock.callCount(), 0);
    task = {
      task_id: 'success',
      model_name: 'demo',
      type: 'text_to_image',
      status: 'running',
      artifacts: [],
    };
    await act(async () => document.dispatchEvent(new Event('visibilitychange')));
    task = { ...task, status: 'succeeded' };
    await act(async () => document.dispatchEvent(new Event('visibilitychange')));
    assert.equal(notify.mock.callCount(), watching ? 0 : 1);
  });
}

test('reuse checks the name as well as the instance UID', () => {
  const { matchesGenerationModel } = require('@/lib/generation-tasks');
  const input = { type: 'text_to_image', model_uid: 'shared', model_name: 'before' };
  assert.equal(matchesGenerationModel(input, 'shared', 'before'), true);
  assert.equal(matchesGenerationModel(input, 'shared', 'after'), false);
});

test('permission changes preserve drafts and dismiss only session notices', async (t) => {
  const { root } = mountTestDom(t);
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { GenerationProvider } = require('@/components/layout/generation-tasks');
  const { generationApi } = require('@/lib/generation-tasks');
  const { toast } = require('sonner');
  const notify = t.mock.method(toast, 'custom', () => {});
  const dismiss = t.mock.method(toast, 'dismiss', () => {});
  let task = {
    task_id: 'new-completion',
    model_name: 'demo',
    status: 'running',
    type: 'text_to_image',
  };
  const list = t.mock.method(generationApi, 'list', async () => ({ items: [task] }));
  Object.defineProperty(document, 'hidden', { configurable: true, value: false });
  const render = (enabled) =>
    act(async () =>
      root.render(
        React.createElement(
          I18nProvider,
          null,
          React.createElement(
            GenerationProvider,
            { enabled },
            React.createElement('input', { id: 'draft' })
          )
        )
      )
    );
  await render(false);
  const draft = document.querySelector('#draft');
  draft.value = 'keep';
  assert.equal(list.mock.callCount(), 0);
  await render(true);
  assert.equal(document.querySelector('#draft'), draft);
  task = { ...task, status: 'succeeded' };
  await act(async () => document.dispatchEvent(new Event('visibilitychange')));
  assert.equal(notify.mock.callCount(), 1);
  await render(false);
  assert.equal(document.querySelector('#draft').value, 'keep');
  assert.deepEqual(
    dismiss.mock.calls.map((c) => c.arguments[0]),
    ['generation-new-completion']
  );
});

test('a pending deletion cannot reopen the drawer or replace a newer selection', async (t) => {
  const { root } = mountTestDom(t);
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { generationApi } = require('@/lib/generation-tasks');
  const { useGenerationTasks } = require('@/components/layout/generation-context');
  const provider = require.resolve('@/components/layout/generation-tasks');
  const drawer = require.resolve('@/components/layout/generation-drawer');
  const original = require.cache[provider];
  const originalDrawer = require.cache[drawer];
  let visible;
  function Drawer(props) {
    React.useEffect(() => {
      visible = props;
      return () => {
        visible = null;
      };
    }, [props]);
    return null;
  }
  delete require.cache[provider];
  require.cache[drawer] = { ...originalDrawer, exports: { GenerationDrawer: Drawer } };
  const { GenerationProvider } = require(provider);
  require.cache[drawer] = originalDrawer;
  require.cache[provider] = original;
  let context;
  function View() {
    context = useGenerationTasks();
    return null;
  }
  t.mock.method(generationApi, 'list', async () => ({ items: [] }));
  let finish;
  t.mock.method(
    generationApi,
    'remove',
    () =>
      new Promise((resolve) => {
        finish = resolve;
      })
  );
  await act(async () =>
    root.render(
      React.createElement(
        I18nProvider,
        null,
        React.createElement(GenerationProvider, null, React.createElement(View))
      )
    )
  );
  for (const next of [null, 'another']) {
    await act(async () => context.open('old'));
    const pending = visible.remove('old');
    await act(async () => (next ? visible.select(next) : visible.close()));
    await act(async () => {
      finish();
      await pending;
    });
    assert.equal(visible?.id ?? null, next);
  }
});

function mountGenerationDrawer(t) {
  const { root } = mountTestDom(t);
  const { GenerationContext } = require('@/components/layout/generation-context');
  const { I18nProvider } = require('@/contexts/i18n-context');
  const push = t.mock.fn();
  const close = t.mock.fn();
  const update = t.mock.fn();
  const path = require.resolve('@/components/layout/generation-drawer');
  const wrapper = ({ children }) => children;
  const mocks = {
    'next/navigation': { useRouter: () => ({ push }), usePathname: () => window.location.pathname },
    '@/hooks/use-menu-auth': { useMenuAuth: () => ({ isAdmin: false }) },
    '@/components/ui/sheet': {
      Sheet: wrapper,
      SheetContent: wrapper,
      SheetHeader: wrapper,
      SheetTitle: wrapper,
      SheetDescription: wrapper,
    },
  };
  const { GenerationDrawer: Drawer } = withPageMocks(path, mocks);
  const row = {
    task_id: 'item',
    model_uid: 'uid',
    model_name: 'demo',
    type: 'text_to_image',
    created_at: 100,
    status: 'failed',
    artifacts: [],
  };
  const render = (id, task = row, lastOnFirstPage = task, firstCursor = 'older') =>
    act(async () =>
      root.render(
        id === null
          ? null
          : React.createElement(
              I18nProvider,
              null,
              React.createElement(
                GenerationContext.Provider,
                { value: { tasks: [task], update } },
                React.createElement(Drawer, {
                  id,
                  close,
                  firstCursor,
                  lastOnFirstPage,
                  select: () => {},
                  remove: async () => true,
                })
              )
            )
      )
    );
  return { row, render, update, push, close };
}

test('late reuse cannot stage settings or navigate after selection change or dismissal', async (t) => {
  const { render, push, close } = mountGenerationDrawer(t);
  const { generationApi, takeGeneration } = require('@/lib/generation-tasks');
  let finish;
  const detail = t.mock.method(
    generationApi,
    'detail',
    () =>
      new Promise((resolve) => {
        finish = resolve;
      })
  );
  for (const next of ['another', 'item', null]) {
    await render('item');
    await act(async () => document.querySelector('section button:not([aria-expanded])').click());
    assert.equal(typeof finish, 'function');
    if (next === 'item') {
      window.dispatchEvent(new Event('popstate'));
      window.dispatchEvent(new Event('popstate'));
    }
    await render(next);
    await act(async () => finish({ parameters: { prompt: 'old' } }));
    assert.equal(takeGeneration('uid'), undefined);
  }
  assert.equal(detail.mock.callCount(), 3);
  assert.equal(push.mock.callCount(), 0);
  assert.equal(close.mock.callCount(), 0);
});

test('a slow progress read cannot override a newer Stop response', async (t) => {
  const { row, render, update } = mountGenerationDrawer(t);
  const { generationApi } = require('@/lib/generation-tasks');
  const pending = [];
  t.mock.method(generationApi, 'detail', () => new Promise((resolve) => pending.push(resolve)));
  const active = { ...row, status: 'running' };
  await render('item', active);
  await render('item', { ...row, status: 'cancelling', error: 'abort_unsupported' });
  await act(async () => pending[0](active));
  assert.equal(update.mock.callCount(), 0);
  assert.ok(document.querySelector('[role=status]'));
});

test('older generations stay accessible across first page refreshes', async (t) => {
  const { row, render } = mountGenerationDrawer(t);
  const { generationApi } = require('@/lib/generation-tasks');
  const list = t.mock.method(generationApi, 'list', async () => ({
    items: [{ ...row, task_id: 'old' }],
  }));
  await render('');
  await act(async () => document.querySelector('button:not([aria-expanded])').click());
  assert.deepEqual(list.mock.calls[0].arguments, ['older']);
  assert.equal(document.querySelectorAll('section').length, 2);
  await render('', { ...row, task_id: 'new' });
  assert.equal(document.querySelectorAll('section').length, 3);
});

test('a deleted first-page row stays removed while displaced history remains available', async (t) => {
  const { row, render } = mountGenerationDrawer(t);
  const { generationApi } = require('@/lib/generation-tasks');
  t.mock.method(generationApi, 'list', async () => ({
    items: [{ ...row, task_id: 'older', finished_at: 5 }],
  }));
  const detail = t.mock.method(generationApi, 'detail');
  await render('', { ...row, finished_at: 20 });
  await act(async () => document.querySelector('button:not([aria-expanded])').click());
  await render(
    '',
    { ...row, task_id: 'new', finished_at: 30 },
    { task_id: 'boundary', finished_at: 10 }
  );
  assert.equal(document.querySelectorAll('section').length, 2);
  await render('new', { ...row, task_id: 'another', finished_at: 40 });
  // The new completion has rolled off page one. The deleted row stays gone.
  assert.equal(document.querySelectorAll('section').length, 3);
  assert.ok(document.querySelector('button[aria-expanded=true]'));
  assert.equal(detail.mock.callCount(), 0);
});

test('pending reuse waits for an intervening task without changing its form', async (t) => {
  const { root } = mountTestDom(t);
  const { GenerationContext } = require('@/components/layout/generation-context');
  const { useModelGeneration } = require('./use-model-generation.ts');
  const { generationApi } = require('@/lib/generation-tasks');
  const form = require('@/hooks/use-form').createForm();
  const row = {
    type: 'text_to_image',
    model_name: 'demo',
    model_uid: 'uid',
    task_id: 'running',
    status: 'running',
    parameters: { prompt: 'active' },
  };
  const reuse = { ...row, task_id: 'original', parameters: { prompt: 'reused' } };
  t.mock.method(generationApi, 'detail', async () => row);
  function View() {
    useModelGeneration(form, 'uid', 'demo', row.type, reuse);
    return null;
  }
  const refresh = t.mock.fn();
  const render = (tasks) =>
    act(async () =>
      root.render(
        React.createElement(
          GenerationContext.Provider,
          { value: { tasks, refresh } },
          React.createElement(View)
        )
      )
    );
  await render([row]);
  assert.equal(form.getFieldValue('prompt'), 'active');
  await render([{ ...row, status: 'succeeded' }]);
  assert.equal(form.getFieldValue('prompt'), 'reused');
});

for (const unavailable of [false, true]) {
  test(
    'first successful visit refresh restores an untouched form, unavailable=' + unavailable,
    async (t) => {
      const { root } = mountTestDom(t);
      const { GenerationContext } = require('@/components/layout/generation-context');
      const { useModelGeneration } = require('./use-model-generation.ts');
      const { createForm } = require('@/hooks/use-form');
      const { generationApi } = require('@/lib/generation-tasks');
      const form = createForm();
      let state;
      const row = {
        type: 'text_to_image',
        task_id: 'running',
        model_uid: 'uid',
        model_name: 'demo',
        status: 'running',
        parameters: { prompt: 'restored' },
      };
      const detail = t.mock.method(generationApi, 'detail', async () => row);
      const refresh = t.mock.fn();
      function View() {
        state = useModelGeneration(form, 'uid', 'demo', row.type);
        return null;
      }
      const render = (tasks, failed = false, key = 'first') =>
        act(async () =>
          root.render(
            React.createElement(
              GenerationContext.Provider,
              { value: { tasks, unavailable: failed, refresh, snapshot: tasks?.length ? 2 : 1 } },
              React.createElement(View, { key })
            )
          )
        );
      await render(unavailable ? null : [], unavailable);
      assert.equal(refresh.mock.callCount(), 1);
      await render([]); // local deletion, still the same server snapshot
      await render([row]);
      assert.equal(form.getFieldValue('prompt'), 'restored');
      detail.mock.mockImplementation(async () => {
        throw new Error('offline');
      });
      await render([row], false, 'retry');
      assert.equal(state.loadError, true);
      if (unavailable) {
        detail.mock.mockImplementation(async () => ({ ...row, status: 'succeeded' }));
        await act(async () => state.refresh());
        assert.equal(state.loadError, false);
      }
      await render([{ ...row, status: 'succeeded' }], false, 'retry');
      assert.equal(state.loadError, false);
    }
  );
}

function withPageMocks(path, mocks) {
  const Module = require('node:module');
  const previous = Module.prototype.require;
  const original = require.cache[path];
  try {
    Module.prototype.require = function (id) {
      return this.filename === path && Object.hasOwn(mocks, id)
        ? mocks[id]
        : previous.call(this, id);
    };
    delete require.cache[path];
    return require(path);
  } finally {
    Module.prototype.require = previous;
    if (original) require.cache[path] = original;
    else delete require.cache[path];
  }
}

test('query-only navigation mounts a fresh detail for each namespaced model', async (t) => {
  const { root } = mountTestDom(t);
  let uid = 'team/a';
  function Detail({ modelUid }) {
    const [loaded] = React.useState(modelUid);
    return loaded;
  }
  const Page = withPageMocks(require.resolve('@/app/running-model/[modelUid]/page-client'), {
    'next/navigation': {
      usePathname: () => '/running-model/__shell__',
      useSearchParams: () => new URLSearchParams({ model_uid: uid }),
    },
    '@/components/pages/running-model-detail': { __esModule: true, default: Detail },
  }).default;
  for (const name of ['team/a', 'team/b']) {
    uid = name;
    await act(async () => root.render(React.createElement(Page)));
    assert.equal(document.body.textContent, name);
  }
});

test('an unsaved preference survives header changes through the draft value', async (t) => {
  const { root, dom } = mountTestDom(t);
  const { I18nProvider } = require('@/contexts/i18n-context');
  let theme = 'light';
  const save = t.mock.fn();
  const { PreferenceForm } = withPageMocks(require.resolve('@/components/pages/preferences'), {
    'next-themes': { useTheme: () => ({ theme }) },
  });
  const render = () =>
    act(async () =>
      root.render(
        React.createElement(
          I18nProvider,
          null,
          React.createElement(PreferenceForm, { onSave: save })
        )
      )
    );
  await render();
  await act(async () => document.querySelectorAll('[role=radio]')[1].click());
  theme = 'dark';
  await render();
  theme = 'light';
  await render();
  await act(async () =>
    document
      .querySelector('form')
      .dispatchEvent(new dom.window.Event('submit', { bubbles: true, cancelable: true }))
  );
  assert.equal(save.mock.calls[0].arguments[0].theme, 'dark');
});

test('concurrent anonymous requests use a single committed owner', async (t) => {
  mountTestDom(t);
  const request = require('@/lib/request').default;
  const { generationApi } = require('@/lib/generation-tasks');
  const owner = (_url, opts) => opts.headers['X-Generation-Session'];
  t.mock.method(request, 'get', owner);
  t.mock.method(request, 'post', (url, _input, opts) => owner(url, opts));
  localStorage.setItem('token', require('@/constants').NO_AUTH);
  const ids = await Promise.all([
    generationApi.create({}),
    generationApi.list(),
    generationApi.detail('item'),
  ]);
  assert.ok(ids[0]);
  assert.equal(new Set(ids).size, 1);
  assert.equal(await generationApi.list(), ids[0]);
});

test('anonymous submission survives unavailable IndexedDB and storage recovery', async (t) => {
  mountTestDom(t);
  const request = require('@/lib/request').default;
  const { generationApi } = require('@/lib/generation-tasks');
  localStorage.setItem('token', require('@/constants').NO_AUTH);
  const storage = globalThis.indexedDB;
  globalThis.indexedDB = undefined;
  let tail = Promise.resolve();
  const lock = t.mock.fn((_key, callback) => (tail = tail.then(callback)));
  Object.defineProperty(navigator, 'locks', { value: { request: lock }, configurable: true });
  const post = t.mock.method(
    request,
    'post',
    (_url, _input, opts) => opts.headers['X-Generation-Session']
  );
  t.mock.method(request, 'get', (_url, opts) => opts.headers['X-Generation-Session']);
  const [owner, sibling] = await Promise.all([
    generationApi.create({ type: 'text_to_image' }),
    generationApi.list(),
  ]);
  assert.ok(owner);
  assert.equal(owner, sibling);
  assert.equal(lock.mock.callCount(), 2);
  delete navigator.locks;
  assert.equal(post.mock.callCount(), 1);
  assert.equal(owner, localStorage.getItem('xinference.generation-session'));
  assert.equal(await generationApi.list(), owner);
  globalThis.indexedDB = storage;
  assert.equal(await generationApi.detail('item'), owner);
});

test('anonymous tabs cannot split an uncoordinated first allocation', async (t) => {
  mountTestDom(t);
  const { generationApi, GenerationStorageError } = require('@/lib/generation-tasks');
  const post = t.mock.method(
    require('@/lib/request').default,
    'post',
    (_url, _input, opts) => opts.headers['X-Generation-Session']
  );
  localStorage.setItem('token', require('@/constants').NO_AUTH);
  globalThis.indexedDB = undefined;
  await Promise.all(
    [1, 2].map(() => assert.rejects(generationApi.create({}), GenerationStorageError))
  );
  assert.equal(post.mock.callCount(), 0);
  assert.equal(localStorage.getItem('xinference.generation-session'), null);
  localStorage.setItem('xinference.generation-session', 'existing');
  assert.equal(await generationApi.create({}), 'existing');
});

test('background history and progress polls yield to another tab until its lease expires', (t) => {
  mountTestDom(t);
  const { canPoll } = require('@/lib/generation-tasks');
  for (const key of ['list', 'detail']) {
    localStorage.setItem('xinference.generation-poll.' + key, 'other:' + (Date.now() + 5000));
    assert.equal(canPoll(key, 5000), false);
    localStorage.setItem('xinference.generation-poll.' + key, 'other:1');
    assert.equal(canPoll(key, 5000), true);
  }
});

test('video reuse clears optional defaults and retains explicit zero overrides', () => {
  const { restoreGenerationValues } = require('@/lib/generation-tasks');
  const { deepMerge } = require('@/lib/form');
  const defaults = {
    width: 512,
    height: 512,
    num_frames: 16,
    fps: 8,
    num_inference_steps: 25,
    guidance_scale: 7.5,
  };
  const restore = (kwargs) =>
    deepMerge(defaults, restoreGenerationValues('text_to_video', { kwargs }));
  const { CAPABILITY_CONFIGS } = require('../capability-config.tsx');
  const next = (kwargs) => {
    const request = CAPABILITY_CONFIGS.text2video.transformValues({
      model: { model_name: 'Wan2.1-1.3B' },
      modelUid: 'video-model',
      values: { prompt: 'test', ...restore(kwargs) },
    });
    return JSON.parse(request.kwargs ?? '{}');
  };
  assert.deepEqual(next({}), {});
  // Restore explicit values independently of the request builder's positive-only filter.
  assert.equal(restore({ guidance_scale: 0 }).guidance_scale, 0);
  const explicit = {
    width: 832,
    height: 480,
    num_frames: 81,
    guidance_scale: 3,
    fps: 10,
    num_inference_steps: 50,
  };
  assert.deepEqual(next(explicit), explicit);
});

for (const staleFailure of [true, false]) {
  test('a rebased drawer fences in-flight pagination, failure=' + staleFailure, async (t) => {
    const { row, render } = mountGenerationDrawer(t);
    const { generationApi } = require('@/lib/generation-tasks');
    const pending = [];
    const list = t.mock.method(
      generationApi,
      'list',
      () => new Promise((resolve, reject) => pending.push({ resolve, reject }))
    );
    const button = () => document.querySelector('button:not([aria-expanded])');
    await render('', { ...row, finished_at: 1 });
    await act(async () => button().click());
    const latest = { ...row, task_id: 'latest', finished_at: 200 };
    await render('', latest, latest, 'new-page');
    assert.equal(button().disabled, false);
    await act(async () => button().click());
    assert.deepEqual(
      list.mock.calls.map((call) => call.arguments[0]),
      ['older', 'new-page']
    );
    await act(async () => {
      if (staleFailure) pending[0].reject(new Error('offline'));
      else pending[0].resolve({ items: [{ ...row, task_id: 'stale' }] });
    });
    assert.equal(button().disabled, true);
    await act(async () =>
      pending[1].resolve({
        items: [{ ...row, task_id: 'gap', finished_at: 150 }],
        next_cursor: 'next',
      })
    );
    assert.equal(button().disabled, false);
    assert.equal(document.querySelectorAll('section').length, 2);
  });
}

test('a suspended drawer resumes from the live page when it has lost all overlap', async (t) => {
  const { row, render } = mountGenerationDrawer(t);
  const { generationApi } = require('@/lib/generation-tasks');
  const list = t.mock.method(generationApi, 'list', async (cursor) => ({
    items: [
      {
        ...row,
        task_id: cursor === 'new-page' ? 'gap' : 'old',
        finished_at: cursor === 'new-page' ? 150 : 0,
      },
    ],
    next_cursor: 'old-continuation',
  }));
  const more = () => act(async () => document.querySelector('button:not([aria-expanded])').click());
  await render('', { ...row, finished_at: 1 });
  await more();
  const latest = { ...row, task_id: 'latest', finished_at: 200 };
  await render('', latest, latest, 'new-page');
  await more();
  assert.deepEqual(
    list.mock.calls.map((call) => call.arguments[0]),
    ['older', 'new-page']
  );
  assert.equal(document.querySelectorAll('section').length, 2);
});

test('a delayed first older page does not lose completions that roll off during loading', async (t) => {
  const { row, render } = mountGenerationDrawer(t);
  const { generationApi } = require('@/lib/generation-tasks');
  let finish;
  t.mock.method(
    generationApi,
    'list',
    () =>
      new Promise((resolve) => {
        finish = resolve;
      })
  );
  await render('', { ...row, finished_at: 1 });
  await act(async () => document.querySelector('button:not([aria-expanded])').click());
  await render('', { ...row, task_id: 'middle', finished_at: 2 });
  await render('', { ...row, task_id: 'latest', finished_at: 3 });
  await act(async () => finish({ items: [{ ...row, task_id: 'old', finished_at: 0 }] }));
  assert.equal(document.querySelectorAll('section').length, 4);
});

test('only a missing task evicts a paged result on reuse', async (t) => {
  const { row, render } = mountGenerationDrawer(t);
  const { generationApi } = require('@/lib/generation-tasks');
  t.mock.method(generationApi, 'list', async () => ({
    items: [{ ...row, task_id: 'old', finished_at: 1 }],
  }));
  let detail = 'Artifact not found';
  t.mock.method(generationApi, 'detail', async () => {
    throw { response: { status: 404, data: { detail } } };
  });
  t.mock.method(require('sonner').toast, 'error', () => {});
  await render('', { ...row, finished_at: 2 });
  await act(async () => document.querySelector('button:not([aria-expanded])').click());
  await render('old', { ...row, finished_at: 2 });
  const reuse = () =>
    act(async () => document.querySelector('section button:not([aria-expanded])').click());
  await reuse();
  assert.equal(document.querySelectorAll('section').length, 2);
  detail = 'Task not found';
  await reuse();
  assert.equal(document.querySelectorAll('section').length, 1);
});

for (const matching of [true, false]) {
  test(
    'lost submission response retires only the recovered client key, match=' + matching,
    async (t) => {
      const { root } = mountTestDom(t);
      const { GenerationContext } = require('@/components/layout/generation-context');
      const { useModelGeneration } = require('./use-model-generation.ts');
      const { generationApi } = require('@/lib/generation-tasks');
      const form = require('@/hooks/use-form').createForm();
      let state, row;
      const create = t.mock.method(generationApi, 'create', async (input) => {
        row = { ...input, model_uid: 'uid', task_id: 'accepted', status: 'running' };
        if (!matching) row.client_request_id = 'unrelated';
        throw new Error('connection lost');
      });
      t.mock.method(generationApi, 'detail', async () => row);
      const refresh = () => {};
      function View() {
        state = useModelGeneration(form, 'uid', 'demo', 'text_to_image');
        return null;
      }
      const render = (tasks) =>
        act(async () =>
          root.render(
            React.createElement(
              GenerationContext.Provider,
              { value: { tasks, refresh } },
              React.createElement(View)
            )
          )
        );
      const submit = () => act(async () => state.submit(() => ({ prompt: 'same' })));
      await render([]);
      await submit();
      await render([row]);
      row = { ...row, status: 'succeeded' };
      await render([row]);
      assert.equal(state.task.status, 'succeeded');
      await submit();
      const keys = create.mock.calls.map((call) => call.arguments[0].client_request_id);
      assert.equal(keys.length, 2);
      assert.equal(keys[0] !== keys[1], matching);
    }
  );
}

test('a stale detail cannot downgrade a Stop even within the same React batch', async (t) => {
  const { root } = mountTestDom(t);
  const { I18nProvider } = require('@/contexts/i18n-context');
  const { GenerationProvider } = require('@/components/layout/generation-tasks');
  const { useGenerationTasks } = require('@/components/layout/generation-context');
  const { generationApi } = require('@/lib/generation-tasks');
  const row = { task_id: 'batch', status: 'running', created_at: 1 };
  t.mock.method(generationApi, 'list', async () => ({ items: [row] }));
  let context;
  function View() {
    context = useGenerationTasks();
    return null;
  }
  await act(async () =>
    root.render(
      React.createElement(
        I18nProvider,
        null,
        React.createElement(GenerationProvider, null, React.createElement(View))
      )
    )
  );
  const stopped = { ...row, status: 'cancelling', error: 'abort_unsupported' };
  await act(async () => {
    context.update(stopped);
    context.update(row);
  });
  assert.deepEqual(context.tasks, [stopped]);
});

test('a Guard rate limit pauses both list and progress polls across tabs', (t) => {
  mountTestDom(t);
  const { canPoll, deferLimitedPoll } = require('@/lib/generation-tasks');
  const now = Date.now();
  const clock = t.mock.method(Date, 'now', () => now);
  deferLimitedPoll({ response: { status: 429, headers: { 'retry-after': '90' } } });
  assert.equal(canPoll('list', 5000), false);
  clock.mock.mockImplementation(() => now + 61000);
  assert.equal(canPoll('detail', 2000), false);
  clock.mock.mockImplementation(() => now + 90001);
  assert.equal(canPoll('list', 5000), true);
});
