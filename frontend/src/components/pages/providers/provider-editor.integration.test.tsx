/* eslint-disable @typescript-eslint/no-require-imports -- Load the dialog after jsdom. */
import assert from 'node:assert/strict';
import { afterEach, it } from 'node:test';
import React, { act } from 'react';
import type { Root } from 'react-dom/client';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import { I18nProvider } from '@/contexts/i18n-context';

const dom = new JSDOM('', { url: 'http://localhost', pretendToBeVisual: true });
dom.window.localStorage.setItem('app_locale', 'en');
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  IS_REACT_ACT_ENVIRONMENT: true,
});
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis))
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
}
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const ProviderEditor = require('./provider-editor')
  .default as typeof import('./provider-editor').default;
let root: Root | undefined;

afterEach(async () => {
  await act(async () => root?.unmount());
  root = undefined;
});

async function edit(enabled = true) {
  const provider = {
    id: 'stored',
    revision: 'v1',
    name: 'Example',
    base_url: 'https://provider.example/v1',
    models: [
      { model: 'a', alias: 'reserved', enabled },
      { model: 'b', alias: 'other', enabled: true },
    ],
  };
  const editor = createRoot(document.createElement('div'));
  root = editor;
  await act(async () => {
    editor.render(
      <I18nProvider initialLocale="en">
        <ProviderEditor
          provider={provider}
          preset={0}
          reserved={new Set(['reserved'])}
          onClose={() => {}}
          onSaved={() => {}}
        />
      </I18nProvider>
    );
  });
  const buttons = [...document.querySelectorAll('button')];
  return {
    save: buttons.find((button) => button.textContent === 'Save')!,
    test: buttons.find((button) => button.textContent === 'Test connection')!,
    toggle: document.querySelector<HTMLButtonElement>('[role="switch"]')!,
    aliases: document.querySelectorAll<HTMLInputElement>('input[placeholder="alias"]'),
  };
}

async function input(field: HTMLInputElement, value: string) {
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')!.set!.call(field, value);
    field.dispatchEvent(new Event('input', { bubbles: true }));
  });
}

it('requires a fresh key for a changed endpoint before testing or saving', async () => {
  const { test, save } = await edit();
  const url = document.querySelector<HTMLInputElement>('input[type="url"]')!;
  const key = document.querySelector<HTMLInputElement>('#provider-api-key')!;
  const original = url.value;
  assert.equal(key.value, '');
  assert.ok(!test.disabled && !save.disabled);
  await input(url, original + '/');
  assert.ok(!test.disabled && !save.disabled);
  await input(url, 'https://other.example/v1');
  await input(key, '  ');
  assert.ok(test.disabled && save.disabled);
  await input(key, 'new-key');
  assert.ok(!test.disabled && !save.disabled);
  await input(url, '');
  assert.ok(test.disabled && save.disabled);
});

it('allows disabling a retained alias but blocks duplicates and reassignment', async () => {
  const { save, toggle, aliases } = await edit();
  assert.equal(save.disabled, false);
  await act(async () => toggle.click());
  assert.equal(toggle.getAttribute('aria-checked'), 'false');
  assert.equal(save.disabled, false);
  await input(aliases[0], 'other');
  assert.equal(save.disabled, true);
  await input(aliases[0], 'renamed');
  assert.equal(save.disabled, false);
  await input(aliases[1], 'reserved');
  assert.equal(save.disabled, true);
});

it('requires renaming a disabled, reserved alias before re-enabling it', async () => {
  const { save, toggle, aliases } = await edit(false);
  assert.equal(save.disabled, false);
  await act(async () => toggle.click());
  assert.equal(save.disabled, true);
  await input(aliases[0], 'renamed');
  assert.equal(save.disabled, false);
});
