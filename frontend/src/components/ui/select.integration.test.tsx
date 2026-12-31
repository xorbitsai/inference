/* eslint-disable @typescript-eslint/no-require-imports -- Load UI after jsdom. */
import assert from 'node:assert/strict';
import { afterEach, beforeEach, it } from 'node:test';
import React, { act } from 'react';
// @ts-expect-error -- jsdom has no declarations in this dependency tree.
import { JSDOM } from 'jsdom';
import type { Root } from 'react-dom/client';

const dom = new JSDOM('<!doctype html><html><body></body></html>', {
  url: 'http://localhost',
  pretendToBeVisual: true,
});
Object.assign(globalThis, {
  window: dom.window,
  document: dom.window.document,
  Event: dom.window.Event,
  CustomEvent: dom.window.CustomEvent,
  KeyboardEvent: dom.window.KeyboardEvent,
  MouseEvent: dom.window.MouseEvent,
  IS_REACT_ACT_ENVIRONMENT: true,
  requestAnimationFrame: (callback: FrameRequestCallback) => setTimeout(callback, 0),
  cancelAnimationFrame: (id: number) => clearTimeout(id),
  ResizeObserver: class {
    observe() {}
    unobserve() {}
    disconnect() {}
  },
});
Object.defineProperty(globalThis, 'navigator', { configurable: true, value: dom.window.navigator });
for (const key of Reflect.ownKeys(dom.window)) {
  if (!(key in globalThis))
    Object.defineProperty(globalThis, key, Object.getOwnPropertyDescriptor(dom.window, key)!);
}
const { createRoot } = require('react-dom/client') as typeof import('react-dom/client');
const scrolledIntoView: string[] = [];
Object.defineProperty(dom.window.Element.prototype, 'scrollIntoView', {
  configurable: true,
  writable: true,
  value: function (this: HTMLElement) {
    scrolledIntoView.push(this.id);
  },
});
const { I18nProvider } =
  require('@/contexts/i18n-context') as typeof import('@/contexts/i18n-context');
const { Select } = require('./select') as typeof import('./select');
const { Dialog, DialogContent, DialogDescription, DialogTitle } =
  require('./dialog') as typeof import('./dialog');

const OPTIONS = [
  { value: 'fast', label: 'Fast' },
  { value: 'balanced', label: 'Balanced' },
  { value: 'slow', label: 'Slow' },
];

let host: HTMLDivElement, root: Root;

beforeEach(() => {
  host = document.body.appendChild(document.createElement('div'));
  root = createRoot(host);
});

afterEach(async () => {
  await act(async () => root.unmount());
  host.remove();
});

async function render(element: React.ReactElement) {
  await act(async () => root.render(<I18nProvider initialLocale="en">{element}</I18nProvider>));
}

async function press(target: Element, key: string) {
  await act(async () => {
    target.dispatchEvent(
      new dom.window.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })
    );
  });
}

async function type(input: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(
    dom.window.HTMLInputElement.prototype,
    'value'
  )!.set!;
  await act(async () => {
    setter.call(input, value);
    input.dispatchEvent(new dom.window.Event('input', { bubbles: true }));
  });
}

function listbox() {
  return document.querySelector('[data-slot="select-dropdown"]');
}

function options() {
  return Array.from(document.querySelectorAll<HTMLElement>('[data-slot="select-option"]'));
}

it('drives the combobox from the keyboard and skips disabled options', async () => {
  const selected: string[] = [];
  let value: string | undefined;
  await render(
    <Select
      aria-label="precision"
      options={[
        { value: 'fast', label: 'Fast', disabled: true },
        { value: 'balanced', label: 'Balanced' },
        { value: 'slow', label: 'Slow' },
      ]}
      value={value}
      onChange={(next) => {
        value = next;
        selected.push(String(next));
      }}
    />
  );
  const trigger = host.querySelector<HTMLElement>('[role="combobox"]')!;
  assert.equal(trigger.getAttribute('aria-label'), 'precision');
  assert.equal(trigger.getAttribute('aria-haspopup'), 'listbox');
  await act(async () => trigger.focus());

  assert.equal(trigger.getAttribute('aria-expanded'), 'false');
  await press(trigger, 'ArrowDown');
  assert.equal(trigger.getAttribute('aria-expanded'), 'true');
  assert.ok(listbox());
  assert.equal(trigger.getAttribute('aria-activedescendant'), `${options()[1].id}`);

  await press(trigger, 'ArrowDown');
  assert.equal(trigger.getAttribute('aria-activedescendant'), options()[2].id);
  await press(trigger, 'ArrowDown');
  // Clamped at the last selectable option instead of running past the list.
  assert.equal(trigger.getAttribute('aria-activedescendant'), options()[2].id);

  await press(trigger, 'Enter');
  assert.deepEqual(selected, ['slow']);
  assert.equal(listbox(), null);
});

it('does not reference an option while the listbox has none', async () => {
  await render(<Select aria-label="empty" options={[]} />);
  const trigger = host.querySelector<HTMLElement>('[role="combobox"]')!;
  await act(async () => trigger.focus());
  await press(trigger, 'ArrowDown');
  assert.ok(listbox());
  assert.equal(trigger.getAttribute('aria-activedescendant'), null);
  // A listbox must own option children, so the empty state is announced as a
  // status message instead of an empty listbox.
  assert.equal(listbox()!.getAttribute('role'), null);
  assert.equal(listbox()!.querySelector('[role="status"]')?.textContent, 'No data available');
});

it('exposes a disabled trigger as disabled', async () => {
  await render(<Select aria-label="precision" options={OPTIONS} disabled />);
  const trigger = host.querySelector<HTMLElement>('[role="combobox"]')!;
  assert.equal(trigger.getAttribute('aria-disabled'), 'true');
});

it('keeps the portaled listbox open when focus falls to the body inside it', async () => {
  await render(<Select aria-label="precision" options={OPTIONS} />);
  const trigger = host.querySelector<HTMLElement>('[role="combobox"]')!;
  await act(async () => trigger.focus());
  await press(trigger, 'ArrowDown');
  assert.ok(listbox());

  // Clicking the list padding, its scrollbar or a disabled option moves focus to
  // the body (relatedTarget null) even though the interaction was inside the
  // portaled listbox, so that signal alone must not close it.
  await act(async () => trigger.blur());
  assert.ok(listbox());
});

it('closes the portaled listbox when focus moves to another control', async () => {
  const outside = document.body.appendChild(document.createElement('button'));
  try {
    await render(<Select aria-label="precision" options={OPTIONS} />);
    const trigger = host.querySelector<HTMLElement>('[role="combobox"]')!;
    await act(async () => trigger.focus());
    await press(trigger, 'ArrowDown');
    assert.ok(listbox());
    await act(async () => outside.focus());
    assert.equal(listbox(), null);
  } finally {
    outside.remove();
  }
});

it('keeps the typed search term while the interaction stays inside the list', async () => {
  await render(
    <Select
      showSearch
      aria-label="user"
      options={[
        { value: 'alice', label: 'Alice' },
        { value: 'bob', label: 'Bob' },
        { value: 'carol', label: 'Carol' },
      ]}
    />
  );
  const input = host.querySelector<HTMLInputElement>('input')!;
  await act(async () => input.focus());
  await type(input, 'car');

  // Clicking the list padding or its scrollbar moves focus to the body with no
  // related target; the listbox and the typed filter must both survive.
  await act(async () => input.blur());
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 150));
  });
  assert.ok(listbox());
  assert.equal(input.value, 'car');
});

it('does not commit a stale active option after clearing a searchable select', async () => {
  const changes: (string | undefined)[] = [];
  function Searchable() {
    const [value, setValue] = React.useState<string | undefined>('alice');
    return (
      <Select
        showSearch
        aria-label="user"
        value={value}
        options={[
          { value: 'alice', label: 'Alice' },
          { value: 'bob', label: 'Bob' },
        ]}
        onChange={(next) => {
          changes.push(next ?? undefined);
          setValue(next ?? undefined);
        }}
      />
    );
  }
  await render(<Searchable />);
  const input = host.querySelector<HTMLInputElement>('input')!;
  await act(async () => input.focus());
  await press(input, 'ArrowDown');
  await press(input, 'ArrowDown'); // highlight Bob
  await act(async () => host.querySelector<HTMLButtonElement>('button')!.click()); // clear

  await act(async () => input.blur());
  await act(async () => input.focus());
  await press(input, 'Enter');

  // Clearing reset the active option, so Enter commits the first option instead
  // of the Bob that was highlighted before the clear.
  assert.deepEqual(changes, [undefined, 'alice']);
});

it('gives the searchable input the combobox keyboard and ARIA model', async () => {
  const selected: string[] = [];
  await render(
    <Select
      showSearch
      aria-label="user"
      options={[
        { value: 'alice', label: 'Alice' },
        { value: 'bob', label: 'Bob' },
        { value: 'carol', label: 'Carol' },
      ]}
      onChange={(next) => selected.push(String(next))}
    />
  );
  const input = host.querySelector<HTMLInputElement>('input')!;
  assert.equal(input.getAttribute('role'), 'combobox');
  assert.equal(input.getAttribute('aria-label'), 'user');

  await act(async () => input.focus());
  assert.equal(input.getAttribute('aria-expanded'), 'true');
  assert.ok(input.getAttribute('aria-controls'));
  assert.equal(input.getAttribute('aria-autocomplete'), 'list');

  // Typing filters and invalidates the previously active option.
  await type(input, 'car');
  assert.equal(options().length, 1);
  assert.equal(input.getAttribute('aria-activedescendant'), null);

  await press(input, 'ArrowDown');
  assert.equal(input.getAttribute('aria-activedescendant'), options()[0].id);
  await press(input, 'Enter');
  assert.deepEqual(selected, ['carol']);
  assert.equal(listbox(), null);
  assert.equal(input.getAttribute('aria-expanded'), 'false');
});

it('scrolls the active option into view while the list is keyboard-navigated', async () => {
  scrolledIntoView.length = 0;
  await render(<Select aria-label="precision" options={OPTIONS} />);
  const trigger = host.querySelector<HTMLElement>('[role="combobox"]')!;
  await act(async () => trigger.focus());
  await press(trigger, 'ArrowDown');
  assert.ok(scrolledIntoView.at(-1)?.endsWith('-option-0'));
  await press(trigger, 'ArrowDown');
  assert.ok(scrolledIntoView.at(-1)?.endsWith('-option-1'));
});

it('labels the clear button', async () => {
  await render(<Select aria-label="precision" value="fast" options={OPTIONS} />);
  const clear = host.querySelector<HTMLButtonElement>('button[aria-label="Clear"]');
  assert.ok(clear);
});

it('reopens a searchable select with the mouse after a selection', async () => {
  await render(
    <Select
      showSearch
      aria-label="user"
      options={[
        { value: 'alice', label: 'Alice' },
        { value: 'bob', label: 'Bob' },
      ]}
    />
  );
  const input = host.querySelector<HTMLInputElement>('input')!;
  await act(async () => input.focus());
  assert.ok(listbox());
  const bob = options().find((option) => option.textContent?.includes('Bob'))!;
  await act(async () => bob.click());
  assert.equal(listbox(), null);

  // The option mousedown is prevented, so focus never left the input: clicking
  // it again fires no focus event and must still reopen the list.
  await act(async () => input.click());
  assert.ok(listbox());
});

it('closes the listbox on Escape when focus sits on the body inside a dialog', async () => {
  const dialogChanges: boolean[] = [];
  function Harness() {
    const [open, setOpen] = React.useState(true);
    return (
      <Dialog
        open={open}
        onOpenChange={(next) => {
          dialogChanges.push(next);
          setOpen(next);
        }}
      >
        <DialogContent>
          <DialogTitle>Launch model</DialogTitle>
          <DialogDescription>Choose the quantization.</DialogDescription>
          <Select aria-label="quantization" options={OPTIONS} />
        </DialogContent>
      </Dialog>
    );
  }
  await render(<Harness />);
  const trigger = document.querySelector<HTMLElement>('[role="combobox"]')!;
  await act(async () => trigger.focus());
  await press(trigger, 'ArrowDown');
  assert.ok(listbox());

  // Clicking the list padding or its scrollbar drops focus on the body while the
  // listbox stays open (the blur handler ignores a null relatedTarget).
  await act(async () => trigger.blur());
  assert.ok(listbox());

  await act(async () => {
    document.body.dispatchEvent(
      new dom.window.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true })
    );
  });
  assert.equal(listbox(), null);
  assert.ok(document.querySelector('[role="dialog"]'));
  assert.deepEqual(dialogChanges, []);
});

it('closes only the listbox on Escape while an enclosing dialog stays open', async () => {
  const dialogChanges: boolean[] = [];
  function Harness() {
    const [open, setOpen] = React.useState(true);
    return (
      <Dialog
        open={open}
        onOpenChange={(next) => {
          dialogChanges.push(next);
          setOpen(next);
        }}
      >
        <DialogContent>
          <DialogTitle>Launch model</DialogTitle>
          <DialogDescription>Choose the quantization.</DialogDescription>
          <Select aria-label="quantization" options={OPTIONS} />
        </DialogContent>
      </Dialog>
    );
  }
  await render(<Harness />);
  const trigger = document.querySelector<HTMLElement>('[role="combobox"]')!;
  await act(async () => trigger.focus());
  await press(trigger, 'ArrowDown');
  assert.ok(listbox());

  // Radix dismisses the dialog from a document capture listener; the listbox
  // must claim the key before it, otherwise Escape closes the dialog too.
  await press(trigger, 'Escape');
  assert.equal(listbox(), null);
  assert.ok(document.querySelector('[role="dialog"]'));
  assert.deepEqual(dialogChanges, []);

  // With the listbox closed, Escape keeps its normal dialog behavior.
  await press(trigger, 'Escape');
  assert.deepEqual(dialogChanges, [false]);
});
