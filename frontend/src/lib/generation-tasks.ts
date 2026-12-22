import { NO_AUTH } from '@/constants';
import { runningModelDetailHref } from '@/lib/model-instance-url';
import request from '@/lib/request';
import { getAuthSnapshot } from '@/lib/auth-storage';

export type GenerationType = 'text_to_image' | 'text_to_video';
export type GenerationArtifact = { id: string; mime_type: string; url: string };
export interface GenerationTask {
  task_id: string;
  client_request_id?: string;
  request_id: string;
  model_uid: string;
  model_name: string;
  type: GenerationType;
  status: 'running' | 'cancelling' | 'cancelled' | 'failed' | 'succeeded' | 'interrupted';
  created_at: number;
  finished_at?: number | null;
  expires_at: number | null;
  progress: number | null;
  elapsed_seconds: number;
  eta_seconds: number | null;
  error: string | null;
  artifacts: GenerationArtifact[];
  trace_id?: string | null;
  parameters?: Record<string, unknown>;
}

const base = '/v1/generation-tasks';
const item = (id: string) => base + '/' + encodeURIComponent(id);
const browserId = 'xinference.generation-session';

// randomUUID is unavailable on plain HTTP deployments.
export function generationId() {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  bytes[6] = (bytes[6] & 15) | 64;
  bytes[8] = (bytes[8] & 63) | 128;
  return Array.from(
    bytes,
    (v, i) => ([4, 6, 8, 10].includes(i) ? '-' : '') + v.toString(16).padStart(2, '0')
  ).join('');
}

export function isActive(task: GenerationTask) {
  return task.status === 'running' || task.status === 'cancelling';
}

export function generationFailure(task: GenerationTask) {
  const message = task.error?.trim();
  // Older servers stored only a generic English label. Use the localized status instead.
  return task.status === 'failed' && message && message !== 'Generation failed'
    ? message
    : undefined;
}

// A read/write transaction serializes first use across tabs, including plain
// HTTP deployments without Web Locks. Migrate the original profile ID once.
function indexedOwner(): Promise<string> {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(browserId, 1);
    open.onupgradeneeded = () => open.result.createObjectStore('session');
    open.onerror = () => reject(open.error);
    open.onsuccess = () => {
      const db = open.result;
      const tx = db.transaction('session', 'readwrite');
      db.close();
      const store = tx.objectStore('session');
      const read = store.get('owner');
      let owner: string;
      read.onsuccess = () => {
        owner = read.result;
        if (!owner) {
          try {
            owner = localStorage.getItem(browserId) || generationId();
          } catch {
            owner = generationId();
          }
          store.add(owner, 'owner');
        }
      };
      tx.oncomplete = () => resolve(owner);
      tx.onabort = () => reject(tx.error);
    };
  });
}

export class GenerationStorageError extends Error {}

async function resolveOwner(locked: boolean) {
  let owner: string;
  try {
    owner = await indexedOwner();
  } catch {
    // localStorage has no atomic create-if-absent. Without Web Locks it is
    // safe to reuse an existing profile, but two tabs must not mint new IDs.
    const existing = localStorage.getItem(browserId);
    if (existing) return existing;
    if (!locked)
      throw new GenerationStorageError(
        'Enable IndexedDB or use HTTPS to start anonymous generation in this browser.'
      );
    owner = generationId();
    localStorage.setItem(browserId, owner);
    if (localStorage.getItem(browserId) !== owner) throw new Error('Storage unavailable');
    return owner;
  }
  try {
    localStorage.setItem(browserId, owner);
  } catch {
    // The committed IndexedDB record alone suffices.
  }
  return owner;
}

async function anonymousOwner() {
  try {
    // Coordinate fallback allocation with tabs whose IndexedDB still works.
    return navigator.locks
      ? await navigator.locks.request(browserId, () => resolveOwner(true))
      : await resolveOwner(false);
  } catch (error) {
    if (error instanceof GenerationStorageError) throw error;
    throw new GenerationStorageError(
      'Enable browser storage to submit anonymous generation tasks.'
    );
  }
}

async function options() {
  const auth = getAuthSnapshot();
  const headers: Record<string, string> = {};
  if (!auth.accessToken || auth.accessToken === NO_AUTH)
    headers['X-Generation-Session'] = await anonymousOwner();
  return { _auth: auth, headers };
}

export function taskNotFound(error: unknown) {
  const response = (error as { response?: { status?: number; data?: { detail?: string } } })
    ?.response;
  return response?.status === 404 && response.data?.detail === 'Task not found';
}

// Only the focused tab needs live progress. A lone hidden tab keeps polling.
// Leases expire without a cleanup handler if the previous tab is suspended.
const tabId = Math.random().toString(36);
const cooldown = 'xinference.generation-cooldown';
let retryAt = 0;
export function canPoll(kind: 'list' | 'detail', interval: number, initial = false) {
  const now = Date.now();
  if (retryAt > now) return false;
  try {
    if (Number(localStorage.getItem(cooldown)) > now) return false;
    const key = 'xinference.generation-poll.' + kind;
    const [owner, until] = (localStorage.getItem(key) || '').split(':');
    if (owner !== tabId && Number(until) > now && (document.hidden || !document.hasFocus()))
      return initial;
    localStorage.setItem(key, tabId + ':' + (now + interval + 1500));
  } catch {
    /* Storage may be restricted. */
  }
  return true;
}

export function deferLimitedPoll(error: unknown) {
  const response = (error as { response?: { status?: number; headers?: Record<string, string> } })
    ?.response;
  if (response?.status !== 429) return;
  retryAt = Date.now() + Math.max(60, Number(response.headers?.['retry-after']) || 0) * 1000;
  try {
    localStorage.setItem(cooldown, String(retryAt));
  } catch {
    /* Keep the in-memory backoff. */
  }
}

export const generationApi = {
  list: async (cursor?: string, check?: string[]) => {
    const query = new URLSearchParams();
    if (cursor) query.set('cursor', cursor);
    if (check?.length) query.set('check', check.join(','));
    return request.get<{ items: GenerationTask[]; next_cursor?: string; missing?: string[] }>(
      query.size ? base + '?' + query : base,
      { ...(await options()), suppressGlobalError: true }
    );
  },
  create: async (input: {
    type: GenerationType;
    model_name: string;
    parameters: Record<string, unknown>;
    client_request_id: string;
  }) => request.post<GenerationTask>(base, input, await options()),
  detail: async (id: string) =>
    request.get<GenerationTask>(item(id), {
      ...(await options()),
      suppressGlobalError: true,
    }),
  url: async (artifact: GenerationArtifact, signal?: AbortSignal) =>
    request.get<Blob>(artifact.url, {
      ...(await options()),
      noTimeout: true,
      signal,
      responseType: 'blob',
    }),
  cancel: async (id: string) =>
    request.post<GenerationTask>(item(id) + '/cancel', {}, await options()),
  remove: async (id: string) => request.delete<void>(item(id), await options()),
};

export const generationReuseEvent = 'xinference:reuse-generation';
export type GenerationInput = Pick<GenerationTask, 'model_uid' | 'type' | 'parameters'> & {
  model_name?: string;
};

export function matchesGenerationModel(input: GenerationInput, uid: string, name: string) {
  // Direct inference traces can predate the model name snapshot.
  return input.model_uid === uid && (input.model_name === undefined || input.model_name === name);
}
// Only hold the selected form in memory until the destination mounts.
let pending: { input: GenerationInput; session?: string; expires: number } | undefined;
export function stageGeneration(input: GenerationInput): string {
  pending = { input, session: getAuthSnapshot().session, expires: Date.now() + 60000 };
  window.dispatchEvent(new Event(generationReuseEvent));
  return runningModelDetailHref(input.model_uid);
}
export function takeGeneration(uid: string) {
  if (!pending) return;
  if (pending.session !== getAuthSnapshot().session || Date.now() > pending.expires) {
    pending = undefined;
    return;
  }
  if (pending.input.model_uid !== uid) return;
  const { input } = pending;
  pending = undefined;
  return input;
}
export function restoreGenerationValues(
  type: GenerationType,
  parameters: Record<string, unknown> = {}
) {
  let kwargs = parameters.kwargs;
  if (typeof kwargs === 'string') {
    try {
      kwargs = JSON.parse(kwargs);
    } catch {
      kwargs = {};
    }
  }
  const extras = (
    typeof kwargs === 'object' && kwargs && !Array.isArray(kwargs) ? kwargs : {}
  ) as Record<string, unknown>;
  const values: Record<string, unknown> = {};
  for (const field of ['prompt', 'negative_prompt']) {
    if (typeof parameters[field] === 'string') values[field] = parameters[field];
  }
  if (type === 'text_to_image') {
    if (typeof parameters.n === 'number') values.n = parameters.n;
    const size = typeof parameters.size === 'string' && parameters.size.match(/^(\d+)[*xX](\d+)$/);
    if (size) {
      values.width = Number(size[1]);
      values.height = Number(size[2]);
    }
    if (typeof extras.sampler_name === 'string') values.sampler_name = extras.sampler_name;
  }
  if (typeof extras.use_lightning === 'boolean') values.use_lightning = extras.use_lightning;
  const numericKeys =
    type === 'text_to_image'
      ? ['padding_image_to_multiple', 'strength']
      : ['width', 'height', 'num_frames', 'fps'];
  for (const key of [...numericKeys, 'num_inference_steps', 'guidance_scale']) {
    if (typeof extras[key] === 'number') values[key] = extras[key];
    else if (type === 'text_to_video') values[key] = undefined;
  }
  if (typeof extras.seed === 'number' || typeof extras.seed === 'string') values.seed = extras.seed;
  if (type === 'text_to_image' && Array.isArray(extras.seed) && extras.seed.every(Number.isInteger))
    values.seed = extras.seed.join(',');
  return values;
}
