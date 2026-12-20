import { runningModelDetailHref } from '@/lib/model-instance-url';
import request from '@/lib/request';
import { getAuthSnapshot } from '@/lib/auth-storage';

export type GenerationType = 'text_to_image' | 'text_to_video';
export type GenerationArtifact = { id: string; mime_type: string; url: string };
export interface GenerationTask {
  task_id: string;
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

export const generationApi = {
  headers(): Record<string, string> {
    let session = localStorage.getItem(browserId);
    if (!session) {
      session = generationId();
      localStorage.setItem(browserId, session);
    }
    return { 'X-Generation-Session': session };
  },
  list: (cursor?: string) =>
    request.get<{ items: GenerationTask[]; next_cursor?: string }>(
      cursor ? base + '?cursor=' + encodeURIComponent(cursor) : base,
      {
        headers: generationApi.headers(),
        suppressGlobalError: true,
      }
    ),
  create: (input: {
    type: GenerationType;
    model_name: string;
    parameters: Record<string, unknown>;
    client_request_id: string;
  }) => request.post<GenerationTask>(base, input, { headers: generationApi.headers() }),
  detail: (id: string, quiet = false) =>
    request.get<GenerationTask>(item(id), {
      headers: generationApi.headers(),
      suppressGlobalError: quiet,
    }),
  url: (artifact: GenerationArtifact, signal?: AbortSignal) =>
    request.get<Blob>(artifact.url, {
      noTimeout: true,
      signal,
      headers: generationApi.headers(),
      responseType: 'blob',
    }),
  cancel: (id: string) =>
    request.post<GenerationTask>(item(id) + '/cancel', {}, { headers: generationApi.headers() }),
  remove: (id: string) => request.delete<void>(item(id), { headers: generationApi.headers() }),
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
  }
  if (typeof extras.seed === 'number' || typeof extras.seed === 'string') values.seed = extras.seed;
  if (type === 'text_to_image' && Array.isArray(extras.seed) && extras.seed.every(Number.isInteger))
    values.seed = extras.seed.join(',');
  return values;
}
