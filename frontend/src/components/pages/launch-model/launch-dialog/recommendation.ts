import type { FormValues } from '@/types/form';
import type { ModelEngine } from '@/types/services';
import { buildEngineIndex, GPU_IDX_PATTERN, toOptionValue, transformFormToFetch } from '../utils';

export interface RecommendationResponse {
  status: 'recommended' | 'no_recommendation';
  config: null | {
    model_engine: string;
    model_format?: string;
    model_size_in_billions?: string | number;
    quantization?: string;
    worker_ip: string | null;
    enable_virtual_env: boolean;
    context_length?: number;
    max_model_len?: number;
    n_ctx?: number;
    n_parallel?: number;
  };
  reasons: { code: string; message: string }[];
  warnings: { code: string; message: string }[];
}

export function recommendationUnavailable(values: FormValues) {
  const workers = Array.isArray(values.worker_ip)
    ? values.worker_ip
    : String(values.worker_ip || '')
        .split(',')
        .filter(Boolean);
  return Boolean(
    values.model_path ||
    values.kwargs?.some(
      (entry: { key?: string; value?: unknown }) =>
        Boolean(entry?.key?.trim()) &&
        !(
          toOptionValue(values.model_engine).toLowerCase() === 'llama.cpp' &&
          entry.key === 'n_parallel' &&
          Number(entry.value) === 1
        )
    ) ||
    values.replica_placement_mode === 'custom' ||
    values.replica_config?.length ||
    Number(values.replica || 1) !== 1 ||
    Number(values.n_worker || 1) !== 1 ||
    workers.length > 1
  );
}

export function recommendationRequest(modelName: string, values: FormValues, modelType = 'LLM') {
  if (recommendationUnavailable(values)) throw new Error('unsupported');
  if (
    values.gpu_idx !== undefined &&
    values.gpu_idx !== '' &&
    !GPU_IDX_PATTERN.test(String(values.gpu_idx))
  )
    throw new Error('gpu_idx');
  // Only convert the supported constraints: kwargs must not override these fields.
  const selected = Object.fromEntries(
    [
      'model_size_in_billions',
      'context_length',
      'worker_ip',
      'enable_virtual_env',
      'n_gpu',
      'gpu_idx',
    ]
      .filter(
        (key) =>
          (!['model_size_in_billions', 'context_length'].includes(key) || modelType === 'LLM') &&
          values[key] !== undefined &&
          values[key] !== ''
      )
      .map((key) => [key, values[key]])
  );
  if (selected.n_gpu === 0 || selected.n_gpu === '0') throw new Error('n_gpu');
  if (
    selected.context_length !== undefined &&
    (!Number.isSafeInteger(selected.context_length) || selected.context_length <= 0)
  )
    throw new Error('context_length');
  return {
    model_name: modelName,
    model_type: modelType,
    constraints: transformFormToFetch(selected),
  };
}

export function recommendationPatch(
  response: RecommendationResponse,
  values: FormValues,
  engines: ModelEngine,
  modelType = 'LLM',
  audioQuantizations: string[] = []
) {
  const config = response.config;
  if (response.status !== 'recommended' || !config) return null;
  const size = config.model_format
    ? buildEngineIndex(engines)
        .get(config.model_engine)
        ?.get(config.model_format)
        ?.sizes.get(String(config.model_size_in_billions))
    : undefined;
  if (modelType === 'LLM') {
    if (!config.quantization || !size?.quantizations.has(config.quantization))
      throw new Error('invalid recommendation');
  } else {
    const params = engines[config.model_engine];
    if (
      !Array.isArray(params) ||
      !params.some(
        (param) =>
          (param.model_format || undefined) === config.model_format &&
          (modelType === 'audio' || param.quantization === config.quantization)
      )
    )
      throw new Error('invalid recommendation');
    if (
      modelType === 'audio' &&
      config.quantization !== undefined &&
      !audioQuantizations.includes(config.quantization) &&
      !params.some((param) => param.quantization === config.quantization)
    )
      throw new Error('invalid audio quantization');
    if (config.model_size_in_billions !== undefined) throw new Error('unexpected model size');
  }
  const constraints = recommendationRequest('', values, modelType).constraints;
  if (
    typeof config.enable_virtual_env !== 'boolean' ||
    (typeof constraints.enable_virtual_env === 'boolean' &&
      constraints.enable_virtual_env !== config.enable_virtual_env)
  ) {
    throw new Error('environment constraint mismatch');
  }
  if (
    constraints.model_size_in_billions != null &&
    String(constraints.model_size_in_billions) !== String(config.model_size_in_billions)
  ) {
    throw new Error('size constraint mismatch');
  }
  const context =
    config.context_length ??
    config.max_model_len ??
    (config.n_ctx ? config.n_ctx / (config.n_parallel || 1) : undefined);
  if (context !== undefined && (!Number.isSafeInteger(context) || context <= 0))
    throw new Error('invalid context length');
  if (constraints.context_length != null && context !== constraints.context_length)
    throw new Error('context constraint mismatch');
  const slots = config.model_engine.toLowerCase() === 'llama.cpp' ? config.n_parallel : undefined;
  if (slots !== undefined && (!Number.isSafeInteger(slots) || slots <= 0))
    throw new Error('invalid parallel slots');
  return {
    model_engine: config.model_engine,
    model_format: config.model_format,
    // Use the catalog's value type so linked selects retain the selection.
    ...(modelType === 'LLM' ? { model_size_in_billions: size!.value } : {}),
    quantization: config.quantization,
    ...(modelType === 'LLM' && context !== undefined ? { context_length: context } : {}),
    ...(slots !== undefined
      ? { kwargs: [{ key: 'n_parallel', value: slots }] }
      : values.kwargs?.some((entry: { key?: string }) => entry.key === 'n_parallel')
        ? { kwargs: [] }
        : {}),
    ...(config.worker_ip ? { worker_ip: [config.worker_ip] } : {}),
    ...(typeof values.enable_virtual_env !== 'boolean'
      ? { enable_virtual_env: config.enable_virtual_env }
      : {}),
  };
}

export function recommendationWarningKeys(response: RecommendationResponse) {
  const codes = new Set([...response.reasons, ...response.warnings].map((item) => item.code));
  const keys: string[] = [];
  if (codes.has('strata_memory_fit')) keys.push('launchModel.recommendStrataMemory');
  else if (codes.has('memory_not_verified')) keys.push('launchModel.recommendMemory');
  if (codes.has('strata_prepare_on_launch')) keys.push('launchModel.recommendStrataSetup');
  if (codes.has('virtual_env_candidate') || codes.has('virtual_env_not_verified'))
    keys.push('launchModel.recommendSetup');
  return keys;
}
