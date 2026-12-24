import { ModelType, XINFERENCE_MODEL_API_URL } from '@/constants';

// Match registered models explicitly: other releases in the same family may
// have different weights or capabilities from the hosted model.
const hostedModels = new Map([
  // The hosted DeepSeek checkpoint uses an undated public API alias.
  [
    'deepseek-v4.1-flash-1214',
    { type: ModelType.LLM, id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash 1214' },
  ],
  ['glm-5.3', { type: ModelType.LLM, id: 'glm-5.3', name: 'GLM-5.3' }],
  [
    'qwen3-embedding-0.6b',
    { type: ModelType.Embedding, id: 'qwen3-embedding-0.6b', name: 'Qwen3-Embedding-0.6B' },
  ],
  [
    'qwen3-embedding-8b',
    { type: ModelType.Embedding, id: 'qwen3-embedding-8b', name: 'Qwen3-Embedding-8B' },
  ],
  ['deepdoc', { type: ModelType.Image, id: 'deepdoc', name: 'DeepDoc' }],
  ['minimax-h3', { type: ModelType.Video, id: 'minimax-h3', name: 'MiniMax-H3' }],
  ['d3-flash', { type: ModelType.Decision, id: 'd3-flash', name: 'D3 Flash' }],
]);

export function getCloudModelApi(modelType: string, modelName?: string) {
  if (!modelName) return undefined;
  const model = hostedModels.get(modelName.toLowerCase());
  if (!model || model.type !== modelType) return undefined;
  const url = new URL(XINFERENCE_MODEL_API_URL);
  url.searchParams.set('model', model.id);
  return { name: model.name, href: url.toString() };
}
