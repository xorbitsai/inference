import { ModelType, XINFERENCE_MODEL_API_URL } from '@/constants';

// Match registered models explicitly: other releases in the same family may
// have different weights or capabilities from the hosted model.
const hostedModels = new Map([
  // The hosted 1017 checkpoint uses an undated public API alias.
  ['deepseek-v4.1-flash-1017', { id: 'deepseek-v4.1-flash', name: 'DeepSeek V4.1 Flash 1017' }],
  ['glm-5.3', { id: 'glm-5.3', name: 'GLM-5.3' }],
]);

export function getCloudModelApi(modelType: string, modelName?: string) {
  if (modelType !== ModelType.LLM || !modelName) return undefined;
  const model = hostedModels.get(modelName.toLowerCase());
  if (!model) return undefined;
  const url = new URL(XINFERENCE_MODEL_API_URL);
  url.searchParams.set('model', model.id);
  return { name: model.name, href: url.toString() };
}
