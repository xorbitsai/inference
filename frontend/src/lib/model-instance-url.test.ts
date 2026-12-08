import assert from 'node:assert/strict';
import { it } from 'node:test';
import { modelInstanceUrl, runningModelDetailHref } from './model-instance-url';

it('encodes model instance URLs and preserves additional query parameters', () => {
  assert.equal(modelInstanceUrl('qwen3.5', '/replicas'), '/v1/models/qwen3.5/replicas');
  assert.equal(
    modelInstanceUrl('qwen3.5#1', '', 'launch_id=one'),
    '/v1/models/qwen3.5%231?launch_id=one'
  );
  assert.equal(
    modelInstanceUrl('team/qwen3.5#1', '/replicas', 'launch_id=one'),
    '/v1/model-instances/replicas?model_uid=team%2Fqwen3.5%231&launch_id=one'
  );
});

it('uses the static shell for namespaced model details', () => {
  assert.equal(runningModelDetailHref('qwen3.5#1'), '/running-model/qwen3.5%231');
  assert.equal(
    runningModelDetailHref('team/qwen3.5'),
    '/running-model/__shell__?model_uid=team%2Fqwen3.5'
  );
});
