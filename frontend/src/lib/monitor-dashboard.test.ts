import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveMonitorDashboard } from './monitor-dashboard';

const uid = 'xinference-gpu-resources';
const config = {
  grafana_bundled: true,
  grafana_dashboard_locales: {
    [uid]: { en: uid, zh: `${uid}-zh-CN`, ja: `${uid}-ja`, ko: `${uid}-ko` },
  },
};

test('the dashboard and Grafana controls follow the Web UI locale together', () => {
  for (const [locale, suffix, lang] of [
    ['en', '', 'en-US'],
    ['zh', '-zh-CN', 'zh-Hans'],
    ['ja', '-ja', 'ja-JP'],
    ['ko', '-ko', 'ko-KR'],
    ['zh-TW', '', 'en-US'],
  ] as const) {
    assert.deepEqual(resolveMonitorDashboard(config, uid, locale), { uid: uid + suffix, lang });
  }
});

test('external, custom and older dashboards keep their original URL', () => {
  const external = { ...config, grafana_bundled: false };
  assert.deepEqual(resolveMonitorDashboard(external, uid, 'ja'), { uid });
  assert.deepEqual(resolveMonitorDashboard(config, 'custom', 'zh'), { uid: 'custom' });
  assert.deepEqual(resolveMonitorDashboard({ grafana_bundled: true }, uid, 'ko'), { uid });
});
