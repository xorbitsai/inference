import type { Locale } from '@/types/common';
import type { ClusterUIConfig } from '@/types/services';

// Grafana's own controls use different language tags from the dashboard files.
const GRAFANA_LANGUAGES: Partial<Record<Locale, string>> = {
  en: 'en-US',
  zh: 'zh-Hans',
  ja: 'ja-JP',
  ko: 'ko-KR',
};

export function resolveMonitorDashboard(
  config: Pick<ClusterUIConfig, 'grafana_bundled' | 'grafana_dashboard_locales'>,
  baseUid: string,
  locale: Locale
) {
  const translations = config.grafana_bundled && config.grafana_dashboard_locales?.[baseUid];
  if (!translations) return { uid: baseUid };

  const language = translations[locale] ? locale : 'en';
  return { uid: translations[language] ?? baseUid, lang: GRAFANA_LANGUAGES[language] };
}
