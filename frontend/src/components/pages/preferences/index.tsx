'use client';

import { useEffect, useRef, useState } from 'react';
import type { ReactNode } from 'react';
import { useTheme } from 'next-themes';
import {
  Loader2,
  Languages,
  Palette,
  Sun,
  Moon,
  Monitor,
  SlidersHorizontal,
  Boxes,
} from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { Form } from '@/components/ui/form';
import { FormField } from '@/components/ui/form-field';
import PageContainer from '@/components/ui/page-container';
import { Select } from '@/components/ui/select';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs';
import { Segmented } from '@/components/ui/segmented';
import { LANGUAGES } from '@/constants';
import { useGlobal } from '@/contexts/global-context';
import { useI18n } from '@/contexts/i18n-context';
import { useForm } from '@/hooks/use-form';
import type { Locale } from '@/types/common';

export default function Preferences() {
  const { clusterAuth } = useGlobal();
  const { t } = useI18n();
  return (
    <PageContainer
      title={t(clusterAuth?.auth ? 'preferences.accountSettings' : 'preferences.title')}
    >
      <PreferenceForm />
    </PageContainer>
  );
}

/** Account page overlays can supply an additional tab alongside local preferences. */
export function PreferenceTabs({
  children,
  extension,
}: {
  children: ReactNode;
  extension?: { key: string; label: string; content: ReactNode };
}) {
  const key = extension?.key;
  const { t } = useI18n();
  const [active, setActive] = useState('preferences');
  useEffect(() => {
    const sync = () => setActive(key && window.location.hash === '#' + key ? key : 'preferences');
    sync();
    window.addEventListener('hashchange', sync);
    window.addEventListener('popstate', sync);
    return () => {
      window.removeEventListener('hashchange', sync);
      window.removeEventListener('popstate', sync);
    };
  }, [key]);
  const tabs = [
    { key: 'preferences', label: t('preferences.title'), Icon: SlidersHorizontal },
    ...(extension ? [{ key: extension.key, label: extension.label, Icon: Boxes }] : []),
  ];
  return (
    <Tabs
      value={active}
      onValueChange={(value) => {
        setActive(value);
        window.history.replaceState(
          window.history.state,
          '',
          window.location.pathname + window.location.search + '#' + value
        );
      }}
      className="min-w-0 gap-6"
    >
      <div className="overflow-x-auto border-b">
        <TabsList
          aria-label={t('preferences.accountSettings')}
          className="h-auto w-max min-w-full justify-start gap-1 rounded-none bg-transparent p-0"
        >
          {tabs.map(({ key, label, Icon }) => (
            <TabsTrigger
              key={key}
              value={key}
              className="flex-none gap-2 rounded-none border-x-0 border-t-0 border-b-2 border-transparent px-4 py-3 text-muted-foreground shadow-none data-[state=active]:border-b-primary data-[state=active]:bg-transparent data-[state=active]:text-primary data-[state=active]:shadow-none"
            >
              <Icon className="size-4" aria-hidden="true" />
              {label}
            </TabsTrigger>
          ))}
        </TabsList>
      </div>
      <TabsContent value="preferences" className="min-w-0">
        {active === 'preferences' && children}
      </TabsContent>
      {extension && (
        <TabsContent value={extension.key} className="min-w-0 py-2">
          {active === extension.key && extension.content}
        </TabsContent>
      )}
    </Tabs>
  );
}

/** Account page overlays pass server preferences and control the async save lifecycle. */
export function PreferenceForm({
  initial,
  onSave,
  saving = false,
  disabled = false,
}: {
  initial?: { locale: Locale | null; theme: string | null };
  onSave?: (values: Record<string, unknown>) => void;
  saving?: boolean;
  disabled?: boolean;
}) {
  const { t, locale, setLocale } = useI18n();
  const { theme, setTheme } = useTheme();
  const text = (key: string) => t('preferences.' + key);
  const [form] = useForm();
  // Header controls can change while a draft is open. Sync only untouched fields.
  const liveLocale = initial?.locale || locale;
  const liveTheme = initial?.theme || theme || 'system';
  const dirty = useRef(new Set<string>());
  useEffect(() => {
    const next = { locale: liveLocale, theme: liveTheme };
    for (const field of ['locale', 'theme'] as const) {
      if (!dirty.current.has(field) && form.getFieldValue(field) !== next[field])
        form.setFieldValue(field, next[field]);
    }
  }, [form, liveLocale, liveTheme]);
  const submit = (values: Record<string, unknown>) => {
    if (onSave) return onSave(values);
    dirty.current.clear();
    if (values.locale !== locale) setLocale(values.locale as Locale);
    if (values.theme !== theme) setTheme(String(values.theme));
    toast.success(text('saved'));
  };
  return (
    <Form
      form={form}
      initialValues={{
        locale: liveLocale,
        theme: liveTheme,
      }}
      onUserChange={(name) => {
        const field = Array.isArray(name) ? name[0] : name;
        if (typeof field === 'string') dirty.current.add(field);
      }}
      onFinish={submit}
      className="w-full"
    >
      <div className="grid gap-5 py-3 sm:grid-cols-[minmax(0,1fr)_360px] 2xl:grid-cols-[minmax(0,1fr)_minmax(360px,40%)] sm:gap-10">
        <div className="flex items-start gap-3">
          <Languages className="mt-0.5 size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <div>
            <h2 className="text-sm font-medium">{text('language')}</h2>
            <p className="mt-1.5 text-sm leading-6 text-muted-foreground">{text('languageHint')}</p>
          </div>
        </div>
        <FormField name="locale" disabled={disabled} rules={[{ required: true }]}>
          <Select aria-label={text('language')} allowClear={false} options={[...LANGUAGES]} />
        </FormField>
      </div>
      <div className="grid gap-5 border-t py-7 sm:grid-cols-[minmax(0,1fr)_360px] 2xl:grid-cols-[minmax(0,1fr)_minmax(360px,40%)] sm:gap-10">
        <div className="flex items-start gap-3">
          <Palette className="mt-0.5 size-5 shrink-0 text-muted-foreground" aria-hidden="true" />
          <div>
            <h2 className="text-sm font-medium">{text('theme')}</h2>
            <p className="mt-1.5 max-w-xs text-sm leading-6 text-muted-foreground">
              {text('themeHint')}
            </p>
          </div>
        </div>
        <FormField name="theme" disabled={disabled} rules={[{ required: true }]}>
          <Segmented
            block
            className="grid grid-cols-3 gap-3 rounded-none bg-transparent p-0 [&>button]:rounded-xl [&>button]:border [&>button]:p-2.5 [&>button[data-state=checked]]:border-primary [&>button[data-state=checked]]:ring-1 [&>button[data-state=checked]]:ring-primary"
            options={[
              { value: 'light', Icon: Sun },
              { value: 'dark', Icon: Moon },
              { value: 'system', Icon: Monitor },
            ].map(({ value, Icon }) => ({
              value,
              label: (
                <span className="flex w-full flex-col gap-3">
                  <ThemePreview variant={value} />
                  <span className="flex items-center justify-center gap-1.5 text-xs font-medium">
                    <Icon className="size-3.5 shrink-0" aria-hidden="true" />
                    {text(value)}
                  </span>
                </span>
              ),
            }))}
          />
        </FormField>
      </div>
      <div className="flex justify-end border-t pt-5">
        <Button type="submit" disabled={disabled} className="min-w-24">
          {saving && <Loader2 className="size-4 animate-spin" />}
          {text('save')}
        </Button>
      </div>
    </Form>
  );
}

function ThemePreview({ variant }: { variant: string }) {
  const dark = variant === 'dark';
  return (
    <span
      aria-hidden="true"
      className="relative block h-16 w-full overflow-hidden rounded-md border border-black/10"
    >
      <span className="absolute inset-0 grid grid-cols-[22%_1fr]">
        <span
          className={
            dark
              ? 'border-r border-slate-700 bg-slate-900 p-1.5'
              : 'border-r border-slate-200 bg-slate-100 p-1.5'
          }
        >
          <span className="mb-2 block size-1.5 rounded-sm bg-blue-500" />
          <span className="mb-1 block h-1 rounded-sm bg-slate-400/40" />
          <span className="block h-1 rounded-sm bg-slate-400/40" />
        </span>
        <span className={dark ? 'bg-slate-950 p-2' : 'bg-white p-2'}>
          <span className="mb-2 block h-1 w-2/3 rounded-sm bg-slate-400/40" />
          <span
            className={
              dark
                ? 'mb-1 block h-3 rounded-sm bg-slate-800'
                : 'mb-1 block h-3 rounded-sm bg-slate-100'
            }
          />
          <span
            className={
              dark ? 'block h-3 rounded-sm bg-slate-800' : 'block h-3 rounded-sm bg-slate-100'
            }
          />
        </span>
      </span>
      {variant === 'system' && (
        <span className="absolute inset-y-0 right-0 flex w-1/2 flex-col gap-1 border-l border-slate-500/30 bg-slate-950 p-2">
          <span className="mb-1 h-1 w-2/3 rounded-sm bg-slate-500" />
          <span className="h-3 rounded-sm bg-slate-800" />
          <span className="h-3 rounded-sm bg-slate-800" />
        </span>
      )}
    </span>
  );
}
