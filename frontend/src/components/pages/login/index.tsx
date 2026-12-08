'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import Image from 'next/image';
import { useRouter } from 'next/navigation';
import { toast } from 'sonner';
import { Input } from '@/components/ui/input';
import { Button } from '@/components/ui/button';
import { FormField } from '@/components/ui/form-field';
import { Form } from '@/components/ui/form';
import { useForm } from '@/hooks/use-form';
import request from '@/lib/request';
import { decodeJwtPayload, getApiUrl } from '@/lib/utils';
import {
  getAuthSnapshot,
  isPasswordChangeRequired,
  isAuthStorageEvent,
  removeAuthTokens,
  setAuthTokens,
} from '@/lib/auth-storage';
import { withAuthMutation } from '@/lib/auth-refresh-lock';
import { getBrandingFromEnv } from '@/lib/branding';
import { useI18n } from '@/contexts/i18n-context';
import { useGlobal } from '@/contexts/global-context';
import { SETUP_COMPLETE_FLAG } from '@/constants';
import { ChangePasswordDialog } from './change-password-dialog';

interface TokenResponse {
  access_token?: string;
  refresh_token?: string;
  token_type?: string;
  must_change_password?: boolean;
}

export default function LoginPage() {
  const router = useRouter();
  const [form] = useForm();
  const { fetchGlobalAfterAuth } = useGlobal();

  const { t } = useI18n();
  const branding = getBrandingFromEnv();

  const [loading, setLoading] = useState(false);
  const [changePasswordOpen, setChangePasswordOpen] = useState(false);
  const [changePasswordUserId, setChangePasswordUserId] = useState<number | null>(null);

  const [changePasswordSession, setChangePasswordSession] = useState<string>();
  const dismissedPasswordSession = useRef<string | undefined>(undefined);
  const resumePasswordChange = useCallback(() => {
    const auth = getAuthSnapshot();
    const recovery = new URLSearchParams(
      typeof window === 'undefined' ? '' : window.location.search
    );
    if (
      !isPasswordChangeRequired(auth) ||
      dismissedPasswordSession.current === auth.session ||
      (recovery.has('reauthenticate') && recovery.get('reauthenticate') === (auth.session ?? ''))
    )
      return;
    const userId = Number(decodeJwtPayload(auth.accessToken)?.user_id);
    if (!Number.isSafeInteger(userId) || userId <= 0) return;
    setChangePasswordSession(auth.session);
    setChangePasswordUserId(userId);
    setChangePasswordOpen(true);
  }, []);
  useEffect(() => {
    let active = true;
    const shared = (event: StorageEvent) => {
      if (isAuthStorageEvent(event))
        void withAuthMutation(() => {
          if (active) resumePasswordChange();
        }).catch(() => {
          if (active) resumePasswordChange();
        });
    };
    const visible = () => {
      if (document.visibilityState === 'visible') resumePasswordChange();
    };
    resumePasswordChange();
    window.addEventListener('storage', shared);
    window.addEventListener('xinference-auth-change', resumePasswordChange);
    window.addEventListener('focus', resumePasswordChange);
    document.addEventListener('visibilitychange', visible);
    return () => {
      active = false;
      window.removeEventListener('storage', shared);
      window.removeEventListener('xinference-auth-change', resumePasswordChange);
      window.removeEventListener('focus', resumePasswordChange);
      document.removeEventListener('visibilitychange', visible);
    };
  }, [resumePasswordChange]);

  const [oidcEnabled, setOidcEnabled] = useState(false);
  const [authAdvanced, setAuthAdvanced] = useState(false);

  useEffect(() => {
    request
      .get('/v1/cluster/ui_config')
      .then((config: any) => {
        setOidcEnabled(config?.oidc_enabled ?? false);
        setAuthAdvanced(config?.auth_advanced ?? false);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    // Setup (components/pages/setup) sets this right before navigating here,
    // since a full page transition can't carry router state directly.
    if (sessionStorage.getItem(SETUP_COMPLETE_FLAG) === '1') {
      sessionStorage.removeItem(SETUP_COMPLETE_FLAG);
      toast.success(t('setup.createSuccess'));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const goHomeAfterAuth = () => {
    fetchGlobalAfterAuth();
    setTimeout(() => router.push('/'), 0);
  };

  const onSubmit = async (values: Record<string, unknown>) => {
    setLoading(true);
    try {
      const res = await request.post<TokenResponse>('/token', values);
      if (res?.access_token) {
        const userId = Number(decodeJwtPayload(res.access_token)?.user_id);
        if (res.must_change_password && (!Number.isSafeInteger(userId) || userId <= 0)) {
          toast.error(t('login.changePasswordUserMissing'));
          return;
        }
        try {
          await setAuthTokens(res.access_token, res.refresh_token, res.must_change_password);
        } catch (error) {
          toast.error(
            t('login.login') + ': ' + (error instanceof Error ? error.message : String(error))
          );
          return;
        }
        toast.success(t('common.loginSuccess'));

        if (res.must_change_password) {
          resumePasswordChange();
          return;
        }
        goHomeAfterAuth();
      }
    } catch {
      // HTTP failures are reported by the request interceptor.
    } finally {
      setLoading(false);
    }
  };

  const handlePasswordChanged = async (session: string | undefined) => {
    try {
      await removeAuthTokens({ session }, 'session');
    } catch (error) {
      if (getAuthSnapshot().session === session)
        router.replace('/login?reauthenticate=' + encodeURIComponent(session ?? ''));
      throw error;
    }
  };
  const closePasswordDialog = (session = changePasswordSession) => {
    dismissedPasswordSession.current = session;
    const auth = getAuthSnapshot();
    if (auth.session !== session && isPasswordChangeRequired(auth)) {
      resumePasswordChange();
      return;
    }
    setChangePasswordOpen(false);
    setChangePasswordUserId(null);
    form.resetFields();
  };

  return (
    <div className="min-h-screen grid lg:grid-cols-2 bg-background">
      {/* Left brand section */}
      <div className="hidden lg:flex flex-col justify-between p-12 bg-gradient-to-br from-blue-600 via-blue-700 to-indigo-800 text-white relative overflow-hidden">
        <div className="absolute -top-24 -right-24 w-96 h-96 rounded-full bg-white/10 blur-3xl" />
        <div className="absolute -bottom-32 -left-16 w-96 h-96 rounded-full bg-indigo-400/20 blur-3xl" />
        <div className="relative flex items-center gap-3">
          <span className="flex h-10 w-10 items-center justify-center rounded-lg bg-white/95 shadow-sm ring-1 ring-white/40">
            <Image
              src={branding.logoPath}
              width={28}
              height={28}
              alt={branding.logoAlt}
              className="h-7 w-7"
            />
          </span>
          <span className="text-2xl font-semibold tracking-tight">Xinference</span>
        </div>

        <div className="relative space-y-4">
          <h1 className="text-4xl font-bold leading-tight">{t('login.welcome')}</h1>
          <p className="text-blue-100/90 text-lg">{t('login.welcomeDesc')}</p>
        </div>

        <p className="relative text-sm text-blue-100/70">
          © {new Date().getFullYear()} Xinference. All rights reserved.
        </p>
      </div>

      {/* Right form panel */}
      <div className="flex items-center justify-center p-6 sm:p-12">
        <div className="w-full max-w-md space-y-8">
          <h2 className="text-3xl font-bold text-primary">{t('login.login')}</h2>
          <Form onFinish={onSubmit} form={form}>
            <FormField name="username" label={t('login.username')} rules={[{ required: true }]}>
              <Input />
            </FormField>
            <FormField name="password" label={t('login.password')} rules={[{ required: true }]}>
              <Input type="password" />
            </FormField>
            <Button block className="!mt-5" type="submit" loading={loading}>
              {t('login.login')}
            </Button>
          </Form>

          {authAdvanced && oidcEnabled && (
            <>
              <div className="relative my-6">
                <div className="absolute inset-0 flex items-center">
                  <span className="w-full border-t border-border" />
                </div>
                <div className="relative flex justify-center text-xs uppercase">
                  <span className="bg-background px-2 text-muted-foreground">{t('login.or')}</span>
                </div>
              </div>
              <Button
                block
                variant="outline"
                type="button"
                onClick={() => {
                  window.location.href = getApiUrl() + '/api/oidc/authorize';
                }}
              >
                {t('login.ssoLogin')}
              </Button>
            </>
          )}
        </div>
      </div>

      <ChangePasswordDialog
        key={changePasswordSession ?? 'login'}
        open={changePasswordOpen}
        userId={changePasswordUserId}
        onChanged={handlePasswordChanged}
        onCancel={closePasswordDialog}
      />
    </div>
  );
}
