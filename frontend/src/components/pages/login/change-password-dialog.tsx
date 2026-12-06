'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import { toast } from 'sonner';
import { isAxiosError, isCancel } from 'axios';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Form } from '@/components/ui/form';
import { FormField } from '@/components/ui/form-field';
import { Input } from '@/components/ui/input';
import { useI18n } from '@/contexts/i18n-context';
import { useForm } from '@/hooks/use-form';
import request from '@/lib/request';
import { getAuthSnapshot } from '@/lib/auth-storage';
import { decodeJwtPayload, getApiUrl } from '@/lib/utils';

interface DialogOwner {
  session?: string;
  userId: number | null;
}

interface ChangePasswordDialogProps {
  open: boolean;
  userId: number | null;
  onChanged: (session: string | undefined) => void | Promise<void>;
  forced?: boolean;
  onCancel?: (session: string | undefined) => void;
}

export function ChangePasswordDialog({
  open,
  userId,
  onChanged,
  forced = true,
  onCancel,
}: ChangePasswordDialogProps) {
  const { t } = useI18n();
  const [form] = useForm();
  const [loadingOwner, setLoadingOwner] = useState<DialogOwner | null>(null);
  const [passwordMinLength, setPasswordMinLength] = useState(8);

  const ownerRef = useRef<DialogOwner | null>(null);
  const loading = loadingOwner !== null && loadingOwner === ownerRef.current;
  const onCancelRef = useRef(onCancel);
  onCancelRef.current = onCancel;
  const ownsSession = useCallback((owner: DialogOwner) => {
    const auth = getAuthSnapshot();
    return (
      Boolean(auth.accessToken) &&
      auth.session === owner.session &&
      Number(decodeJwtPayload(auth.accessToken)?.user_id) === owner.userId
    );
  }, []);
  const dismiss = useCallback(
    (owner: DialogOwner) => {
      // An old response must not close or reset a newly opened form.
      if (ownerRef.current !== owner) return;
      ownerRef.current = null;
      setLoadingOwner((current) => (current === owner ? null : current));
      form.resetFields();
      onCancelRef.current?.(owner.session);
    },
    [form]
  );
  useEffect(() => {
    if (!open) {
      ownerRef.current = null;
      setLoadingOwner(null);
      return;
    }
    const owner = (ownerRef.current ??= { session: getAuthSnapshot().session, userId });
    setLoadingOwner((current) => (current === owner ? current : null));
    const reconcile = () => {
      if (owner.userId !== userId || !ownsSession(owner)) dismiss(owner);
    };
    const reconcileVisible = () => {
      if (document.visibilityState === 'visible') reconcile();
    };
    reconcile();
    window.addEventListener('focus', reconcile);
    window.addEventListener('xinference-auth-change', reconcile);
    window.addEventListener('storage', reconcile);
    document.addEventListener('visibilitychange', reconcileVisible);
    return () => {
      if (ownerRef.current === owner) ownerRef.current = null;
      window.removeEventListener('focus', reconcile);
      window.removeEventListener('xinference-auth-change', reconcile);
      window.removeEventListener('storage', reconcile);
      document.removeEventListener('visibilitychange', reconcileVisible);
    };
  }, [open, userId, ownsSession, dismiss]);

  useEffect(() => {
    if (open) {
      form.resetFields();
    }
  }, [form, open, userId]);

  useEffect(() => {
    if (!open) return;
    let cancelled = false;
    fetch(getApiUrl() + '/v1/admin/setup/status')
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (!cancelled && typeof data?.password_min_length === 'number') {
          setPasswordMinLength(data.password_min_length);
        }
      })
      .catch(() => {
        // Keep the default; the backend still enforces the configured minimum.
      });
    return () => {
      cancelled = true;
    };
  }, [open]);

  const handleChangePassword = async (values: Record<string, unknown>) => {
    const owner = ownerRef.current;
    if (userId == null || !owner) return;
    if (owner.userId !== userId || !ownsSession(owner)) {
      dismiss(owner);
      return;
    }

    setLoadingOwner(owner);
    try {
      await request.put(
        `/v1/admin/users/${userId}/password`,
        {
          new_password: values.new_password,
          current_password: values.current_password,
        },
        { suppressGlobalError: true, expectedUserId: userId, _auth: { session: owner.session } }
      );
      if (!ownsSession(owner)) {
        dismiss(owner);
        return;
      }
      toast.success(t('userManagement.passwordChanged'));
      try {
        await onChanged(owner.session);
      } catch {
        // The server already changed the password. Keep conditional cleanup
        // fail-closed and return to sign-in instead of submitting it again.
      }
      dismiss(owner);
    } catch (error) {
      if (!ownsSession(owner)) {
        dismiss(owner);
        return;
      }
      if (isCancel(error)) return;
      const detail = isAxiosError(error) ? error.response?.data?.detail : undefined;
      toast.error(typeof detail === 'string' ? detail : String(error));
    } finally {
      setLoadingOwner((current) => (current === owner ? null : current));
    }
  };
  return (
    <Dialog
      open={open}
      onOpenChange={(value) => {
        if (!value && !forced && ownerRef.current) dismiss(ownerRef.current);
      }}
    >
      <DialogContent
        {...(forced ? {} : { 'aria-describedby': undefined })}
        className="!w-lg"
        showCloseButton={!forced}
        maskClosable={!forced}
        onEscapeKeyDown={(event) => {
          if (forced) event.preventDefault();
        }}
      >
        <DialogHeader>
          <DialogTitle>{t('userManagement.changePassword')}</DialogTitle>
          {forced && <DialogDescription>{t('login.mustChangePasswordDesc')}</DialogDescription>}
        </DialogHeader>
        <Form form={form} onFinish={handleChangePassword}>
          {!forced && (
            <FormField
              name="current_password"
              label={t('login.currentPassword')}
              rules={[{ required: true }]}
            >
              <Input type="password" autoComplete="current-password" />
            </FormField>
          )}
          <FormField
            name="new_password"
            label={t('userManagement.newPassword')}
            placeholder={t('userManagement.passwordPlaceholder')}
            rules={[
              { required: true, message: t('userManagement.passwordRequired') },
              {
                validator: (val: unknown) =>
                  typeof val === 'string' && val.length >= passwordMinLength,
                message: t('setup.passwordTooShort', { min: passwordMinLength }),
              },
            ]}
          >
            <Input type="password" />
          </FormField>

          <FormField
            name="confirm_password"
            label={t('userManagement.confirmPassword')}
            placeholder={t('userManagement.confirmPasswordPlaceholder')}
            rules={[
              { required: true, message: t('userManagement.passwordRequired') },
              {
                validator: (val: unknown) => val === form.getFieldValue('new_password'),
                message: t('userManagement.passwordMismatch'),
              },
            ]}
          >
            <Input type="password" />
          </FormField>

          <DialogFooter>
            <Button block type="submit" className="!mt-2" loading={loading}>
              {t('userManagement.changePassword')}
            </Button>
          </DialogFooter>
        </Form>
      </DialogContent>
    </Dialog>
  );
}
