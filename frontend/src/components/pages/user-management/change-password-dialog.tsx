'use client';

import { ReactNode, useCallback, useEffect, useRef, useState } from 'react';
import { toast } from 'sonner';

import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from '@/components/ui/dialog';
import { Form } from '@/components/ui/form';
import { FormField } from '@/components/ui/form-field';
import { Input } from '@/components/ui/input';
import { useI18n } from '@/contexts/i18n-context';
import { useForm } from '@/hooks/use-form';
import request from '@/lib/request';
import { getAuthSnapshot, type AuthSnapshot } from '@/lib/auth-storage';
import { decodeJwtPayload } from '@/lib/utils';
import type { UserItem } from '@/types/services';

interface FormOwner {
  auth: AuthSnapshot;
  actorId: number;
  targetId: number;
}

interface ChangePasswordDialogProps {
  trigger: ReactNode;
  userDetail: UserItem;
  onSuccess?: () => void | Promise<void>;
}

export function ChangePasswordDialog({
  trigger,
  userDetail,
  onSuccess,
}: ChangePasswordDialogProps) {
  const { t } = useI18n();
  const [open, setOpen] = useState(false);
  const [loadingOwner, setLoadingOwner] = useState<FormOwner | null>(null);
  const ownerRef = useRef<FormOwner | null>(null);
  const [form] = useForm();
  const ownsSession = useCallback((owner: FormOwner) => {
    const current = getAuthSnapshot();
    return (
      current.session === owner.auth.session &&
      Number(decodeJwtPayload(current.accessToken)?.user_id) === owner.actorId
    );
  }, []);
  const dismiss = useCallback(
    (owner: FormOwner) => {
      if (ownerRef.current !== owner) return;
      ownerRef.current = null;
      setOpen(false);
      setLoadingOwner((current) => (current === owner ? null : current));
      form.resetFields();
    },
    [form]
  );
  const handleOpenChange = (nextOpen: boolean) => {
    if (!nextOpen) {
      if (ownerRef.current) dismiss(ownerRef.current);
      return;
    }
    const auth = getAuthSnapshot();
    const actorId = Number(decodeJwtPayload(auth.accessToken)?.user_id);
    if (!Number.isSafeInteger(actorId) || actorId <= 0) return;
    ownerRef.current = { auth, actorId, targetId: userDetail.id };
    setLoadingOwner(null);
    form.resetFields();
    setOpen(true);
  };
  useEffect(() => {
    const owner = ownerRef.current;
    if (!open || !owner) return;
    const reconcile = () => {
      if (owner.targetId !== userDetail.id || !ownsSession(owner)) dismiss(owner);
    };
    const reconcileVisible = () => {
      if (document.visibilityState === 'visible') reconcile();
    };
    reconcile();
    window.addEventListener('focus', reconcile);
    window.addEventListener('storage', reconcile);
    window.addEventListener('xinference-auth-change', reconcile);
    document.addEventListener('visibilitychange', reconcileVisible);
    return () => {
      window.removeEventListener('focus', reconcile);
      window.removeEventListener('storage', reconcile);
      window.removeEventListener('xinference-auth-change', reconcile);
      document.removeEventListener('visibilitychange', reconcileVisible);
    };
  }, [open, userDetail.id, dismiss, ownsSession]);
  useEffect(
    () => () => {
      ownerRef.current = null;
    },
    []
  );

  const handleChangePassword = async (values: Record<string, unknown>) => {
    const owner = ownerRef.current;
    if (!owner) return;
    if (owner.targetId !== userDetail.id || !ownsSession(owner)) {
      dismiss(owner);
      return;
    }
    setLoadingOwner(owner);
    try {
      await request.put(
        '/v1/admin/users/' + owner.targetId + '/password',
        {
          new_password: values.new_password,
        },
        { _auth: owner.auth, expectedUserId: owner.actorId }
      );
      if (ownerRef.current !== owner || !ownsSession(owner)) {
        dismiss(owner);
        return;
      }
      toast.success(t('userManagement.passwordChanged'));
      dismiss(owner);
      await onSuccess?.();
    } catch {
      if (!ownsSession(owner)) dismiss(owner);
      // handled by interceptor
    } finally {
      setLoadingOwner((current) => (current === owner ? null : current));
    }
  };

  return (
    <Dialog open={open} onOpenChange={handleOpenChange}>
      <DialogTrigger asChild>{trigger}</DialogTrigger>
      <DialogContent className="sm:max-w-sm">
        <DialogHeader>
          <DialogTitle>
            {t('userManagement.changePasswordTitle', { username: userDetail.username })}
          </DialogTitle>
        </DialogHeader>
        <Form form={form} onFinish={handleChangePassword}>
          <FormField
            name="new_password"
            label={t('userManagement.newPassword')}
            placeholder={t('userManagement.passwordPlaceholder')}
            rules={[{ required: true, message: t('userManagement.passwordRequired') }]}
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
            <Button variant="outline" type="button" onClick={() => handleOpenChange(false)}>
              {t('common.cancel')}
            </Button>
            <Button
              type="submit"
              loading={loadingOwner !== null && loadingOwner === ownerRef.current}
            >
              {t('common.confirm')}
            </Button>
          </DialogFooter>
        </Form>
      </DialogContent>
    </Dialog>
  );
}
