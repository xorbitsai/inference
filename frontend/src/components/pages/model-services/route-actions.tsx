import { useState } from 'react';
import dynamic from 'next/dynamic';
import { Ellipsis, Eye, Pencil, Power, PowerOff, ShieldCheck, Trash2 } from 'lucide-react';
import { toast } from 'sonner';
import { Button } from '@/components/ui/button';
import { ConfirmDialog } from '@/components/ui/confirm-dialog';
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from '@/components/ui/dropdown-menu';
import { useI18n } from '@/contexts/i18n-context';
import request from '@/lib/request';
import type { TokenRouterItem } from '@/types/services';

const RouterDetailDrawer = dynamic(() =>
  import('../token-router/router-detail-drawer').then((mod) => mod.RouterDetailDrawer)
);

interface Props {
  item: TokenRouterItem;
  canRead: boolean;
  canWrite: boolean;
  canOperate: boolean;
  onEdit: () => void;
  refresh: () => void;
}

export function RouteActions({ item, canRead, canWrite, canOperate, onEdit, refresh }: Props) {
  const { t } = useI18n();
  const [busy, setBusy] = useState(false);
  const [details, setDetails] = useState(false);
  const [deleting, setDeleting] = useState(false);
  if (!canRead && !canWrite && !canOperate) return null;
  const path = '/v1/token_routers/' + encodeURIComponent(item.router_uid);
  const run = async (action: 'delete' | 'enable' | 'disable' | 'validate') => {
    if (busy) return;
    setBusy(true);
    try {
      if (action === 'delete') {
        await request.delete(path);
        setDeleting(false);
        toast.success(t('tokenRouter.deleteSuccess'));
      } else {
        const result = await request.post<{ valid?: boolean; errors?: string[] }>(
          path + '/' + action
        );
        if (action === 'validate') {
          if (result.valid) toast.success(t('tokenRouter.validationPassed'));
          else toast.error(result.errors?.join('; ') || t('tokenRouter.validationFailed'));
        } else {
          toast.success(
            t(action === 'enable' ? 'tokenRouter.enableSuccess' : 'tokenRouter.disableSuccess')
          );
        }
      }
      refresh();
    } catch {
      // The request interceptor reports server and connection errors.
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      <DropdownMenu modal={false}>
        <DropdownMenuTrigger asChild>
          <Button
            size="icon"
            variant="ghost"
            className="size-7 shrink-0 text-muted-foreground"
            aria-label={t('common.operation') + ' ' + item.virtual_model_uid}
            disabled={busy}
            loading={busy}
          >
            {!busy && <Ellipsis />}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent
          align="end"
          className="min-w-48 [&_[role=menuitem]]:gap-2 [&_svg]:size-4 [&_svg]:shrink-0"
        >
          {canRead && (
            <DropdownMenuItem onSelect={() => setDetails(true)}>
              <Eye />
              {t('tokenRouter.details')}
            </DropdownMenuItem>
          )}
          {canWrite && (
            <DropdownMenuItem onSelect={onEdit}>
              <Pencil />
              {t('modelServices.editRouted')}
            </DropdownMenuItem>
          )}
          {canOperate && (
            <>
              <DropdownMenuItem onSelect={() => void run('validate')}>
                <ShieldCheck />
                {t('tokenRouter.validate')}
              </DropdownMenuItem>
              <DropdownMenuItem onSelect={() => void run(item.enabled ? 'disable' : 'enable')}>
                {item.enabled ? <PowerOff /> : <Power />}
                {t(item.enabled ? 'tokenRouter.disable' : 'tokenRouter.enable')}
              </DropdownMenuItem>
            </>
          )}
          {canWrite && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                disabled={item.enabled}
                onSelect={() => setDeleting(true)}
                className="text-destructive focus:text-destructive"
              >
                <Trash2 />
                {t('common.delete')}
              </DropdownMenuItem>
              {item.enabled && (
                <p className="max-w-60 px-2 pb-1 text-xs text-muted-foreground">
                  {t('tokenRouter.deleteDisabledHint')}
                </p>
              )}
            </>
          )}
        </DropdownMenuContent>
      </DropdownMenu>
      {canRead && details && <RouterDetailDrawer open router={item} onOpenChange={setDetails} />}
      {canWrite && deleting && (
        <ConfirmDialog
          isOpen
          onOpenChange={(open) => {
            if (!busy) setDeleting(open);
          }}
          onConfirm={() => run('delete')}
          title={t('tokenRouter.deleteTitle')}
          description={t('tokenRouter.confirmDelete', { model: item.virtual_model_uid })}
          confirmText={t('common.delete')}
          confirmClassName="bg-destructive text-white hover:bg-destructive/90"
          isLoading={busy}
        />
      )}
    </>
  );
}
