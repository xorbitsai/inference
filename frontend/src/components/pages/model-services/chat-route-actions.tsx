import { useState } from 'react';
import { Ellipsis, Pencil, Power, PowerOff, Trash2 } from 'lucide-react';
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
import { routeError, routesPath, saveRoute, type ChatRoute } from './chat-routes';

export function ChatRouteActions({
  route,
  onEdit,
  refresh,
}: {
  route: ChatRoute;
  onEdit: () => void;
  refresh: () => void;
}) {
  const { t } = useI18n();
  const [busy, setBusy] = useState(false);
  const [deleting, setDeleting] = useState<ChatRoute>();
  const uid = 'routed:' + route.id;
  async function change() {
    if (busy) return;
    setBusy(true);
    try {
      if (deleting) {
        await request.delete(routesPath + '/' + encodeURIComponent(deleting.id), {
          params: { revision: deleting.revision },
          suppressGlobalError: true,
        });
        toast.success(t('common.deleteSuccess'));
      } else {
        await saveRoute({ ...route, enabled: !route.enabled }, route.revision);
        toast.success(t('routing.saved'));
      }
    } catch (error) {
      toast.error(t(routeError(error)));
    } finally {
      setDeleting(undefined);
      setBusy(false);
      refresh();
    }
  }
  return (
    <>
      {/* Discard the previous menu, including its exit animation, on a new revision. */}
      <DropdownMenu key={route.revision} modal={false}>
        <DropdownMenuTrigger asChild>
          <Button
            size="icon"
            variant="ghost"
            className="size-7 shrink-0 text-muted-foreground"
            aria-label={t('common.operation') + ' ' + uid}
            loading={busy}
          >
            {!busy && <Ellipsis />}
          </Button>
        </DropdownMenuTrigger>
        <DropdownMenuContent align="end" className="min-w-48">
          <DropdownMenuItem onSelect={onEdit}>
            <Pencil />
            {t('modelServices.editRouted')}
          </DropdownMenuItem>
          <DropdownMenuItem onSelect={() => void change()}>
            {route.enabled ? <PowerOff /> : <Power />}
            {t(route.enabled ? 'tokenRouter.disable' : 'tokenRouter.enable')}
          </DropdownMenuItem>
          <DropdownMenuSeparator />
          <DropdownMenuItem
            onSelect={() => setDeleting(route)}
            className="text-destructive focus:text-destructive"
          >
            <Trash2 />
            {t('common.delete')}
          </DropdownMenuItem>
        </DropdownMenuContent>
      </DropdownMenu>
      {deleting && (
        <ConfirmDialog
          isOpen
          onOpenChange={(open) => {
            if (!open && !busy) setDeleting(undefined);
          }}
          onConfirm={change}
          isLoading={busy}
          title={t('tokenRouter.deleteTitle')}
          description={t('tokenRouter.confirmDelete', { model: uid })}
          confirmText={t('common.delete')}
          confirmClassName="bg-destructive text-white hover:bg-destructive/90"
        />
      )}
    </>
  );
}
