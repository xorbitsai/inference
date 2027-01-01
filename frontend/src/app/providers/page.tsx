import { PermissionGuard } from '@/components/auth/permission-guard';
import ProvidersPage from '@/components/pages/providers';

export default function Page() {
  return (
    <PermissionGuard scope="admin">
      <ProvidersPage />
    </PermissionGuard>
  );
}
