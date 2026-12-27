'use client';

import { useEffect } from 'react';
import { useRouter } from 'next/navigation';
import { useRouterAccess } from '@/components/pages/model-services/use-routed-models';

// Preserve bookmarks to the former standalone Token Router page.
export default function Page() {
  const router = useRouter();
  const { ready, canList } = useRouterAccess();
  useEffect(() => {
    if (ready) router.replace(canList ? '/model-services?tab=routed' : '/model-services');
  }, [ready, canList, router]);
  return null;
}
