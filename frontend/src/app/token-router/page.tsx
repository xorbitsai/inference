'use client';

import { useEffect } from 'react';
import { useRouter } from 'next/navigation';

// Preserve bookmarks to the former standalone Token Router page.
export default function Page() {
  const router = useRouter();
  useEffect(() => {
    router.replace('/model-services?tab=routed');
  }, [router]);
  return null;
}
