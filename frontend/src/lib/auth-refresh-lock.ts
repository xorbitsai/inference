// IndexedDB transactions serialize lease acquisition across tabs, including
// HTTP deployments where the Web Locks API is unavailable. No credentials are
// stored here. A crashed/suspended tab cannot retain ownership indefinitely.
const LEASE_MS = 15_000; // Longer than the refresh request's 10 second timeout.
const WAIT_MS = 30_000;
interface Lease {
  owner: string;
  expires: number;
}

export async function withAuthRefreshLock<T>(
  action: (ownsLock: RefreshLockOwnership) => Promise<T>
): Promise<T> {
  const db = await openAuthDatabase();
  const owner = Date.now() + ':' + Math.random();
  // Resolve only after the transaction commits, never after just the read.
  const lease = (operation: 'acquire' | 'check' | 'release') =>
    new Promise<boolean>((resolve, reject) => {
      const tx = db.transaction('locks', 'readwrite');
      const store = tx.objectStore('locks');
      const request = store.get('refresh');
      let owned = false;
      request.onsuccess = () => {
        const current = request.result as Lease | undefined;
        owned = current?.owner === owner;
        if (operation === 'check' && owned) {
          store.put({ owner, expires: Date.now() + LEASE_MS }, 'refresh');
        }
        if (operation === 'acquire' && (!current || current.expires <= Date.now())) {
          store.put({ owner, expires: Date.now() + LEASE_MS }, 'refresh');
          owned = true;
        } else if (operation === 'release' && current?.owner === owner) {
          store.delete('refresh');
        }
      };
      tx.oncomplete = () => resolve(owned);
      tx.onabort = () => reject(tx.error || new Error('Auth refresh lock aborted'));
      tx.onerror = () => reject(tx.error);
    });
  try {
    const deadline = Date.now() + WAIT_MS;
    while (!(await lease('acquire'))) {
      if (Date.now() >= deadline) throw new Error('Auth refresh lock timed out');
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    try {
      return await action(Object.assign(() => lease('check'), { owner }));
    } finally {
      await lease('release').catch(() => {});
    }
  } finally {
    db.close();
  }
}

export type RefreshLockOwnership = (() => Promise<boolean>) & { owner: string };
export interface RefreshLease {
  owner: string;
  expires: number;
}
async function openAuthDatabase(): Promise<IDBDatabase> {
  return await new Promise<IDBDatabase>((resolve, reject) => {
    const request = window.indexedDB.open('xinference-auth-locks', 1);
    let blocked = false;
    request.onupgradeneeded = () => request.result.createObjectStore('locks');
    request.onsuccess = () => {
      if (blocked) request.result.close();
      else {
        request.result.onversionchange = () => request.result.close();
        resolve(request.result);
      }
    };
    request.onerror = () => reject(request.error);
    request.onblocked = () => {
      blocked = true;
      reject(new Error('Auth refresh lock is unavailable'));
    };
  });
}

// All credential writers, including the OIDC handoff, use a readwrite
// transaction on this store. Only synchronous storage changes run inside it;
// refresh HTTP calls run outside this short mutation boundary.
export async function withAuthMutation<T>(change: (lease?: RefreshLease) => T): Promise<T> {
  const db = await openAuthDatabase();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction('locks', 'readwrite');
      const request = tx.objectStore('locks').get('refresh');
      let value: T;
      request.onsuccess = () => {
        try {
          value = change(request.result as RefreshLease | undefined);
        } catch (error) {
          tx.abort();
          reject(error);
        }
      };
      tx.oncomplete = () => resolve(value);
      tx.onabort = () => reject(tx.error || new Error('Auth mutation aborted'));
      tx.onerror = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}
