export const HOSTED_WS_URL = 'wss://warehouse-backend-package.vercel.app/ws';
export const LOCAL_WS_URL = 'ws://127.0.0.1:8000/ws';

export function resolveWsUrl(hostname: string, saved: string | null, configured?: string): string {
  const local = ['localhost', '127.0.0.1', '[::1]'].includes(hostname);
  if (saved) {
    try {
      const url = new URL(saved);
      const retired = url.hostname === 'marl-warehouse-backend.onrender.com'
        || url.hostname.endsWith('.trycloudflare.com');
      const publicSocket = url.protocol === 'wss:' && !['localhost', '127.0.0.1', '[::1]'].includes(url.hostname);
      if ((local && ['ws:', 'wss:'].includes(url.protocol)) || (!local && !retired && publicSocket)) {
        return saved;
      }
    } catch {
      // Ignore invalid settings from older builds.
    }
  }
  return configured || (local ? LOCAL_WS_URL : HOSTED_WS_URL);
}
