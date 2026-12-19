import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

// Each request owns its result. Changing query, signing out, or a newer refresh
// invalidates both successful and failed responses from the earlier request.
export function useResource(load, enabled, poll = enabled) {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const source = useRef(null);
  const pending = useRef(null);
  const refresh = useCallback(async () => {
    if (!source.current) return;
    pending.current?.abort();
    const controller = new AbortController();
    pending.current = controller;
    try {
      const result = await source.current(controller.signal);
      if (!controller.signal.aborted) {
        setData(result);
        setError('');
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause.message);
    } finally {
      if (pending.current === controller) pending.current = null;
    }
  }, []);
  useLayoutEffect(() => {
    source.current = enabled ? load : null;
    return () => {
      source.current = null;
      pending.current?.abort();
    };
  }, [load, enabled]);
  useEffect(() => {
    if (enabled) refresh();
  }, [enabled, load, refresh]);
  useEffect(() => {
    if (!enabled || !poll) return;
    function check() {
      if (!document.hidden && !pending.current) refresh();
    }
    const interval = setInterval(check, 15000);
    document.addEventListener('visibilitychange', check);
    return () => {
      clearInterval(interval);
      document.removeEventListener('visibilitychange', check);
    };
  }, [enabled, poll, refresh]);
  return { data, error, refresh };
}
