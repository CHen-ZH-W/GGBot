import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { allRooms } from './store.js';
import { loadHistory, loadSessions } from './sessions.js';
import { receive, stopStreams } from './stream.js';

export function useSocket(ready, selected, checkAuth) {
  const [connected, setConnected] = useState(false);
  const current = useRef(null);
  const selectedId = useRef(selected);
  useLayoutEffect(() => {
    selectedId.current = selected;
  }, [selected]);
  useEffect(() => {
    if (!ready) return;
    let timer;
    let stopped = false;
    let attempt;
    function connect() {
      const socket = new WebSocket(
        (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws',
      );
      current.current = socket;
      attempt = new AbortController();
      socket.onopen = () => {
        if (current.current !== socket) return;
        setConnected(true);
        for (const { id } of allRooms()) socket.send(JSON.stringify({ type: 'attach', chat_id: id }));
        loadSessions(socket, () => selectedId.current, attempt.signal).catch((error) => {
          if (!attempt.signal.aborted) console.warn('Could not load sessions', error);
        });
      };
      socket.onmessage = (event) => {
        if (current.current === socket) receive(JSON.parse(event.data));
      };
      socket.onerror = () => socket.close();
      socket.onclose = async (event) => {
        if (current.current !== socket) return;
        current.current = null;
        attempt.abort();
        setConnected(false);
        if (event.code === 1008 && !(await checkAuth())) return;
        if (!stopped) timer = setTimeout(connect, 2000);
      };
    }
    connect();
    return () => {
      stopped = true;
      clearTimeout(timer);
      attempt.abort();
      const socket = current.current;
      current.current = null;
      socket?.close();
      setConnected(false);
      stopStreams();
    };
  }, [ready, checkAuth]);
  useEffect(() => {
    if (!connected || !selected) return;
    const controller = new AbortController();
    loadHistory(selected, controller.signal);
    return () => controller.abort();
  }, [selected, connected]);
  const send = useCallback((payload) => {
    if (current.current?.readyState !== WebSocket.OPEN) return false;
    current.current.send(JSON.stringify(payload));
    return true;
  }, []);
  return { connected, send };
}
