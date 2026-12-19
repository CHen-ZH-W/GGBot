import { request } from '../shared/api.js';
import {
  allRooms,
  cleanTitle,
  deletedIds,
  ensureRoom,
  getRoom,
  isGeneratedTitle,
  message,
  removeRoom,
  saveList,
  updateRoom,
} from './store.js';

export async function loadSessions(socket, selectedId, signal) {
  const { sessions } = await request('/api/sessions', { signal });
  if (signal.aborted || !Array.isArray(sessions)) return;
  for (const item of sessions) {
    const id = item.chat_id;
    const label = cleanTitle(item.title) || 'Chat ' + id.slice(0, 8);
    const known = getRoom(id);
    const room = ensureRoom(id, label);
    if (!room) continue;
    if (!known && socket.readyState === WebSocket.OPEN)
      socket.send(JSON.stringify({ type: 'attach', chat_id: id }));
    updateRoom(id, {
      sessionKey: item.session_key,
      model: item.model_override || 'default',
      messageCount: item.message_count,
      active: !!item.active,
      server: true,
      needsHistory: true,
      label: isGeneratedTitle(item.title_source) ? label : room.label,
    });
  }
  const ids = new Set(sessions.map((session) => session.chat_id));
  for (const room of allRooms()) if (room.server && !ids.has(room.id)) removeRoom(room.id);
  saveList();
  if (getRoom(selectedId())?.needsHistory) await loadHistory(selectedId(), signal);
}

export async function loadHistory(id, signal) {
  const room = getRoom(id);
  if (!room?.needsHistory || (room.active && room.messages.length > 0)) return;
  const version = (room.historyVersion || 0) + 1;
  updateRoom(id, { historyVersion: version });
  try {
    const { messages } = await request('/api/sessions/' + encodeURIComponent(room.sessionKey) + '/messages', {
      signal,
    });
    const current = getRoom(id);
    if (
      !current ||
      signal?.aborted ||
      current.historyVersion !== version ||
      current.revision !== room.revision ||
      !messages
    )
      return;
    const history = messages.map((item, index) => {
      const role = item.role === 'tool' ? 'activity' : item.role;
      const text = item.role === 'tool' ? 'Tool result' : item.content || '';
      const metadata = item.metadata || {};
      const old = current.messages[index];
      return old &&
        old.role === role &&
        old.text === text &&
        old.tool === item.tool &&
        JSON.stringify(old.metadata || {}) === JSON.stringify(metadata)
        ? old
        : message(role, text, { tool: item.tool, metadata, done: true });
    });
    updateRoom(id, { messages: history, needsHistory: false });
  } catch (e) {
    if (!signal?.aborted) console.warn('Could not load conversation', e);
  }
}

export async function renameRoom(room, raw) {
  const label = cleanTitle(raw);
  if (!label || label === room.label) return;
  const result = await request('/api/sessions/' + encodeURIComponent(room.sessionKey), {
    method: 'PATCH',
    body: { title: label },
  });
  updateRoom(room.id, { label: result.title || label });
  saveList();
}
export async function deleteRoom(room) {
  await request('/api/sessions/' + encodeURIComponent(room.sessionKey), { method: 'DELETE' });
  if (!deletedIds.has(room.id)) removeRoom(room.id);
}
