import { useSyncExternalStore } from 'react';

const storageKey = 'ggbot_chats';
const rooms = new Map();
const listeners = new Set();
const roomListeners = new Map();
const dirty = new Set();
let frame = 0;
let sidebar = [];
let nextMessage = 0;
export const deletedIds = new Set();

export function cleanTitle(title) {
  return String(title || '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, 80);
}
export function isGeneratedTitle(source) {
  return source && !['placeholder', 'auto', 'auto_fallback'].includes(source);
}
export function newId() {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 6);
}
export function message(role, text, fields) {
  return { id: ++nextMessage, role, text, ...fields };
}
export function getRoom(id) {
  return rooms.get(id);
}
export function allRooms() {
  return rooms.values();
}

function changedList() {
  sidebar = Array.from(rooms.values(), ({ id, label, model, pendingModel }) => ({
    id, label, model: pendingModel ?? model,
  }));
  listeners.forEach((listener) => listener());
}
function notifyRooms() {
  frame = 0;
  const ids = [...dirty];
  dirty.clear();
  ids.forEach((id) => roomListeners.get(id)?.forEach((listener) => listener()));
}
export function updateRoom(id, changes, live = false) {
  const room = rooms.get(id);
  if (!room) return;
  rooms.set(id, { ...room, ...changes, revision: room.revision + Number(live) });
  if (live) {
    dirty.add(id);
    if (!frame) frame = requestAnimationFrame(notifyRooms);
  } else {
    dirty.delete(id);
    roomListeners.get(id)?.forEach((listener) => listener());
  }
  if (
    (changes.label !== undefined && changes.label !== room.label) ||
    'model' in changes || 'pendingModel' in changes
  ) changedList();
}
export function ensureRoom(id, label) {
  if (deletedIds.has(id)) return;
  if (!rooms.has(id)) {
    rooms.set(id, {
      id,
      label: label || 'Chat ' + (rooms.size + 1),
      sessionKey: 'webui:' + id,
      messages: [],
      revision: 0,
      attachments: [],
      draft: '',
      view: { follow: true, top: 0, details: new Set() },
    });
    changedList();
  }
  return rooms.get(id);
}
export function removeRoom(id) {
  deletedIds.add(id);
  rooms.delete(id);
  roomListeners.get(id)?.forEach((listener) => listener());
  changedList();
  saveList();
}
export function saveList() {
  const saved = Array.from(rooms.values())
    .filter((room) => room.messages.length || room.messageCount)
    .map(({ id, label, sessionKey }) => ({ id, label, sessionKey }));
  try {
    localStorage.setItem(storageKey, JSON.stringify(saved));
  } catch {
    /* storage unavailable */
  }
}
try {
  for (const item of JSON.parse(localStorage.getItem(storageKey) || '[]')) {
    if (typeof item.id !== 'string') continue;
    const room = ensureRoom(item.id, cleanTitle(item.label) || 'Chat ' + item.id.slice(0, 8));
    room.sessionKey = item.sessionKey || room.sessionKey;
  }
} catch {
  /* An unavailable or older index can be restored from the server. */
}

const subscribeList = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};
export function useChatList() {
  return useSyncExternalStore(subscribeList, () => sidebar);
}
export function subscribeRoom(id, listener) {
  if (!roomListeners.has(id)) roomListeners.set(id, new Set());
  const group = roomListeners.get(id);
  group.add(listener);
  return () => {
    group.delete(listener);
    if (!group.size) roomListeners.delete(id);
  };
}
