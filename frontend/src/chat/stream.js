import {
  ensureRoom,
  getRoom,
  isGeneratedTitle,
  message,
  removeRoom,
  saveList,
  updateRoom,
  cleanTitle,
} from './store.js';
import { mergeStreamText } from './merge.js';

const idle = new Map();
function clearIdle(id) {
  clearTimeout(idle.get(id));
  idle.delete(id);
}
export function stopStreams() {
  for (const id of idle.keys()) clearIdle(id);
}
export function append(id, role, text, fields) {
  const room = ensureRoom(id);
  if (!room) return;
  const messages = room.messages.slice();
  const previous = messages.at(-1);
  if (previous?.awaitingFinal) {
    messages[messages.length - 1] = { ...previous, streaming: false, awaitingFinal: false, done: true };
  }
  messages.push(message(role, text, fields));
  updateRoom(id, { messages }, true);
  saveList();
}
function replaceLast(room, changes) {
  const messages = room.messages.slice();
  messages[messages.length - 1] = { ...messages.at(-1), ...changes };
  updateRoom(room.id, { messages }, true);
}
export function receive(data) {
  const id = data.chat_id;
  if (!id) return;
  if (data.type === 'deleted') {
    clearIdle(id);
    removeRoom(id);
    return;
  }
  if (data.type === 'title') {
    const label = cleanTitle(data.title);
    if (label && isGeneratedTitle(data.title_source)) {
      updateRoom(id, { label });
      saveList();
    }
    return;
  }
  if (data.model_override) updateRoom(id, { model: data.model_override });
  if (!['message', 'delta', 'progress', 'activity', 'error'].includes(data.type)) return;
  const room = ensureRoom(id);
  if (!room) return;
  const last = room.messages.at(-1);
  const text = data.text || '';
  if (data.type === 'delta') {
    if (last?.awaitingFinal) replaceLast(room, { text: mergeStreamText(last.text, text), streaming: true });
    else if (last?.role === 'assistant' && last.done && last.text.includes(text)) return;
    else append(id, 'assistant', text, { streaming: true, awaitingFinal: true });
    clearIdle(id);
    idle.set(
      id,
      setTimeout(() => {
        clearIdle(id);
        const current = getRoom(id);
        if (current?.messages.at(-1)?.streaming) replaceLast(current, { streaming: false });
      }, 1200),
    );
  } else if (data.type === 'message') {
    const fields = { metadata: data.metadata || {}, done: !!data.done };
    if (data.done) {
      clearIdle(id);
      if (last?.role === 'assistant' && (last.awaitingFinal || last.text === text)) {
        const final = !text
          ? last.text
          : text.length >= last.text.length
            ? text
            : mergeStreamText(last.text, text);
        replaceLast(room, { ...fields, text: final, awaitingFinal: false, streaming: false });
        saveList();
        return;
      }
    }
    append(id, 'assistant', text, fields);
  } else if (data.type === 'error') {
    append(id, 'error', '⚠ ' + text);
  } else if (
    text &&
    !/^Iteration \d+ complete$/i.test(text.trim()) &&
    !(last?.role === 'activity' && last.text === text)
  ) {
    append(id, 'activity', text, { tool: data.tool });
  }
}
