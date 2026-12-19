import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import { request } from '../shared/api.js';
import { Conversation } from './Conversation.jsx';
import { ensureRoom, getRoom, newId, subscribeRoom, updateRoom } from './store.js';
import { append } from './stream.js';

export function Chat({ id, ready, active, connected, send, select, onCitation, homeModel }) {
  const subscribe = useCallback((listener) => subscribeRoom(id, listener), [id]);
  const room = useSyncExternalStore(subscribe, () => getRoom(id));
  const [homeDraft, setHomeDraft] = useState('');
  const draft = room?.draft ?? homeDraft;
  const input = useRef(null);
  const composing = useRef(false);
  const files = room?.attachments || [];
  function setDraft(value) {
    if (room) updateRoom(id, { draft: value });
    else setHomeDraft(value);
  }
  useLayoutEffect(() => {
    if (!active) return;
    input.current.style.height = 'auto';
    input.current.style.height = Math.min(input.current.scrollHeight, 200) + 'px';
  }, [draft, active]);
  useEffect(() => {
    if (!ready) return;
    const allow = (event) => event.preventDefault();
    async function drop(event) {
      event.preventDefault();
      const file = event.dataTransfer.files[0];
      if (!file) return;
      if (file.size > 25 * 1024 * 1024) return alert('Files must be 25 MB or smaller.');
      const cid = id || newId();
      const target = ensureRoom(cid);
      if (target.attachments.length >= 8) return alert('Attach at most 8 files to a message.');
      const item = { key: newId(), filename: file.name };
      updateRoom(cid, {
        attachments: [...target.attachments, item],
        ...(!id && { draft: homeDraft, pendingModel: homeModel }),
      });
      if (!id) {
        select(cid);
        setHomeDraft('');
      }
      const form = new FormData();
      form.append('file', file);
      try {
        const result = await request('/api/upload', { method: 'POST', body: form });
        if (!result.file_id) throw new Error('Upload failed');
        const current = getRoom(cid);
        if (current)
          updateRoom(cid, {
            attachments: current.attachments.map((f) => (f === item ? { ...f, file_id: result.file_id } : f)),
          });
      } catch (error) {
        const current = getRoom(cid);
        if (!current) return;
        updateRoom(cid, { attachments: current.attachments.filter((f) => f !== item) });
        append(cid, 'error', 'Upload failed: ' + error.message);
      }
    }
    document.addEventListener('dragover', allow);
    document.addEventListener('drop', drop);
    return () => {
      document.removeEventListener('dragover', allow);
      document.removeEventListener('drop', drop);
    };
  }, [ready, id, select, homeDraft, homeModel]);
  function submit() {
    const text = input.current.value.trim();
    if ((!text && !files.length) || files.some((f) => !f.file_id)) return;
    const cid = id || newId();
    const model = id ? room?.pendingModel : homeModel;
    if (!send({
      type: 'chat', chat_id: cid, text, file_ids: files.map((f) => f.file_id), ...(model && { model }),
    })) return;
    const target = ensureRoom(cid);
    target.view.follow = true;
    append(cid, 'user', text || '📎 ' + files.map((f) => f.filename).join(', '));
    updateRoom(cid, { attachments: [], draft: '', ...(model && { model, pendingModel: null }) });
    if (!id) {
      setHomeDraft('');
      select(cid);
    }
  }
  return (
    <>
      <Conversation key={id || ''} room={room} active={active} onCitation={onCitation} />
      <div className="composer">
        <div id="pendingAttachments" className="pending-attachments" aria-live="polite">
          {files.map((file) => (
            <button
              key={file.key}
              type="button"
              aria-label={'Remove attachment ' + file.filename}
              onClick={() =>
                updateRoom(id, { attachments: getRoom(id).attachments.filter((f) => f.key !== file.key) })
              }
            >
              {file.file_id ? '📎 ' : 'Uploading: '}
              {file.filename} ×
            </button>
          ))}
        </div>
        <div className="composer-inner">
          <textarea
            ref={input}
            id="inputBox"
            rows="1"
            placeholder="Ask about papers, search your library..."
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onCompositionStart={() => {
              composing.current = true;
            }}
            onCompositionEnd={() => {
              composing.current = false;
            }}
            onKeyDown={(event) => {
              if (
                event.key === 'Enter' &&
                !event.shiftKey &&
                !composing.current &&
                !event.nativeEvent.isComposing
              ) {
                event.preventDefault();
                submit();
              }
            }}
          />
          <button id="sendBtn" onClick={submit} disabled={!connected}>
            Send
          </button>
        </div>
      </div>
    </>
  );
}
