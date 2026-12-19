import { useState } from 'react';
import { deleteRoom, renameRoom } from './sessions.js';
import { getRoom } from './store.js';

function ChatItem({ item, active, select }) {
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  return (
    <div
      className={'chat-item' + (active ? ' active' : '') + (busy ? ' deleting' : '')}
      data-id={item.id}
      onClick={() => {
        if (!editing) select(item.id);
      }}
      onDoubleClick={() => setEditing(true)}
    >
      {editing ? (
        <input
          className="chat-title-input"
          aria-label="Rename chat"
          autoFocus
          defaultValue={item.label}
          onFocus={(event) => event.target.select()}
          onKeyDown={(event) => {
            if (event.key === 'Escape') {
              event.currentTarget.value = item.label;
              event.currentTarget.blur();
            }
            if (event.key === 'Enter') event.currentTarget.blur();
          }}
          onBlur={(event) => {
            setEditing(false);
            renameRoom(getRoom(item.id), event.target.value).catch((error) => alert(error.message));
          }}
        />
      ) : (
        <span className="chat-title" title={item.label}>
          {item.label}
        </span>
      )}
      <span
        className="del-btn"
        title="Delete chat"
        onClick={async (event) => {
          event.stopPropagation();
          if (busy) return;
          setBusy(true);
          try {
            await deleteRoom(getRoom(item.id));
          } catch (e) {
            setBusy(false);
            alert(e.message);
          }
        }}
      >
        ×
      </span>
    </div>
  );
}
export function ChatList({ items, selected, select }) {
  return (
    <div className="chat-list" id="chatList">
      {items.map((item) => (
        <ChatItem key={item.id} item={item} active={item.id === selected} select={select} />
      ))}
    </div>
  );
}
