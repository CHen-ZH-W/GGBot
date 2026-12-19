import { memo, useDeferredValue, useLayoutEffect, useRef, useState } from 'react';
import { Markdown } from '../shared/Markdown.jsx';
import { activityInfo } from './activity.js';

const Bubble = memo(function Bubble({ item, view, onCitation }) {
  const { role, text, tool, done, metadata, streaming } = item;
  const deferredText = useDeferredValue(text);
  let body = text;
  if (role === 'activity') {
    const info = activityInfo(text, tool);
    body = (
      <div className={'activity-line ' + info.kind}>
        <span className="activity-label">
          {info.label}
          {done && ' done'}
        </span>
        <span className="activity-text">{info.display}</span>
      </div>
    );
  } else if (role === 'assistant' || role === 'user') {
    body = <Markdown text={streaming ? deferredText : text} onCitation={onCitation}
                     citations={role === 'assistant' ? metadata?.citations : undefined} />;
    if (
      role === 'assistant' &&
      metadata?.background_event === 'paper_batch_completed' &&
      metadata.presentation === 'collapsed_process_detail'
    ) {
      body = (
        <div className="batch-process-card">
          <details
            open={view.details.has(item.id)}
            onToggle={(event) => {
              if (event.currentTarget.open) view.details.add(item.id);
              else view.details.delete(item.id);
            }}
          >
            <summary>
              <span>原批次过程详情</span>
              {metadata.batch_id && <span className="batch-process-id">{metadata.batch_id}</span>}
            </summary>
            <Markdown className="batch-process-content markdown" text={text} onCitation={onCitation} />
          </details>
        </div>
      );
    }
  }
  return (
    <div className={'msg ' + role + (streaming ? ' streaming' : '')}>
      {tool && role !== 'activity' && <div className="tool">🔧 {tool}</div>}
      {body}
      {streaming && text && <span className="cursor" />}
    </div>
  );
});

export function Conversation({ room, active, onCitation }) {
  const ref = useRef(null);
  const touchY = useRef(0);
  const view = room?.view;
  const [following, setFollowing] = useState(view?.follow ?? true);
  // Restore only when returning to this conversation. While reading history,
  // incoming content never writes scrollTop, including the first few pixels.
  useLayoutEffect(() => {
    if (!active || !view) return;
    const el = ref.current;
    el.scrollTop = view.follow ? el.scrollHeight : view.top;
    view.top = el.scrollTop;
    const followResize = new ResizeObserver(() => {
      if (view.follow && el.clientHeight) {
        el.scrollTop = el.scrollHeight;
        view.top = el.scrollTop;
      }
    });
    followResize.observe(el);
    followResize.observe(el.firstElementChild);
    return () => followResize.disconnect();
  }, [active, view]);
  useLayoutEffect(() => {
    if (view?.follow && active) {
      ref.current.scrollTop = ref.current.scrollHeight;
      view.top = ref.current.scrollTop;
      setFollowing(true);
    }
  }, [room?.messages, active, view]);
  function scroll(event) {
    if (!view || !active) return;
    const el = event.currentTarget;
    if (el.scrollTop < view.top) view.follow = false;
    if (el.scrollTop > view.top && el.scrollHeight - el.clientHeight - el.scrollTop <= 1) view.follow = true;
    view.top = el.scrollTop;
    setFollowing(view.follow);
  }
  function pause() {
    if (view && ref.current.scrollHeight > ref.current.clientHeight) {
      view.follow = false;
      setFollowing(false);
    }
  }
  function jumpToLatest() {
    view.follow = true;
    ref.current.scrollTop = ref.current.scrollHeight;
    view.top = ref.current.scrollTop;
    setFollowing(true);
  }
  return (
    <div className="conversation-pane">
      <div
        id="messages"
        className="content messages"
        ref={ref}
        tabIndex={0}
        onWheel={(event) => {
          if (event.deltaY < 0) pause();
        }}
        onTouchStart={(event) => {
          touchY.current = event.touches[0].clientY;
        }}
        onTouchMove={(event) => {
          const y = event.touches[0].clientY;
          if (y > touchY.current) pause();
          touchY.current = y;
        }}
        onKeyDown={(event) => {
          if (['ArrowUp', 'PageUp', 'Home'].includes(event.key)) pause();
        }}
        onScroll={scroll}
      >
        {room ? (
          <div>
            {room.messages.map((item) => (
              <Bubble key={item.id} item={item} view={view} onCitation={onCitation} />
            ))}
          </div>
        ) : (
          <div className="empty-chat-state">
            <h2>What are we researching today?</h2>
            <p>
              Ask a question, search your library, or drop in a paper. The chat will be created when you send.
            </p>
          </div>
        )}
      </div>
      {room && !following && (
        <button
          type="button"
          className="secondary-btn jump-to-latest"
          aria-label="Jump to latest"
          onClick={jumpToLatest}
        >
          ↓ Latest
        </button>
      )}
    </div>
  );
}
