import { useCallback, useEffect, useRef, useState } from 'react';
import { AuthGate, useAuth } from './Auth.jsx';
import { Chat } from './chat/Chat.jsx';
import { ChatList } from './chat/ChatList.jsx';
import { updateRoom, useChatList } from './chat/store.js';
import { useSocket } from './chat/useSocket.js';
import { Papers } from './papers/Papers.jsx';
import { Watcher, loadWatcher } from './watcher/Watcher.jsx';
import { Workflows } from './workflows/Workflows.jsx';
import { useResource } from './shared/useResource.js';
import { request } from './shared/api.js';

const pages = { chats: 'Chats', papers: 'Papers', watcher: 'Watcher', workflows: 'Workflows' };
const loadModels = (signal) => request('/v1/models', { signal });
const icons = { chats: '💬', papers: '📄', watcher: '🔍', workflows: '⚙️' };
function Page({ name, current, children }) {
  return (
    <div id={'page-' + name} className={'page' + (current === name ? ' page-active' : '')}>
      {children}
    </div>
  );
}

export function App() {
  const auth = useAuth();
  const [page, setPage] = useState('chats');
  const [selected, setSelected] = useState(null);
  const [mobile, setMobile] = useState(false);
  const [drawer, setDrawer] = useState(null);
  const toggle = useRef(null);
  const closeMenu = useRef(null);
  const items = useChatList();
  const models = useResource(loadModels, auth.ready, false);
  const [homeModel, setHomeModel] = useState(null);
  const selectedModel = selected ? items.find((item) => item.id === selected)?.model : homeModel;
  const defaultModel = models.data?.default_model;
  const socket = useSocket(auth.ready, selected, auth.check);
  const watcher = useResource(loadWatcher, auth.ready, page === 'watcher');
  const pending = watcher.data?.daily_tasks?.filter((task) => task.status !== 'completed').length || 0;
  const select = useCallback((id) => {
    setSelected(id);
    setHomeModel(null);
    setDrawer(null);
    setPage('chats');
    setMobile(false);
  }, []);
  const close = useCallback(() => setDrawer(null), []);
  const cite = useCallback(
    (id, source) => {
      const url = String(source.url || '');
      const canOpen = url.startsWith('/api/research/papers/') || /^https?:\/\//i.test(url);
      setDrawer(
        <>
          <h3>[{id}] {source.title}</h3>
          {source.location && <p>{source.location}</p>}
          {source.excerpt && <blockquote className="chunk-text">{source.excerpt}</blockquote>}
          {canOpen && <a href={url} target="_blank" rel="noopener noreferrer">Open source</a>}
        </>,
      );
    },
    [],
  );
  useEffect(() => {
    if (selected && !items.some((item) => item.id === selected)) setSelected(null);
  }, [selected, items]);
  useEffect(() => {
    if (mobile) closeMenu.current?.focus();
    function escape(e) {
      if (e.key !== 'Escape') return;
      if (mobile) {
        setMobile(false);
        toggle.current?.focus();
      } else close();
    }
    document.addEventListener('keydown', escape);
    return () => document.removeEventListener('keydown', escape);
  }, [mobile, close]);
  function navigate(name) {
    if (name === 'chats') select(null);
    else {
      setPage(name);
      setMobile(false);
      if (name === 'watcher') watcher.refresh();
    }
  }
  return (
    <>
      <AuthGate auth={auth} />
      <div className="app-shell">
        <aside className={'sidebar' + (mobile ? ' mobile-open' : '')} id="sidebar">
          <button
            ref={closeMenu}
            id="sidebarClose"
            className="mobile-menu sidebar-close"
            aria-label="Close navigation"
            onClick={() => {
              setMobile(false);
              toggle.current?.focus();
            }}
          >
            ×
          </button>
          <div className="brand">🔬 GGBot Research</div>
          <nav className="nav-primary">
            {Object.entries(pages).map(([id, title]) => (
              <button
                key={id}
                data-page={id}
                className={'nav-btn' + (id === page ? ' active' : '')}
                onClick={() => navigate(id)}
              >
                {icons[id]} {title}
                {id === 'papers' && (
                  <span className="badge" id="papersBadge" style={{ display: 'none' }}>
                    0
                  </span>
                )}
                {id === 'watcher' && (
                  <span className="badge" id="watcherBadge" style={{ display: pending ? '' : 'none' }}>
                    {pending}
                  </span>
                )}
              </button>
            ))}
          </nav>
          <ChatList items={items} selected={selected} select={select} />
          <div className="sidebar-footer">
            <button className="new-chat-btn" id="newChatBtn" onClick={() => select(null)}>
              + New Chat
            </button>
            <span
              className={'conn-status ' + (socket.connected ? 'connected' : 'disconnected')}
              id="connStatus"
            >
              &nbsp;
            </span>{' '}
            {auth.required && (
              <button id="authLogout" className="secondary-btn" type="button" onClick={auth.logout}>
                Sign out
              </button>
            )}
          </div>
        </aside>
        <main className="main-area">
          <header className="topbar">
            <button
              ref={toggle}
              id="sidebarToggle"
              className="mobile-menu"
              type="button"
              aria-label="Open navigation"
              aria-controls="sidebar"
              aria-expanded={mobile}
              onClick={() => setMobile((v) => !v)}
            >
              ☰
            </button>
            <span className="page-title" id="pageTitle">
              {pages[page]}
            </span>
            <div className="topbar-right">
              {page === 'chats' && (
                <select
                  className="model-select"
                  id="modelSelect"
                  aria-label="Chat model"
                  disabled={!defaultModel}
                  title={models.error || 'Model for this conversation'}
                  value={selectedModel === defaultModel ? 'default' : selectedModel || 'default'}
                  onChange={(event) => {
                    const model = event.target.value;
                    if (selected) updateRoom(selected, { pendingModel: model });
                    else setHomeModel(model);
                  }}
                >
                  <option value="default">{defaultModel || 'Default Model'}</option>
                  {models.data?.data?.filter((m) => m.id !== defaultModel).map((m) => (
                    <option key={m.id} value={m.id}>{m.id}</option>
                  ))}
                  {selectedModel && selectedModel !== 'default' &&
                    !models.data?.data?.some((m) => m.id === selectedModel) && (
                      <option value={selectedModel}>{selectedModel}</option>
                    )}
                </select>
              )}
            </div>
          </header>
          <Page name="chats" current={page}>
            <Chat
              id={selected}
              homeModel={homeModel}
              active={page === 'chats'}
              ready={auth.ready}
              {...socket}
              select={select}
              onCitation={cite}
            />
          </Page>
          {auth.ready && (
            <>
              <Page name="papers" current={page}>
                <Papers active={page === 'papers'} closeDrawer={close} />
              </Page>
              <Page name="watcher" current={page}>
                <Watcher resource={watcher} open={setDrawer} close={close} />
              </Page>
              <Page name="workflows" current={page}>
                <Workflows active={page === 'workflows'} open={setDrawer} close={close} />
              </Page>
            </>
          )}
        </main>
        <aside className={'drawer' + (drawer ? ' open' : '')} id="drawer">
          <div className="drawer-header">
            <span>📎 Citation</span>
            <button className="drawer-close" id="drawerClose" onClick={close}>
              ×
            </button>
          </div>
          <div className="drawer-body" id="drawerBody">
            {drawer || <p style={{ color: '#9ca3af' }}>Click a citation tag or paper row to view details.</p>}
          </div>
        </aside>
      </div>
      {drawer && <div id="drawerBackdrop" className="drawer-backdrop show" onClick={close} />}
    </>
  );
}
