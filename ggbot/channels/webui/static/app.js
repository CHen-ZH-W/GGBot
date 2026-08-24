/* ggbot Research — White/Clean Research Workbench JS */
/* ================================================================ */

// ── State ──────────────────────────────────────────────────────
const STORAGE_KEY = 'ggbot_chats';
const wsUrl = (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws';

let ws = null;
let reconnectTimer = null;
let currentChatId = null;
let currentPage = 'chats';
const chats = new Map(); // chat_id → { messages[], label }
const deletedChatIds = new Set();
let renamingChatId = '';
let drawerOpen = false;
let inputComposing = false;
let paperCollections = [];
let currentPaperCollectionId = '';
let renamingPaperCollectionId = '';
let paperCollectionClickTimer = null;
let watcherDashboard = {
  date: '',
  timezone: 'UTC',
  monitor_tasks: [],
  daily_tasks: [],
  reports: [],
  report_schedules: [],
  runs: [],
};
let workflowDashboard = { templates: [], runs: [] };
let activeWorkflowTemplateId = '';
const expandedPaperCollectionIds = new Set();
const expandedMoveCollectionIds = new Set();
let openPaperCollectionPickerId = '';
const papersById = new Map();
const PAPERS_PER_PAGE = 10;
const paperSortCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });
let currentPapers = [];
let currentPapersPage = 1;
let currentPaperListFilterKey = '';
let paperSortKey = 'year';
let paperSortDirection = 'desc';
let renderQueued = false;
const pendingRender = { forceScroll: false };
const streamIdleTimers = new Map();
const AUTO_SYNC_INTERVAL_MS = 15000;
let paperAutoSyncInFlight = false;
let watcherAutoSyncInFlight = false;
let workflowAutoSyncInFlight = false;
let lastPaperCollectionsSignature = '';
let lastPapersListSignature = '';
let lastWatcherDashboardSignature = '';
let lastWorkflowDashboardSignature = '';

// ── DOM refs ───────────────────────────────────────────────────
const $ = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

const dom = {
  chatList: $('#chatList'),
  messages: $('#messages'),
  inputBox: $('#inputBox'),
  sendBtn: $('#sendBtn'),
  newChatBtn: $('#newChatBtn'),
  connStatus: $('#connStatus'),
  pageTitle: $('#pageTitle'),
  drawer: $('#drawer'),
  drawerBody: $('#drawerBody'),
  drawerClose: $('#drawerClose'),
  drawerBackdrop: $('#drawerBackdrop'),
  papersListView: $('#papersListView'),
  paperReaderView: $('#paperReaderView'),
  paperReaderBackBtn: $('#paperReaderBackBtn'),
  paperReaderTitle: $('#paperReaderTitle'),
  paperReaderMeta: $('#paperReaderMeta'),
  paperReaderBody: $('#paperReaderBody'),
  papersTable: $('#papersTable'),
  paperDirectoryTree: $('#paperDirectoryTree'),
  paperBreadcrumbs: $('#paperBreadcrumbs'),
  papersTagFilter: $('#papersTagFilter'),
  papersRefreshBtn: $('#papersRefreshBtn'),
  paperImportForm: $('#paperImportForm'),
  paperImportFile: $('#paperImportFile'),
  paperImportFileName: $('#paperImportFileName'),
  paperImportTitle: $('#paperImportTitle'),
  paperImportAuthors: $('#paperImportAuthors'),
  paperImportTags: $('#paperImportTags'),
  paperImportStatus: $('#paperImportStatus'),
  newCollectionName: $('#newCollectionName'),
  createCollectionBtn: $('#createCollectionBtn'),
  collectionActions: $('#collectionActions'),
  collectionParentSelect: $('#collectionParentSelect'),
  moveCollectionBtn: $('#moveCollectionBtn'),
  deleteCollectionBtn: $('#deleteCollectionBtn'),
  watcherRefreshBtn: $('#watcherRefreshBtn'),
  watcherBadge: $('#watcherBadge'),
  monitorFormStatus: $('#monitorFormStatus'),
  monitorTaskCards: $('#monitorTaskCards'),
  dailyTaskForm: $('#dailyTaskForm'),
  dailyTaskTitle: $('#dailyTaskTitle'),
  dailyTaskList: $('#dailyTaskList'),
  watcherReportCards: $('#watcherReportCards'),
  reportGenerateStatus: $('#reportGenerateStatus'),
  workflowRefreshBtn: $('#workflowRefreshBtn'),
  workflowStatus: $('#workflowStatus'),
  workflowCatalogView: $('#workflowCatalogView'),
  workflowTemplateList: $('#workflowTemplateList'),
  deepResearchView: $('#deepResearchView'),
  workflowBackBtn: $('#workflowBackBtn'),
  deepResearchForm: $('#deepResearchForm'),
  deepResearchObjective: $('#deepResearchObjective'),
  deepResearchMode: $('#deepResearchMode'),
  deepResearchCollection: $('#deepResearchCollection'),
  workflowRunCards: $('#workflowRunCards'),
  modelSelect: $('#modelSelect'),
};

// ── Helpers ────────────────────────────────────────────────────
function genId() { return Date.now().toString(36) + Math.random().toString(36).slice(2, 6); }
function escapeHtml(t) { const d = document.createElement('div'); d.textContent = t; return d.innerHTML; }
const MATH_DELIMITERS = [
  { left: '$$', right: '$$', display: true },
  { left: '\\[', right: '\\]', display: true },
  { left: '\\(', right: '\\)', display: false },
  { left: '$', right: '$', display: false },
];

function typesetMath(element) {
  if (!element || typeof window.renderMathInElement !== 'function') return;
  window.renderMathInElement(element, {
    delimiters: MATH_DELIMITERS,
    throwOnError: false,
    strict: 'ignore',
    trust: false,
  });
}

function isEscapedAt(text, index) {
  let slashCount = 0;
  for (let i = index - 1; i >= 0 && text[i] === '\\'; i--) slashCount++;
  return slashCount % 2 === 1;
}

function findMathDelimiter(text, delimiter, startIndex) {
  let index = text.indexOf(delimiter, startIndex);
  while (index >= 0) {
    if (!isEscapedAt(text, index)) return index;
    index = text.indexOf(delimiter, index + delimiter.length);
  }
  return -1;
}

function splitMathSegments(value) {
  const text = String(value || '');
  const segments = [];
  let plainStart = 0;
  let i = 0;

  while (i < text.length) {
    if (text[i] === '`' && !isEscapedAt(text, i)) {
      const codeEnd = text.indexOf('`', i + 1);
      i = codeEnd >= 0 ? codeEnd + 1 : text.length;
      continue;
    }

    let left = '';
    let right = '';
    if (text.startsWith('$$', i) && !isEscapedAt(text, i)) {
      left = '$$';
      right = '$$';
    } else if (text.startsWith('\\[', i)) {
      left = '\\[';
      right = '\\]';
    } else if (text.startsWith('\\(', i)) {
      left = '\\(';
      right = '\\)';
    } else if (text[i] === '$' && !isEscapedAt(text, i) && !/\s/.test(text[i + 1] || '')) {
      left = '$';
      right = '$';
    }

    if (!left) {
      i++;
      continue;
    }

    let end = findMathDelimiter(text, right, i + left.length);
    if (left === '$') {
      while (end >= 0 && /\s/.test(text[end - 1] || '')) {
        end = findMathDelimiter(text, right, end + 1);
      }
    }
    if (end < 0) {
      i += left.length;
      continue;
    }

    if (plainStart < i) segments.push({ math: false, value: text.slice(plainStart, i) });
    const mathEnd = end + right.length;
    segments.push({ math: true, value: text.slice(i, mathEnd) });
    plainStart = mathEnd;
    i = mathEnd;
  }

  if (plainStart < text.length) segments.push({ math: false, value: text.slice(plainStart) });
  if (!segments.length) segments.push({ math: false, value: text });
  return segments;
}

function renderMathSource(text) {
  // Citation post-processing runs after inline rendering. Encode square
  // brackets so equation indices such as x[1] are not turned into citations.
  return escapeHtml(text).replace(/\[/g, '&#91;').replace(/\]/g, '&#93;');
}

function protectMathSegments(text) {
  const math = [];
  const protectedText = splitMathSegments(text).map(segment => {
    if (!segment.math) return segment.value;
    const token = '\uE000' + math.length + '\uE001';
    math.push({ token, value: segment.value });
    return token;
  }).join('');
  return { text: protectedText, math };
}

function dataSignature(value) {
  try {
    return JSON.stringify(value);
  } catch (e) {
    return '';
  }
}

function saveLocal() {
  const ids = [];
  for (const [id, chat] of chats) {
    if ((chat.messages || []).length > 0) ids.push({ id, label: chat.label, sessionKey: chat.sessionKey || chatSessionKey(id) });
  }
  localStorage.setItem(STORAGE_KEY, JSON.stringify(ids));
}

function loadLocal() {
  try { return JSON.parse(localStorage.getItem(STORAGE_KEY) || '[]'); } catch (e) { return []; }
}

function setConnStatus(ok) {
  dom.connStatus.className = 'conn-status ' + (ok ? 'connected' : 'disconnected');
}

function chatSessionKey(chatId) {
  return 'webui:' + chatId;
}

function sanitizeChatTitle(title) {
  return String(title || '').replace(/\s+/g, ' ').trim().slice(0, 80);
}

function fallbackChatTitle(id) {
  return 'Chat ' + String(id || '').slice(0, 8);
}

function isPlaceholderTitleSource(source) {
  return !source || source === 'placeholder' || source === 'auto' || source === 'auto_fallback';
}

function captureScrollState() {
  const el = dom.messages;
  const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
  return {
    distanceFromBottom,
    nearBottom: distanceFromBottom < 96,
  };
}

function restoreScrollState(state, forceScroll) {
  const el = dom.messages;
  if (forceScroll || state.nearBottom) {
    el.scrollTop = el.scrollHeight;
    return;
  }
  el.scrollTop = Math.max(0, el.scrollHeight - el.clientHeight - state.distanceFromBottom);
}

function scheduleRender(opts = {}) {
  pendingRender.forceScroll = pendingRender.forceScroll || !!opts.forceScroll;
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    const forceScroll = pendingRender.forceScroll;
    pendingRender.forceScroll = false;
    renderQueued = false;
    renderMessages({ forceScroll });
  });
}

function autoResizeInput() {
  dom.inputBox.style.height = 'auto';
  dom.inputBox.style.height = Math.min(dom.inputBox.scrollHeight, 200) + 'px';
}

// ── Markdown renderer (safe) ───────────────────────────────────
function collectMarkdownListItems(lines, startIndex, markerRe, stripRe) {
  const items = [];
  let i = startIndex;
  let startNumber = '';
  while (i < lines.length && markerRe.test(lines[i])) {
    const match = lines[i].match(markerRe);
    if (!startNumber && match && match[1]) startNumber = match[1];
    items.push('<li>' + renderInlineMarkdown(lines[i].replace(stripRe, '')) + '</li>');
    i++;
    let next = i;
    while (next < lines.length && !lines[next].trim()) next++;
    if (next < lines.length && markerRe.test(lines[next])) {
      i = next;
      continue;
    }
    break;
  }
  return { items, nextIndex: i, startNumber };
}

function renderMarkdown(text) {
  if (!text) return '';
  const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const fence = line.match(/^```([A-Za-z0-9_-]+)?\s*$/);
    if (fence) {
      const lang = fence[1] || '';
      const code = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        code.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push('<pre><code data-lang="' + escapeHtml(lang) + '">' + escapeHtml(code.join('\n')) + '</code></pre>');
      continue;
    }

    if (/^\|.+\|$/.test(line) && i + 1 < lines.length && /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i + 1])) {
      const rows = [line];
      i += 2;
      while (i < lines.length && /^\|.+\|$/.test(lines[i])) {
        rows.push(lines[i]);
        i++;
      }
      blocks.push(renderMarkdownTable(rows));
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const level = heading[1].length;
      blocks.push('<h' + level + '>' + renderInlineMarkdown(heading[2].trim()) + '</h' + level + '>');
      i++;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quoted = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoted.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push('<blockquote>' + renderInlineMarkdown(quoted.join('\n')) + '</blockquote>');
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const list = collectMarkdownListItems(lines, i, /^\s*[-*+]\s+/, /^\s*[-*+]\s+/);
      blocks.push('<ul>' + list.items.join('') + '</ul>');
      i = list.nextIndex;
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const list = collectMarkdownListItems(lines, i, /^\s*(\d+)\.\s+/, /^\s*\d+\.\s+/);
      const start = list.startNumber && list.startNumber !== '1'
        ? ' start="' + escapeHtml(list.startNumber) + '"'
        : '';
      blocks.push('<ol' + start + '>' + list.items.join('') + '</ol>');
      i = list.nextIndex;
      continue;
    }

    if (/^---+$/.test(line.trim())) {
      blocks.push('<hr>');
      i++;
      continue;
    }

    const para = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^```/.test(lines[i]) &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*(>|[-*+]|\d+\.)\s+/.test(lines[i]) &&
      !(/^\|.+\|$/.test(lines[i]) && i + 1 < lines.length && /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i + 1]))
    ) {
      para.push(lines[i]);
      i++;
    }
    blocks.push('<p>' + renderInlineMarkdown(para.join('\n')) + '</p>');
  }

  return blocks.join('\n').replace(/\[(\d+(?:,\d+)*)\]/g, (_, ids) => {
    const idList = ids.split(',').map(n => n.trim());
    return idList.map(id =>
      '<span class="citation-tag" data-cite="' + id + '">[' + id + ']</span>'
    ).join('');
  });
}

// ── Page Navigation ───────────────────────────────────────────
function switchPage(page, opts = {}) {
  currentPage = page;
  $$('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.page === page));
  $$('.page').forEach(p => {
    p.classList.toggle('page-active', p.id === 'page-' + page);
  });
  const titles = { chats: 'Chats', papers: 'Papers', watcher: 'Watcher', workflows: 'Workflows' };
  dom.pageTitle.textContent = titles[page] || page;
  if (page === 'chats' && opts.home) {
    showChatHome({ save: opts.save !== false });
  } else if (page === 'papers') {
    closePaperReader();
    loadPaperLibrary();
  } else if (page === 'watcher') {
    loadWatcherDashboard();
  } else if (page === 'workflows') {
    activeWorkflowTemplateId = '';
    loadWorkflowDashboard();
  }
}

$$('.nav-btn').forEach(btn => {
  btn.addEventListener('click', () => switchPage(btn.dataset.page, { home: btn.dataset.page === 'chats' }));
});

// ── Drawer ────────────────────────────────────────────────────
function openDrawer(content) {
  dom.drawerBody.innerHTML = content;
  typesetMath(dom.drawerBody);
  dom.drawer.classList.add('open');
  drawerOpen = true;
  if (!dom.drawerBackdrop) {
    const bd = document.createElement('div');
    bd.id = 'drawerBackdrop';
    bd.className = 'drawer-backdrop show';
    bd.addEventListener('click', closeDrawer);
    document.body.appendChild(bd);
    dom.drawerBackdrop = bd;
  } else {
    dom.drawerBackdrop.classList.add('show');
  }
}

function closeDrawer() {
  dom.drawer.classList.remove('open');
  drawerOpen = false;
  if (dom.drawerBackdrop) dom.drawerBackdrop.classList.remove('show');
}

dom.drawerClose.addEventListener('click', closeDrawer);

// ── Chat List / Sidebar ──────────────────────────────────────
function removeChatLocal(id) {
  deletedChatIds.add(id);
  if (renamingChatId === id) renamingChatId = '';
  if (streamIdleTimers.has(id)) {
    clearTimeout(streamIdleTimers.get(id));
    streamIdleTimers.delete(id);
  }
  chats.delete(id);
  const el = document.querySelector('.chat-item[data-id="' + id + '"]');
  if (el) el.remove();
  if (currentChatId === id) {
    showChatHome();
  }
  saveLocal();
}

async function deleteChat(id) {
  const item = document.querySelector('.chat-item[data-id="' + id + '"]');
  if (item) item.classList.add('deleting');
  const chat = chats.get(id);
  const sessionKey = chat && chat.sessionKey ? chat.sessionKey : chatSessionKey(id);
  try {
    const resp = await fetch('/api/sessions/' + encodeURIComponent(sessionKey), { method: 'DELETE' });
    if (!resp.ok) throw new Error('Server refused deletion');
    removeChatLocal(id);
  } catch (e) {
    if (item) item.classList.remove('deleting');
    console.warn('Failed to delete chat:', e);
    if (currentChatId === id) {
      appendMessage('error', 'Delete failed: ' + (e.message || e), id, { forceScroll: true });
    }
  }
}

function addChatItem(id, label) {
  const chat = chats.get(id);
  if (chat) chat.label = sanitizeChatTitle(label) || fallbackChatTitle(id);
  let div = document.querySelector('.chat-item[data-id="' + id + '"]');
  if (!div) {
    div = document.createElement('div');
    div.dataset.id = id;
    dom.chatList.appendChild(div);
  }
  const displayLabel = chat && chat.label ? chat.label : (sanitizeChatTitle(label) || fallbackChatTitle(id));
  div.className = 'chat-item' + (id === currentChatId ? ' active' : '');
  div.innerHTML = '';
  if (renamingChatId === id) {
    const input = document.createElement('input');
    input.className = 'chat-title-input';
    input.value = displayLabel;
    input.setAttribute('aria-label', 'Rename chat');
    input.addEventListener('click', e => e.stopPropagation());
    input.addEventListener('dblclick', e => e.stopPropagation());
    input.addEventListener('keydown', e => handleChatRenameKey(e, id));
    input.addEventListener('blur', () => commitChatRename(id, input.value));
    div.appendChild(input);
  } else {
    const title = document.createElement('span');
    title.className = 'chat-title';
    title.textContent = displayLabel;
    title.title = displayLabel;
    div.appendChild(title);
  }
  const delBtn = document.createElement('span');
  delBtn.className = 'del-btn';
  delBtn.textContent = '×';
  delBtn.title = 'Delete chat';
  delBtn.addEventListener('click', (e) => {
    e.stopPropagation();
    deleteChat(id);
  });
  div.appendChild(delBtn);
  div.onclick = (e) => {
    if (e.detail > 1 || renamingChatId === id) return;
    switchChat(id);
  };
  div.ondblclick = (e) => {
    e.preventDefault();
    e.stopPropagation();
    beginChatRename(id);
  };
}

function switchChat(id) {
  if (currentPage !== 'chats') {
    switchPage('chats');
  }
  currentChatId = id;
  $$('.chat-item').forEach(el => el.classList.toggle('active', el.dataset.id === id));
  renderMessages({ forceScroll: true });
  saveLocal();
}

function showChatHome(opts = {}) {
  currentChatId = null;
  $$('.chat-item').forEach(el => el.classList.remove('active'));
  renderMessages({ forceScroll: true });
  if (opts.save !== false) saveLocal();
}

function setChatTitle(id, title, opts = {}) {
  const chat = chats.get(id);
  if (!chat) return;
  const clean = sanitizeChatTitle(title) || fallbackChatTitle(id);
  if (chat.label === clean && opts.render !== true) return;
  chat.label = clean;
  addChatItem(id, clean);
  if (opts.save !== false) saveLocal();
}

function beginChatRename(id) {
  const chat = chats.get(id);
  if (!chat) return;
  renamingChatId = id;
  addChatItem(id, chat.label);
  requestAnimationFrame(() => {
    const input = document.querySelector('.chat-item[data-id="' + id + '"] .chat-title-input');
    if (input) {
      input.focus();
      input.select();
    }
  });
}

function handleChatRenameKey(event, id) {
  if (event.key === 'Enter') {
    event.preventDefault();
    event.currentTarget.blur();
  } else if (event.key === 'Escape') {
    event.preventDefault();
    renamingChatId = '';
    const chat = chats.get(id);
    if (chat) addChatItem(id, chat.label);
  }
}

async function commitChatRename(id, value) {
  if (renamingChatId !== id) return;
  renamingChatId = '';
  const chat = chats.get(id);
  if (!chat) return;
  const previous = chat.label || fallbackChatTitle(id);
  const title = sanitizeChatTitle(value);
  if (!title || title === previous) {
    addChatItem(id, previous);
    return;
  }
  setChatTitle(id, title);
  const sessionKey = chat.sessionKey || chatSessionKey(id);
  try {
    const resp = await fetch('/api/sessions/' + encodeURIComponent(sessionKey), {
      method: 'PATCH',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ title }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Rename failed');
    chat.sessionKey = data.session_key || sessionKey;
    setChatTitle(id, data.title || title);
  } catch (e) {
    console.warn('Failed to rename chat:', e);
    setChatTitle(id, previous);
  }
}

// ── Messages ──────────────────────────────────────────────────
function activityInfo(text, tool) {
  const raw = (tool || text || '').trim();
  let names = [];
  const toolMatch = text && text.match(/^Executing tools:\s*(.+)$/i);
  if (toolMatch) {
    names = toolMatch[1].split(',').map(s => s.trim()).filter(Boolean);
  } else if (tool) {
    names = String(tool).split(',').map(s => s.trim()).filter(Boolean);
  }

  const lowerNames = names.map(n => n.toLowerCase());
  let kind = 'work';
  let label = 'Working';
  if (lowerNames.some(n => n.startsWith('mcp_') || n.includes('mcp'))) {
    kind = 'mcp';
    label = 'MCP';
  } else if (lowerNames.some(n => n.startsWith('skill_') || n.includes('skill'))) {
    kind = 'skill';
    label = 'Skill';
  } else if (lowerNames.some(n => n.startsWith('paper_') || n.startsWith('watcher_') || n.includes('research'))) {
    kind = 'research';
    label = 'Research';
  } else if (names.length) {
    kind = 'tool';
    label = 'Tool';
  }

  let display = raw || 'Working';
  if (toolMatch && names.length) display = names.join(', ');
  if (!toolMatch && tool && names.length) display = names.join(', ');
  return { kind, label, display };
}

function renderActivity(m) {
  const info = activityInfo(m.text || '', m.tool || '');
  const label = m.done ? info.label + ' done' : info.label;
  return (
    '<div class="activity-line ' + info.kind + '">' +
      '<span class="activity-label">' + escapeHtml(label) + '</span>' +
      '<span class="activity-text">' + escapeHtml(info.display) + '</span>' +
    '</div>'
  );
}

function isPaperBatchProcessMessage(m) {
  const metadata = m && m.metadata || {};
  return (
    metadata.background_event === 'paper_batch_completed' &&
    metadata.presentation === 'collapsed_process_detail'
  );
}

function renderPaperBatchProcessMessage(m) {
  const metadata = m.metadata || {};
  const batchId = metadata.batch_id || '';
  return (
    '<div class="batch-process-card">' +
      '<details>' +
        '<summary>' +
          '<span>原批次过程详情</span>' +
          (batchId ? '<span class="batch-process-id">' + escapeHtml(batchId) + '</span>' : '') +
        '</summary>' +
        '<div class="batch-process-content markdown">' + renderMarkdown(m.text || '') + '</div>' +
      '</details>' +
    '</div>'
  );
}

function renderMessages(opts = {}) {
  const scrollState = captureScrollState();
  dom.messages.innerHTML = '';
  const chat = chats.get(currentChatId);
  if (!chat) {
    renderEmptyChatState();
    return;
  }
  chat.messages.forEach(m => {
    const div = document.createElement('div');
    div.className = 'msg ' + m.role + (m.streaming ? ' streaming' : '');
    let html = '';

    if (m.tool && m.role !== 'activity') {
      html += '<div class="tool">🔧 ' + escapeHtml(m.tool) + '</div>';
    }
    if (m.role === 'activity') {
      html += renderActivity(m);
    } else if (m.role === 'assistant' || m.role === 'user') {
      html += m.role === 'assistant' && isPaperBatchProcessMessage(m)
        ? renderPaperBatchProcessMessage(m)
        : '<div class="markdown">' + renderMarkdown(m.text || '') + '</div>';
    } else {
      html += escapeHtml(m.text || '');
    }
    if (m.streaming && m.text) html += '<span class="cursor"></span>';
    div.innerHTML = html;

    // Citation click handlers
    div.querySelectorAll('.citation-tag').forEach(tag => {
      tag.addEventListener('click', () => openDrawer(
        '<h3>Citation [' + tag.dataset.cite + ']</h3>' +
        '<p class="chunk-text">Citation details will appear here.</p>'
      ));
    });

    dom.messages.appendChild(div);
  });
  typesetMath(dom.messages);
  restoreScrollState(scrollState, !!opts.forceScroll);
}

function renderEmptyChatState() {
  dom.messages.innerHTML = (
    '<div class="empty-chat-state">' +
      '<h2>What are we researching today?</h2>' +
      '<p>Ask a question, search your library, or drop in a paper. The chat will be created when you send.</p>' +
    '</div>'
  );
}

function ensureChat(chatId) {
  if (deletedChatIds.has(chatId)) return null;
  let chat = chats.get(chatId);
  if (!chat) {
    chat = { messages: [], label: 'Chat ' + (chats.size + 1) };
    chats.set(chatId, chat);
    addChatItem(chatId, chat.label);
    saveLocal();
  }
  return chat;
}

function appendMessage(role, text, chatId, opts = {}) {
  const chat = ensureChat(chatId);
  if (!chat) return;
  const msg = { role, text, ...opts };
  chat.messages.push(msg);
  if (chatId === currentChatId) scheduleRender({ forceScroll: opts.forceScroll || role === 'user' });
  saveLocal();
}

function mergeStreamText(current, incoming) {
  current = current || '';
  incoming = incoming || '';
  if (!incoming) return current;
  if (!current) return incoming;
  if (incoming.startsWith(current)) return incoming;
  if (current.endsWith(incoming)) return current;
  const max = Math.min(current.length, incoming.length);
  for (let i = max; i > 0; i--) {
    if (current.endsWith(incoming.slice(0, i))) {
      return current + incoming.slice(i);
    }
  }
  return current + incoming;
}

function updateDelta(text, chatId) {
  const chat = ensureChat(chatId);
  if (!chat) return;
  const last = chat.messages[chat.messages.length - 1];
  if (last && last.role === 'assistant' && last.streaming) {
    last.text = mergeStreamText(last.text, text);
  } else if (last && last.role === 'assistant' && last.done && (last.text || '').includes(text || '')) {
    return;
  } else {
    chat.messages.push({ role: 'assistant', text, streaming: true });
  }
  scheduleStreamIdleSettle(chatId);
  if (chatId === currentChatId) scheduleRender();
}

function scheduleStreamIdleSettle(chatId) {
  if (streamIdleTimers.has(chatId)) clearTimeout(streamIdleTimers.get(chatId));
  streamIdleTimers.set(chatId, setTimeout(() => {
    streamIdleTimers.delete(chatId);
    settleStreamingMessage(chatId);
  }, 1200));
}

function settleStreamingMessage(chatId) {
  const chat = chats.get(chatId);
  if (!chat) return;
  let changed = false;
  chat.messages.forEach(m => {
    if (m.role === 'assistant' && m.streaming) {
      m.streaming = false;
      m.done = true;
      changed = true;
    }
  });
  if (changed && chatId === currentChatId) scheduleRender();
  if (changed) saveLocal();
}

function finalizeMessage(text, chatId, opts = {}) {
  if (streamIdleTimers.has(chatId)) {
    clearTimeout(streamIdleTimers.get(chatId));
    streamIdleTimers.delete(chatId);
  }
  const chat = chats.get(chatId);
  if (!chat) return;
  chat.messages = chat.messages.filter(m => m.role !== 'progress');
  const last = chat.messages[chat.messages.length - 1];
  if (last && last.role === 'assistant' && last.streaming) {
    if (text) {
      last.text = (text.startsWith(last.text || '') || text.length >= (last.text || '').length)
        ? text
        : mergeStreamText(last.text, text);
    }
    last.streaming = false;
    last.done = true;
    Object.assign(last, opts);
  } else if (last && last.role === 'assistant' && last.text === text) {
    last.streaming = false;
    last.done = true;
    Object.assign(last, opts);
  } else {
    chat.messages.forEach(m => {
      if (m.role === 'assistant' && m.streaming) {
        m.streaming = false;
        m.done = true;
      }
    });
    if (text) chat.messages.push({ role: 'assistant', text, done: true, ...opts });
  }
  if (chatId === currentChatId) scheduleRender();
  saveLocal();
}

function showProgress(text, chatId) {
  if (!text || /^Iteration \d+ complete$/i.test(text.trim())) return;
  const chat = ensureChat(chatId);
  if (!chat) return;
  const last = chat.messages[chat.messages.length - 1];
  if (last && (last.role === 'progress' || last.role === 'activity') && last.text === text) {
    last.text = text;
  } else {
    chat.messages.push({ role: 'activity', text });
  }
  if (chatId === currentChatId) scheduleRender();
}

// ── WebSocket ─────────────────────────────────────────────────
function connect() {
  clearTimeout(reconnectTimer);
  reconnectTimer = null;
  const previous = ws;
  if (previous) {
    previous.onopen = null;
    previous.onmessage = null;
    previous.onerror = null;
    previous.onclose = null;
    try { previous.close(); } catch (e) { /* ignore */ }
  }
  const socket = new WebSocket(wsUrl);
  ws = socket;
  socket.onopen = () => {
    if (ws !== socket) return;
    setConnStatus(true);
    dom.sendBtn.disabled = false;
    clearTimeout(reconnectTimer);
    reconnectTimer = null;
    for (const id of chats.keys()) {
      socket.send(JSON.stringify({ type: 'attach', chat_id: id }));
    }
    loadServerSessions();
  };
  socket.onmessage = (ev) => {
    if (ws !== socket) return;
    const data = JSON.parse(ev.data);
    const cid = data.chat_id;
    if (!cid) return;
    if (deletedChatIds.has(cid) && data.type !== 'deleted') return;
    switch (data.type) {
      case 'deleted':
        removeChatLocal(cid);
        break;
      case 'delta':
        updateDelta(data.text, cid);
        break;
      case 'message':
        if (data.done) finalizeMessage(data.text, cid, { metadata: data.metadata || {} });
        else appendMessage('assistant', data.text, cid, { metadata: data.metadata || {} });
        break;
      case 'progress':
        showProgress(data.text, cid);
        break;
      case 'activity':
        showProgress(data.text, cid);
        break;
      case 'title':
        if (!isPlaceholderTitleSource(data.title_source)) setChatTitle(cid, data.title);
        break;
      case 'error':
        appendMessage('error', '⚠ ' + data.text, cid, { forceScroll: true });
        break;
    }
  };
  socket.onerror = () => {
    if (ws !== socket) return;
    try { socket.close(); } catch (e) { /* ignore */ }
  };
  socket.onclose = () => {
    if (ws !== socket) return;
    ws = null;
    setConnStatus(false);
    dom.sendBtn.disabled = true;
    clearTimeout(reconnectTimer);
    reconnectTimer = setTimeout(connect, 2000);
  };
}

function sendMessage() {
  const text = dom.inputBox.value.trim();
  if (!text || !ws || ws.readyState !== WebSocket.OPEN) return;
  const cid = currentChatId || genId();
  deletedChatIds.delete(cid);
  if (!chats.has(cid)) ensureChat(cid);
  if (cid !== currentChatId) switchChat(cid);
  appendMessage('user', text, cid);
  ws.send(JSON.stringify({ type: 'chat', chat_id: cid, text }));
  dom.inputBox.value = '';
  autoResizeInput();
}

// ── Server Sessions ───────────────────────────────────────────
async function loadServerSessions() {
  try {
    const resp = await fetch('/api/sessions');
    const data = await resp.json();
    if (!data.sessions) return;
    for (const s of data.sessions) {
      const label = sanitizeChatTitle(s.title) || fallbackChatTitle(s.chat_id);
      if (!chats.has(s.chat_id)) {
        chats.set(s.chat_id, { messages: [], label, sessionKey: s.session_key });
        addChatItem(s.chat_id, label);
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: 'attach', chat_id: s.chat_id }));
        }
      } else {
        const chat = chats.get(s.chat_id);
        chat.sessionKey = s.session_key;
        if (!isPlaceholderTitleSource(s.title_source)) {
          setChatTitle(s.chat_id, label, { save: false, render: true });
        }
        addChatItem(s.chat_id, chat.label || label);
      }
    }
    const serverIds = new Set(data.sessions.map(s => s.chat_id));
    for (const [id, chat] of chats) {
      if (!serverIds.has(id)) removeChatLocal(id);
    }
    saveLocal();
    for (const s of data.sessions) {
      if (s.message_count > 0 && chats.has(s.chat_id)) {
        loadChatMessages(s.session_key, s.chat_id, { preserveLive: !!s.active });
      }
    }
  } catch (e) { console.warn('Failed to load server sessions:', e); }
}

async function loadChatMessages(sessionKey, chatId, opts = {}) {
  try {
    const resp = await fetch('/api/sessions/' + encodeURIComponent(sessionKey) + '/messages');
    const data = await resp.json();
    const chat = chats.get(chatId);
    if (!chat || !data.messages) return;
    chat.sessionKey = sessionKey;
    // A reconnect calls loadServerSessions while the original Agent task can
    // still be running.  Do not replace already-rendered deltas/activity with
    // an older checkpoint from disk.  A fresh page has no local messages and
    // still restores the latest durable checkpoint normally.
    if (opts.preserveLive && chat.messages.length > 0) {
      addChatItem(chatId, chat.label);
      return;
    }
    chat.messages = data.messages.map(m => ({
      role: m.role === 'tool' ? 'activity' : m.role,
      text: m.role === 'tool' ? 'Tool result' : (m.content || ''),
      tool: m.tool || null,
      metadata: m.metadata || {},
      done: true,
    }));
    addChatItem(chatId, chat.label);
    if (chatId === currentChatId) renderMessages({ forceScroll: true });
  } catch (e) { console.warn('Failed to load messages for', chatId, e); }
}

// ── Papers Page ───────────────────────────────────────────────
function getPaperFilters() {
  return {
    collectionId: currentPaperCollectionId,
    tag: dom.papersTagFilter ? dom.papersTagFilter.value.trim() : '',
  };
}

function setPaperImportStatus(text, kind) {
  if (!dom.paperImportStatus) return;
  dom.paperImportStatus.textContent = text || '';
  dom.paperImportStatus.className = 'paper-import-status' + (kind ? ' ' + kind : '');
}

function collectionById(collectionId) {
  return paperCollections.find(collection => collection.collection_id === collectionId) || null;
}

function collectionChildren(parentId) {
  return paperCollections
    .filter(collection => (collection.parent_id || '') === (parentId || ''))
    .sort((a, b) => a.name.localeCompare(b.name));
}

function orderedPaperCollections() {
  const ordered = [];
  const appendChildren = (parentId, depth) => {
    collectionChildren(parentId).forEach(collection => {
      ordered.push({ collection, depth });
      appendChildren(collection.collection_id, depth + 1);
    });
  };
  appendChildren('', 0);
  return ordered;
}

function collectionOptionLabel(collection, depth) {
  return '\u00a0\u00a0'.repeat(depth) + (depth ? '↳ ' : '') + collection.name;
}

function renderCollectionOptions(selectedId, blockedIds, includeUnclassified) {
  const unclassified = includeUnclassified
    ? '<option value=""' + (!selectedId ? ' selected' : '') + '>Unclassified</option>'
    : '';
  return unclassified + orderedPaperCollections()
    .filter(({ collection }) => !blockedIds || !blockedIds.has(collection.collection_id))
    .map(({ collection, depth }) =>
      '<option value="' + escapeHtml(collection.collection_id) + '"' +
      (collection.collection_id === selectedId ? ' selected' : '') +
      ' title="' + escapeHtml(collection.path) + '">' +
      escapeHtml(collectionOptionLabel(collection, depth)) + '</option>'
    ).join('');
}

function paperCollectionPickerLabel(collectionId) {
  if (!collectionId) return '-';
  const collection = collectionById(collectionId);
  return collection ? collection.name : 'Unclassified';
}

function renderPaperCollectionPickerNodes(parentId, paperId, selectedId, depth) {
  return collectionChildren(parentId).map(collection => {
    const children = collectionChildren(collection.collection_id);
    const expanded = expandedMoveCollectionIds.has(collection.collection_id);
    let html = '<div class="paper-collection-picker-row" role="treeitem" aria-selected="' +
      (collection.collection_id === selectedId ? 'true' : 'false') +
      '" style="padding-left:' + (depth * 14) + 'px">';
    if (children.length) {
      html += '<button type="button" class="paper-collection-picker-caret" aria-label="' +
        (expanded ? 'Collapse ' : 'Expand ') + escapeHtml(collection.name) +
        '" aria-expanded="' + (expanded ? 'true' : 'false') +
        '" onclick="toggleMoveCollectionNode(event, \'' + escapeJs(collection.collection_id) + '\')">' +
        (expanded ? '▾' : '▸') + '</button>';
    } else {
      html += '<span class="paper-collection-picker-caret"></span>';
    }
    html += '<button type="button" class="paper-collection-picker-option' +
      (collection.collection_id === selectedId ? ' selected' : '') +
      '" title="' + escapeHtml(collection.path) +
      '" onclick="movePaper(event, \'' + escapeJs(paperId) + '\', \'' +
      escapeJs(collection.collection_id) + '\')">' +
      escapeHtml(collection.name) + '</button></div>';
    if (children.length && expanded) {
      html += renderPaperCollectionPickerNodes(
        collection.collection_id,
        paperId,
        selectedId,
        depth + 1,
      );
    }
    return html;
  }).join('');
}

function renderPaperCollectionPicker(paper) {
  const selectedId = paper.collection_id || '';
  const selected = collectionById(selectedId);
  const isOpen = openPaperCollectionPickerId === paper.paper_id;
  let html = '<div class="paper-collection-picker' + (isOpen ? ' open' : '') + '">';
  html += '<button type="button" class="paper-collection-picker-trigger" title="' +
    escapeHtml(selected ? selected.path : 'Unclassified') +
    '" aria-haspopup="tree" aria-expanded="' + (isOpen ? 'true' : 'false') +
    '" onclick="togglePaperCollectionPicker(event, \'' + escapeJs(paper.paper_id) + '\')">';
  html += '<span>' + escapeHtml(paperCollectionPickerLabel(selectedId)) + '</span>';
  html += '<span class="paper-collection-picker-chevron" aria-hidden="true">▾</span></button>';
  if (isOpen) {
    html += '<div class="paper-collection-picker-menu" role="tree" aria-label="Move to collection" onclick="event.stopPropagation()">';
    html += '<div class="paper-collection-picker-row" role="treeitem" aria-selected="' +
      (!selectedId ? 'true' : 'false') + '">';
    html += '<span class="paper-collection-picker-caret"></span>';
    html += '<button type="button" class="paper-collection-picker-option' +
      (!selectedId ? ' selected' : '') +
      '" onclick="movePaper(event, \'' + escapeJs(paper.paper_id) +
      '\', \'\')">Unclassified</button></div>';
    html += renderPaperCollectionPickerNodes('', paper.paper_id, selectedId, 0);
    html += '</div>';
  }
  html += '</div>';
  return html;
}

function togglePaperCollectionPicker(event, paperId) {
  event.stopPropagation();
  if (openPaperCollectionPickerId === paperId) {
    openPaperCollectionPickerId = '';
    expandedMoveCollectionIds.clear();
  } else {
    openPaperCollectionPickerId = paperId;
    expandedMoveCollectionIds.clear();
    const paper = papersById.get(paperId);
    const ancestors = collectionAncestorIds(paper ? paper.collection_id : '');
    ancestors.slice(0, -1).forEach(collectionId => expandedMoveCollectionIds.add(collectionId));
  }
  renderPapersTable(currentPapers);
}

function toggleMoveCollectionNode(event, collectionId) {
  event.stopPropagation();
  if (expandedMoveCollectionIds.has(collectionId)) {
    expandedMoveCollectionIds.delete(collectionId);
  } else {
    expandedMoveCollectionIds.add(collectionId);
  }
  renderPapersTable(currentPapers);
}

function closePaperCollectionPicker() {
  if (!openPaperCollectionPickerId) return;
  openPaperCollectionPickerId = '';
  expandedMoveCollectionIds.clear();
  renderPapersTable(currentPapers);
}

function paperSortValue(paper, key) {
  if (key === 'year') {
    const year = Number(paper.year);
    return Number.isFinite(year) && year > 0 ? year : null;
  }
  if (key === 'authors') {
    const authors = Array.isArray(paper.authors) ? paper.authors : [];
    const value = authors.map(author => String(author).trim()).filter(Boolean).join(', ');
    return value || null;
  }
  const title = String(paper.title || '').trim();
  return title || null;
}

function sortedPapersForDisplay(papers) {
  return papers.map((paper, originalIndex) => ({ paper, originalIndex }))
    .sort((left, right) => {
      const leftValue = paperSortValue(left.paper, paperSortKey);
      const rightValue = paperSortValue(right.paper, paperSortKey);
      const leftMissing = leftValue === null;
      const rightMissing = rightValue === null;
      if (leftMissing !== rightMissing) return leftMissing ? 1 : -1;

      let comparison = 0;
      if (!leftMissing && !rightMissing) {
        comparison = paperSortKey === 'year'
          ? leftValue - rightValue
          : paperSortCollator.compare(leftValue, rightValue);
      }
      if (comparison !== 0) {
        return paperSortDirection === 'asc' ? comparison : -comparison;
      }

      const titleComparison = paperSortCollator.compare(
        String(left.paper.title || ''),
        String(right.paper.title || ''),
      );
      if (titleComparison !== 0) return titleComparison;
      return left.originalIndex - right.originalIndex;
    })
    .map(item => item.paper);
}

function renderPaperSortHeader(key, label) {
  const active = paperSortKey === key;
  const ariaSort = active
    ? (paperSortDirection === 'asc' ? 'ascending' : 'descending')
    : 'none';
  const indicator = active ? (paperSortDirection === 'asc' ? '↑' : '↓') : '↕';
  return '<th class="paper-sortable' + (active ? ' active' : '') +
    '" aria-sort="' + ariaSort + '"><button type="button" title="Sort by ' +
    escapeHtml(label) + '" onclick="changePaperSort(\'' + escapeJs(key) + '\')">' +
    escapeHtml(label) + '<span class="paper-sort-indicator" aria-hidden="true">' +
    indicator + '</span></button></th>';
}

function changePaperSort(key) {
  if (!['title', 'year', 'authors'].includes(key)) return;
  if (paperSortKey === key) {
    paperSortDirection = paperSortDirection === 'asc' ? 'desc' : 'asc';
  } else {
    paperSortKey = key;
    paperSortDirection = key === 'year' ? 'desc' : 'asc';
  }
  currentPapersPage = 1;
  openPaperCollectionPickerId = '';
  expandedMoveCollectionIds.clear();
  renderPapersTable(currentPapers);
}

function collectionAncestorIds(collectionId) {
  const result = [];
  const seen = new Set();
  let current = collectionById(collectionId);
  while (current && !seen.has(current.collection_id)) {
    seen.add(current.collection_id);
    result.unshift(current.collection_id);
    current = current.parent_id ? collectionById(current.parent_id) : null;
  }
  return result;
}

function collectionDescendantIds(collectionId) {
  const result = new Set();
  const pending = [collectionId];
  while (pending.length) {
    const parentId = pending.pop();
    collectionChildren(parentId).forEach(child => {
      if (result.has(child.collection_id)) return;
      result.add(child.collection_id);
      pending.push(child.collection_id);
    });
  }
  return result;
}

function renderPaperDirectoryTree() {
  if (!dom.paperDirectoryTree) return;
  let html = '<div class="paper-directory-row' + (!currentPaperCollectionId ? ' active' : '') + '">';
  html += '<span class="paper-directory-caret"></span>';
  html += '<button class="paper-directory-button" onclick="selectPaperCollection(\'\')">';
  html += '<span class="paper-directory-name">All Papers</span>';
  html += '</button></div>';

  const renderNodes = (parentId, depth) => {
    collectionChildren(parentId).forEach(collection => {
      const children = collectionChildren(collection.collection_id);
      const expanded = expandedPaperCollectionIds.has(collection.collection_id);
      html += '<div class="paper-directory-row' + (currentPaperCollectionId === collection.collection_id ? ' active' : '') + '" style="padding-left:' + (depth * 14) + 'px">';
      if (children.length) {
        html += '<button class="paper-directory-caret" title="' + (expanded ? 'Collapse' : 'Expand') + '" onclick="event.stopPropagation();togglePaperCollection(\'' + escapeJs(collection.collection_id) + '\')">' + (expanded ? '▾' : '▸') + '</button>';
      } else {
        html += '<span class="paper-directory-caret"></span>';
      }
      if (renamingPaperCollectionId === collection.collection_id) {
        html += '<div class="paper-directory-button">';
        html += '<input class="paper-directory-rename" value="' + escapeHtml(collection.name) + '" aria-label="Rename directory" onclick="event.stopPropagation()" ondblclick="event.stopPropagation()" onkeydown="handleCollectionRenameKey(event, \'' + escapeJs(collection.collection_id) + '\')" onblur="commitCollectionRename(\'' + escapeJs(collection.collection_id) + '\', this.value)">';
        html += '</div>';
      } else {
        html += '<button class="paper-directory-button" onclick="handlePaperCollectionClick(event, \'' + escapeJs(collection.collection_id) + '\')" ondblclick="event.preventDefault();event.stopPropagation();beginCollectionRename(\'' + escapeJs(collection.collection_id) + '\')">';
        html += '<span class="paper-directory-name" title="' + escapeHtml(collection.path) + '">' + escapeHtml(collection.name) + '</span>';
        html += '<span class="paper-directory-count">' + (collection.total_paper_count || 0) + '</span>';
        html += '</button>';
      }
      html += '</div>';
      if (children.length && expanded) renderNodes(collection.collection_id, depth + 1);
    });
  };
  renderNodes('', 0);
  dom.paperDirectoryTree.innerHTML = html;
}

function renderPaperBreadcrumbs() {
  if (!dom.paperBreadcrumbs) return;
  const ids = collectionAncestorIds(currentPaperCollectionId);
  let html = '<button onclick="selectPaperCollection(\'\')">All Papers</button>';
  ids.forEach((collectionId, index) => {
    const collection = collectionById(collectionId);
    if (!collection) return;
    html += '<span class="paper-breadcrumb-separator">/</span>';
    if (index === ids.length - 1) {
      html += '<span class="current">' + escapeHtml(collection.name) + '</span>';
    } else {
      html += '<button onclick="selectPaperCollection(\'' + escapeJs(collectionId) + '\')">' + escapeHtml(collection.name) + '</button>';
    }
  });
  dom.paperBreadcrumbs.innerHTML = html;
}

function renderCollectionActions() {
  if (!dom.collectionActions || !dom.collectionParentSelect) return;
  const current = collectionById(currentPaperCollectionId);
  dom.collectionActions.classList.toggle('hidden', !current);
  if (!current) return;
  const blocked = collectionDescendantIds(current.collection_id);
  blocked.add(current.collection_id);
  let html = '<option value="">Root</option>';
  html += renderCollectionOptions(current.parent_id || '', blocked);
  dom.collectionParentSelect.innerHTML = html;
  dom.collectionParentSelect.value = current.parent_id || '';
}

function renderPaperCollections() {
  collectionAncestorIds(currentPaperCollectionId).forEach(collectionId => {
    const collection = collectionById(collectionId);
    if (collection && collection.parent_id) expandedPaperCollectionIds.add(collection.parent_id);
  });
  renderPaperDirectoryTree();
  renderPaperBreadcrumbs();
  renderCollectionActions();
}

async function loadPaperLibrary() {
  await loadPaperCollections();
  await loadPapersList();
}

function paperListRequest(collection, tag) {
  const filters = getPaperFilters();
  const params = new URLSearchParams();
  if (collection || filters.collectionId) {
    params.set('collection_id', collection || filters.collectionId);
    params.set('include_descendants', 'true');
  }
  if (tag || filters.tag) params.set('tag', tag || filters.tag);
  const query = params.toString();
  return {
    url: '/api/research/papers?' + query,
    signatureKey: query,
  };
}

function paperListSignature(signatureKey, papers) {
  return dataSignature({ signatureKey, papers });
}

async function loadPaperCollections(selectedId) {
  if (!dom.paperDirectoryTree) return;
  try {
    const resp = await fetch('/api/research/papers/collections');
    const data = await resp.json();
    paperCollections = data.collections || [];
    lastPaperCollectionsSignature = dataSignature(paperCollections);
    if (selectedId !== undefined) currentPaperCollectionId = selectedId || '';
    if (currentPaperCollectionId && !collectionById(currentPaperCollectionId)) {
      currentPaperCollectionId = '';
    }
    if (!expandedPaperCollectionIds.size) {
      paperCollections.forEach(collection => {
        if (collection.parent_id === null) expandedPaperCollectionIds.add(collection.collection_id);
      });
    }
    renderPaperCollections();
    renderWorkflowCollectionOptions(dom.deepResearchCollection ? dom.deepResearchCollection.value : '');
  } catch (e) {
    console.warn('Failed to load paper collections', e);
  }
}

function togglePaperCollection(collectionId) {
  if (expandedPaperCollectionIds.has(collectionId)) {
    expandedPaperCollectionIds.delete(collectionId);
  } else {
    expandedPaperCollectionIds.add(collectionId);
  }
  renderPaperDirectoryTree();
}

async function selectPaperCollection(collectionId) {
  currentPaperCollectionId = collectionId || '';
  renderPaperCollections();
  await loadPapersList();
}

function handlePaperCollectionClick(event, collectionId) {
  if (event.detail > 1) return;
  clearTimeout(paperCollectionClickTimer);
  paperCollectionClickTimer = setTimeout(() => {
    paperCollectionClickTimer = null;
    selectPaperCollection(collectionId);
  }, 220);
}

async function createPaperCollection() {
  const name = (dom.newCollectionName.value || '').trim();
  if (!name) return;
  try {
    const resp = await fetch('/api/research/papers/collections', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        name,
        parent_id: currentPaperCollectionId || null,
      }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Create failed');
    dom.newCollectionName.value = '';
    if (currentPaperCollectionId) expandedPaperCollectionIds.add(currentPaperCollectionId);
    await loadPaperCollections(data.collection_id);
    await loadPapersList();
    setPaperImportStatus('Directory created: ' + data.path, 'ok');
  } catch (e) {
    setPaperImportStatus('Directory create failed: ' + e.message, 'error');
  }
}

function beginCollectionRename(collectionId) {
  const current = collectionById(collectionId);
  if (!current) return;
  clearTimeout(paperCollectionClickTimer);
  paperCollectionClickTimer = null;
  renamingPaperCollectionId = collectionId;
  renderPaperDirectoryTree();
  requestAnimationFrame(() => {
    const input = dom.paperDirectoryTree.querySelector('.paper-directory-rename');
    if (input) {
      input.focus();
      input.select();
    }
  });
}

function handleCollectionRenameKey(event, collectionId) {
  if (event.key === 'Enter') {
    event.preventDefault();
    event.currentTarget.blur();
  } else if (event.key === 'Escape') {
    event.preventDefault();
    renamingPaperCollectionId = '';
    renderPaperDirectoryTree();
  }
}

async function commitCollectionRename(collectionId, value) {
  if (renamingPaperCollectionId !== collectionId) return;
  renamingPaperCollectionId = '';
  const current = collectionById(collectionId);
  const name = (value || '').trim();
  if (!current || !name || name === current.name) {
    renderPaperDirectoryTree();
    return;
  }
  await updatePaperCollection(collectionId, { name }, 'Directory renamed.', currentPaperCollectionId);
}

async function moveCurrentCollection() {
  const current = collectionById(currentPaperCollectionId);
  if (!current || !dom.collectionParentSelect) return;
  const parentId = dom.collectionParentSelect.value || null;
  if ((current.parent_id || null) === parentId) return;
  await updateCurrentCollection({ parent_id: parentId }, 'Directory moved.');
}

async function deleteCurrentCollection() {
  const current = collectionById(currentPaperCollectionId);
  if (!current) return;
  const paperCount = current.total_paper_count || 0;
  const prompt = paperCount
    ? 'Delete "' + current.path + '"? Papers will stay in the library and move to All Papers.'
    : 'Delete "' + current.path + '"?';
  if (!window.confirm(prompt)) return;
  if (dom.deleteCollectionBtn) dom.deleteCollectionBtn.disabled = true;
  try {
    const resp = await fetch('/api/research/papers/collections/' + encodeURIComponent(current.collection_id), {
      method: 'DELETE',
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Delete failed');
    currentPaperCollectionId = '';
    await loadPaperCollections('');
    await loadPapersList();
    const moved = data.paper_count ? ' Moved ' + data.paper_count + ' paper(s) to All Papers.' : '';
    setPaperImportStatus('Directory deleted.' + moved, 'ok');
  } catch (e) {
    setPaperImportStatus('Directory delete failed: ' + e.message, 'error');
  } finally {
    if (dom.deleteCollectionBtn) dom.deleteCollectionBtn.disabled = false;
  }
}

async function updateCurrentCollection(changes, successMessage) {
  await updatePaperCollection(
    currentPaperCollectionId,
    changes,
    successMessage,
    currentPaperCollectionId,
  );
}

async function updatePaperCollection(collectionId, changes, successMessage, selectedId) {
  try {
    const resp = await fetch('/api/research/papers/collections/' + encodeURIComponent(collectionId), {
      method: 'PATCH',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(changes),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Update failed');
    await loadPaperCollections(selectedId);
    await loadPapersList();
    setPaperImportStatus(successMessage, 'ok');
  } catch (e) {
    setPaperImportStatus('Directory update failed: ' + e.message, 'error');
  }
}

async function importPaperFile(e) {
  e.preventDefault();
  const files = Array.from(dom.paperImportFile.files || []);
  const file = files[0];
  if (!file) {
    setPaperImportStatus('Choose a PDF or Markdown file first.', 'error');
    return;
  }
  const invalid = files.find(item => {
    const lower = item.name.toLowerCase();
    return !(lower.endsWith('.pdf') || lower.endsWith('.md') || lower.endsWith('.markdown'));
  });
  if (invalid) {
    setPaperImportStatus('Only PDF and Markdown files can be imported.', 'error');
    return;
  }
  if (files.length > 1) {
    await importPaperFileBatch(files);
    return;
  }
  const filters = getPaperFilters();
  const form = new FormData();
  form.append('file', file);
  form.append('title', dom.paperImportTitle.value || '');
  form.append('authors', dom.paperImportAuthors.value || '');
  form.append('tags', dom.paperImportTags.value || '');
  form.append('rag_background', 'true');
  if (filters.collectionId) {
    form.append('collection_id', filters.collectionId);
  }
  const submit = dom.paperImportForm.querySelector('button[type="submit"]');
  submit.disabled = true;
  setPaperImportStatus('Importing ' + file.name + '...', '');
  try {
    const resp = await fetch('/api/research/papers/import', { method: 'POST', body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Import failed');
    dom.paperImportForm.reset();
    dom.paperImportFileName.textContent = 'PDF or Markdown files';
    const visibleNow = showImportedPaperInCurrentView(data);
    refreshPapersAfterImport();
    const chunks = data.rag && data.rag.indexed
      ? ', indexed ' + data.rag.chunk_count + ' chunks'
      : data.rag && data.rag.indexing ? ', indexing in background' : '';
    const hidden = visibleNow ? '' : ' (hidden by current filters)';
    setPaperImportStatus('Imported: ' + data.title + chunks + hidden, 'ok');
  } catch (err) {
    setPaperImportStatus('Import failed: ' + err.message, 'error');
  } finally {
    submit.disabled = false;
  }
}

async function importPaperFileBatch(files) {
  const filters = getPaperFilters();
  const form = new FormData();
  files.forEach(file => form.append('files', file));
  form.append('tags', dom.paperImportTags.value || '');
  form.append('metadata_model', 'true');
  form.append('metadata_preview_chars', '2500');
  form.append('pdf_text_correction', 'false');
  if (filters.collectionId) {
    form.append('collection_id', filters.collectionId);
  }
  const submit = dom.paperImportForm.querySelector('button[type="submit"]');
  submit.disabled = true;
  setPaperImportStatus('Queueing ' + files.length + ' papers...', '');
  try {
    const resp = await fetch('/api/research/papers/import/batch', { method: 'POST', body: form });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Batch import failed');
    dom.paperImportForm.reset();
    dom.paperImportFileName.textContent = 'PDF or Markdown files';
    setPaperBatchImportStatus(data);
    pollPaperImportBatch(data.batch_id);
  } catch (err) {
    setPaperImportStatus('Batch import failed: ' + err.message, 'error');
  } finally {
    submit.disabled = false;
  }
}

async function pollPaperImportBatch(batchId, attempt = 0) {
  if (!batchId) return;
  try {
    const resp = await fetch('/api/research/papers/import/batches/' + encodeURIComponent(batchId));
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Batch status failed');
    setPaperBatchImportStatus(data);
    refreshPapersAfterImport();
    if (!['completed', 'completed_with_errors', 'failed'].includes(data.status)) {
      const delay = attempt > 120 ? 5000 : attempt > 30 ? 2500 : 1000;
      setTimeout(() => pollPaperImportBatch(batchId, attempt + 1), delay);
    }
  } catch (err) {
    setPaperImportStatus('Batch status failed: ' + err.message, 'error');
  }
}

function setPaperBatchImportStatus(batch) {
  const summary = batch.summary || {};
  const done = batch.status === 'completed' || batch.status === 'completed_with_errors';
  const failed = batch.status === 'failed';
  const active = (
    (summary.preparing || 0) +
    (summary.retrying || 0) +
    (summary.metadata || 0) +
    (summary.text_correction || 0) +
    (summary.running || 0) +
    (summary.indexing || 0)
  );
  const parts = [
    'Batch ' + batch.batch_id,
    batch.status,
    'total ' + (summary.total || 0),
    'active ' + active,
    'imported ' + (summary.imported || 0),
    'duplicates ' + (summary.duplicates || 0),
    'failed ' + (summary.failed || 0),
  ];
  const failedItems = (batch.items || []).filter(item => item.status === 'failed').slice(0, 3);
  const failureDetail = failedItems.map(item => {
    const source = item.source_filename || item.source_url || item.source_path || item.item_id || 'unknown source';
    return source + ': ' + String(item.error || 'unknown error').slice(0, 180);
  }).join(' ; ');
  const message = parts.join(' | ') + (failureDetail ? ' | ' + failureDetail : '');
  setPaperImportStatus(message, failed || (summary.failed || 0) > 0 ? 'error' : done ? 'ok' : '');
}

function showImportedPaperInCurrentView(paper) {
  if (!paper || !paper.paper_id || !paperMatchesCurrentPaperFilters(paper)) {
    return false;
  }
  const current = Array.from(papersById.values()).filter(p => p.paper_id !== paper.paper_id);
  currentPapersPage = 1;
  renderPapersTable([paper, ...current]);
  return true;
}

function paperMatchesCurrentPaperFilters(paper) {
  const filters = getPaperFilters();
  if (filters.collectionId) {
    const allowed = collectionDescendantIds(filters.collectionId);
    allowed.add(filters.collectionId);
    if (!allowed.has(paper.collection_id || '')) return false;
  }
  if (filters.tag && !(paper.tags || []).includes(filters.tag)) {
    return false;
  }
  return true;
}

function refreshPapersAfterImport() {
  loadPaperCollections()
    .then(() => loadPapersList())
    .catch(() => setPaperImportStatus('Imported, but background update failed. Use the update button to reload papers.', 'error'));
}

async function loadPapersList(collection, tag) {
  try {
    const request = paperListRequest(collection, tag);
    const resp = await fetch(request.url);
    const data = await resp.json();
    const papers = data.papers || [];
    if (request.signatureKey !== currentPaperListFilterKey) {
      currentPapersPage = 1;
      currentPaperListFilterKey = request.signatureKey;
    }
    lastPapersListSignature = paperListSignature(request.signatureKey, papers);
    renderPapersTable(papers);
  } catch (e) {
    dom.papersTable.innerHTML = '<p style="color:#6b7280">Failed to load papers. Paper store may not be available.</p>';
  }
}

async function syncPaperLibraryIfChanged() {
  if (paperAutoSyncInFlight || currentPage !== 'papers' || !dom.papersTable || renamingPaperCollectionId) return;
  paperAutoSyncInFlight = true;
  try {
    const request = paperListRequest();
    const [collectionsResp, papersResp] = await Promise.all([
      fetch('/api/research/papers/collections'),
      fetch(request.url),
    ]);
    const collectionsData = await collectionsResp.json();
    const papersData = await papersResp.json();
    const nextCollections = collectionsData.collections || [];
    const nextPapers = papersData.papers || [];
    const nextCollectionsSignature = dataSignature(nextCollections);
    const nextPapersSignature = paperListSignature(request.signatureKey, nextPapers);
    if (
      nextCollectionsSignature === lastPaperCollectionsSignature &&
      nextPapersSignature === lastPapersListSignature
    ) {
      return;
    }
    const selectedCollectionRemoved = Boolean(
      currentPaperCollectionId &&
      !nextCollections.some(collection => collection.collection_id === currentPaperCollectionId),
    );
    paperCollections = nextCollections;
    if (request.signatureKey !== currentPaperListFilterKey) {
      currentPapersPage = 1;
      currentPaperListFilterKey = request.signatureKey;
    }
    lastPaperCollectionsSignature = nextCollectionsSignature;
    lastPapersListSignature = nextPapersSignature;
    if (selectedCollectionRemoved) {
      currentPaperCollectionId = '';
    }
    if (!expandedPaperCollectionIds.size) {
      paperCollections.forEach(collection => {
        if (collection.parent_id === null) expandedPaperCollectionIds.add(collection.collection_id);
      });
    }
    renderPaperCollections();
    renderWorkflowCollectionOptions(dom.deepResearchCollection ? dom.deepResearchCollection.value : '');
    if (selectedCollectionRemoved) {
      await loadPapersList();
      return;
    }
    renderPapersTable(nextPapers);
  } catch (e) {
    console.warn('Paper library auto sync failed', e);
  } finally {
    paperAutoSyncInFlight = false;
  }
}

function renderPapersTable(papers) {
  currentPapers = Array.isArray(papers) ? papers : [];
  papersById.clear();
  currentPapers.forEach(paper => papersById.set(paper.paper_id, paper));
  if (!currentPapers.length) {
    currentPapersPage = 1;
    dom.papersTable.innerHTML = '<p style="color:#6b7280;padding:24px;text-align:center">No papers yet. Ingest a paper via chat or API.</p>';
    return;
  }
  const totalPages = Math.ceil(currentPapers.length / PAPERS_PER_PAGE);
  currentPapersPage = Math.min(Math.max(currentPapersPage, 1), totalPages);
  const pageStart = (currentPapersPage - 1) * PAPERS_PER_PAGE;
  const sortedPapers = sortedPapersForDisplay(currentPapers);
  const visiblePapers = sortedPapers.slice(pageStart, pageStart + PAPERS_PER_PAGE);
  if (
    openPaperCollectionPickerId &&
    !visiblePapers.some(paper => paper.paper_id === openPaperCollectionPickerId)
  ) {
    openPaperCollectionPickerId = '';
    expandedMoveCollectionIds.clear();
  }
  let html = '<table><colgroup>' +
    '<col class="paper-col-title"><col class="paper-col-year"><col class="paper-col-authors">' +
    '<col class="paper-col-collection"><col class="paper-col-tags"><col class="paper-col-actions">' +
    '</colgroup><thead><tr>' +
    renderPaperSortHeader('title', 'Title') +
    renderPaperSortHeader('year', 'Year') +
    renderPaperSortHeader('authors', 'Authors') +
    '<th>Collection</th><th>Tags</th><th class="actions-col"></th></tr></thead><tbody>';
  visiblePapers.forEach(p => {
    const tags = (p.tags || []).map(t => '<span class="tag-badge">' + escapeHtml(t) + '</span>').join('');
    html += '<tr onclick="showPaperContent(\'' + escapeJs(p.paper_id) + '\')">';
    html += '<td class="paper-title-cell">' + renderPaperTitle(p) + '</td>';
    html += '<td class="paper-year-cell" data-paper-id="' + escapeHtml(p.paper_id) + '" title="双击编辑年份" onclick="event.stopPropagation()" ondblclick="editPaperYear(\'' + escapeJs(p.paper_id) + '\')">' + renderPaperYearCell(p) + '</td>';
    html += '<td class="paper-authors-cell" data-paper-id="' + escapeHtml(p.paper_id) + '" title="双击编辑作者" onclick="event.stopPropagation()" ondblclick="editPaperAuthors(\'' + escapeJs(p.paper_id) + '\')">' + renderPaperAuthorsCell(p) + '</td>';
    html += '<td class="paper-collection-cell">' + renderPaperCollectionPicker(p) + '</td>';
    html += '<td class="paper-tags-cell" data-paper-id="' + escapeHtml(p.paper_id) + '"><div class="paper-tags-view"><span class="paper-tags">' + (tags || '<span class="muted">No tags</span>') + '</span><button class="icon-btn edit-icon" title="Edit tags" aria-label="Edit tags" onclick="event.stopPropagation(); editPaperTags(\'' + escapeJs(p.paper_id) + '\')"></button></div></td>';
    html += '<td class="actions-col"><button class="icon-btn danger-icon trash-icon" title="Delete paper" onclick="event.stopPropagation(); deletePaper(\'' + escapeJs(p.paper_id) + '\')" aria-label="Delete paper"></button></td>';
    html += '</tr>';
  });
  html += '</tbody></table>';
  if (totalPages > 1) {
    const pageOptions = Array.from({ length: totalPages }, (_, index) => {
      const page = index + 1;
      return '<option value="' + page + '"' + (page === currentPapersPage ? ' selected' : '') + '>' +
        page + '</option>';
    }).join('');
    html += '<nav class="papers-pagination" aria-label="Papers pagination">' +
      '<button type="button" onclick="changePapersPage(' + (currentPapersPage - 1) + ')"' +
      (currentPapersPage === 1 ? ' disabled' : '') + ' title="上一页" aria-label="上一页">&larr;</button>' +
      '<span class="papers-page-picker"><select aria-label="选择页码" onchange="changePapersPage(this.value)">' +
      pageOptions + '</select><span>/ ' + totalPages + '</span></span>' +
      '<button type="button" onclick="changePapersPage(' + (currentPapersPage + 1) + ')"' +
      (currentPapersPage === totalPages ? ' disabled' : '') + ' title="下一页" aria-label="下一页">&rarr;</button>' +
      '</nav>';
  }
  dom.papersTable.innerHTML = html;
}

function changePapersPage(page) {
  const totalPages = Math.max(1, Math.ceil(currentPapers.length / PAPERS_PER_PAGE));
  const nextPage = Math.min(Math.max(Number(page) || 1, 1), totalPages);
  if (nextPage === currentPapersPage) return;
  currentPapersPage = nextPage;
  renderPapersTable(currentPapers);
  dom.papersTable.scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function renderPaperTitle(paper) {
  const rag = paper.extra && paper.extra.rag_status;
  const title = paper.title || 'Untitled';
  let badge = '';
  if (rag && rag.indexing) {
    badge = '<span class="paper-index-badge">Indexing</span>';
  } else if (rag && rag.status === 'failed') {
    badge = '<span class="paper-index-badge failed">Index failed</span>';
  }
  return '<div class="paper-title-view"><strong title="' + escapeHtml(title) + '">' +
    escapeHtml(title) + '</strong>' + badge + '</div>';
}

function renderPaperYear(paper) {
  if (paper.year) return escapeHtml(String(paper.year));
  const status = paper.extra && paper.extra.year_status;
  const label = status === 'needs_review' ? 'Needs year' : 'Unknown';
  return '<span class="paper-year-missing" title="Publication year not detected">' + label + '</span>';
}

function renderPaperYearCell(paper) {
  return '<div class="paper-metadata-view"><span>' + renderPaperYear(paper) + '</span></div>';
}

function renderPaperAuthorsCell(paper) {
  const authors = escapeHtml((paper.authors || []).slice(0, 3).join(', ') || '-');
  return '<div class="paper-metadata-view paper-authors-view"><span title="' +
    escapeHtml((paper.authors || []).join(', ')) + '">' + authors + '</span></div>';
}

async function updatePaperMetadata(paperId, changes) {
  const resp = await fetch('/api/research/papers/' + encodeURIComponent(paperId), {
    method: 'PATCH',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(changes),
  });
  const data = await resp.json();
  if (!resp.ok) throw new Error(data.detail || 'Update failed');
  return data;
}

async function movePaper(event, paperId, collection) {
  event.stopPropagation();
  const trigger = event.currentTarget;
  trigger.disabled = true;
  openPaperCollectionPickerId = '';
  expandedMoveCollectionIds.clear();
  try {
    await updatePaperMetadata(paperId, { collection_id: collection });
    await loadPaperCollections();
    await loadPapersList();
    const target = collectionById(collection);
    setPaperImportStatus('Paper moved to ' + (target ? target.path : 'Unclassified') + '.', 'ok');
  } catch (e) {
    setPaperImportStatus('Move failed: ' + e.message, 'error');
    await loadPapersList();
  } finally {
    trigger.disabled = false;
  }
}

function editPaperYear(paperId) {
  const cell = document.querySelector('.paper-year-cell[data-paper-id="' + CSS.escape(paperId) + '"]');
  const paper = papersById.get(paperId);
  if (!cell || !paper) return;

  const editor = document.createElement('div');
  editor.className = 'paper-metadata-editor paper-year-editor';
  editor.addEventListener('click', event => event.stopPropagation());
  const input = document.createElement('input');
  input.type = 'number';
  input.min = '1000';
  input.max = '9999';
  input.step = '1';
  input.placeholder = 'Year';
  input.value = paper.year || '';
  input.setAttribute('aria-label', 'Publication year');
  const originalValue = paper.year ? String(paper.year) : '';
  let finished = false;
  const restoreYear = () => {
    cell.innerHTML = renderPaperYearCell(paper);
  };
  const finishYearEdit = () => {
    if (finished) return;
    const value = input.value.trim();
    if (value === originalValue) {
      finished = true;
      restoreYear();
      return;
    }
    if (value && !/^\d{4}$/.test(value)) {
      setPaperImportStatus('Year must be a four-digit number.', 'error');
      setTimeout(() => input.focus(), 0);
      return;
    }
    finished = true;
    changePaperBibliography(
      paperId,
      { year: value ? Number(value) : null },
      value ? 'Year updated.' : 'Year deleted.',
    );
  };
  input.addEventListener('blur', finishYearEdit);
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter') {
      event.preventDefault();
      input.blur();
    }
    if (event.key === 'Escape') {
      finished = true;
      restoreYear();
    }
  });
  editor.append(input);
  cell.replaceChildren(editor);
  input.focus();
  input.select();
}

function editPaperAuthors(paperId) {
  const cell = document.querySelector('.paper-authors-cell[data-paper-id="' + CSS.escape(paperId) + '"]');
  const paper = papersById.get(paperId);
  if (!cell || !paper) return;

  const editor = document.createElement('div');
  editor.className = 'paper-metadata-editor paper-authors-editor';
  editor.addEventListener('click', event => event.stopPropagation());
  const input = document.createElement('textarea');
  input.rows = Math.min(Math.max((paper.authors || []).length, 2), 5);
  input.placeholder = 'One author per line';
  input.value = (paper.authors || []).join('\n');
  input.setAttribute('aria-label', 'Authors, one per line');
  const originalAuthors = (paper.authors || []).map(author => author.trim()).filter(Boolean);
  let finished = false;
  const restoreAuthors = () => {
    cell.innerHTML = renderPaperAuthorsCell(paper);
  };
  const finishAuthorsEdit = () => {
    if (finished) return;
    const authors = input.value
      .split(/\r?\n/)
      .map(author => author.trim())
      .filter(Boolean);
    if (JSON.stringify(authors) === JSON.stringify(originalAuthors)) {
      finished = true;
      restoreAuthors();
      return;
    }
    finished = true;
    changePaperBibliography(paperId, { authors }, authors.length ? 'Authors updated.' : 'Authors deleted.');
  };
  input.addEventListener('blur', finishAuthorsEdit);
  input.addEventListener('keydown', event => {
    if ((event.ctrlKey || event.metaKey) && event.key === 'Enter') {
      event.preventDefault();
      input.blur();
    }
    if (event.key === 'Escape') {
      finished = true;
      restoreAuthors();
    }
  });
  editor.append(input);
  cell.replaceChildren(editor);
  input.focus();
}

async function changePaperBibliography(paperId, changes, successMessage) {
  const editor = document.querySelector(
    '.paper-year-cell[data-paper-id="' + CSS.escape(paperId) + '"] .paper-metadata-editor,' +
    '.paper-authors-cell[data-paper-id="' + CSS.escape(paperId) + '"] .paper-metadata-editor',
  );
  if (editor) editor.classList.add('saving');
  try {
    const updated = await updatePaperMetadata(paperId, changes);
    papersById.set(paperId, updated);
    setPaperImportStatus(successMessage, 'ok');
    await loadPapersList();
  } catch (e) {
    setPaperImportStatus('Metadata update failed: ' + e.message, 'error');
    if (editor) editor.classList.remove('saving');
  }
}

function editPaperTags(paperId) {
  const cell = document.querySelector('.paper-tags-cell[data-paper-id="' + CSS.escape(paperId) + '"]');
  if (!cell) return;
  const paper = papersById.get(paperId);
  const tags = paper ? paper.tags || [] : [];
  const editor = document.createElement('div');
  editor.className = 'tag-editor';
  editor.addEventListener('click', event => event.stopPropagation());

  const editorTop = document.createElement('div');
  editorTop.className = 'tag-editor-top';
  const chips = document.createElement('div');
  chips.className = 'tag-editor-chips';
  tags.forEach(tag => {
    const chip = document.createElement('span');
    chip.className = 'tag-edit-chip';
    chip.append(document.createTextNode(tag));
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'tag-remove-btn';
    remove.textContent = '×';
    remove.title = 'Remove ' + tag;
    remove.setAttribute('aria-label', 'Remove ' + tag);
    remove.addEventListener('click', () => changePaperTags(
      paperId,
      tags.filter(item => item !== tag),
    ));
    chip.append(remove);
    chips.append(chip);
  });
  const done = document.createElement('button');
  done.type = 'button';
  done.className = 'tag-done-btn';
  done.textContent = '✓';
  done.title = 'Done editing tags';
  done.setAttribute('aria-label', 'Done editing tags');
  done.addEventListener('click', () => loadPapersList());
  editorTop.append(chips, done);

  const addRow = document.createElement('div');
  addRow.className = 'tag-add-row';
  const input = document.createElement('input');
  input.type = 'text';
  input.placeholder = 'Add tag';
  input.setAttribute('aria-label', 'New tag');
  const add = document.createElement('button');
  add.type = 'button';
  add.className = 'tag-add-btn';
  add.textContent = '+';
  add.title = 'Add tag';
  add.setAttribute('aria-label', 'Add tag');
  const addTag = () => {
    const tag = input.value.trim();
    if (!tag || tags.includes(tag)) return;
    changePaperTags(paperId, [...tags, tag]);
  };
  add.addEventListener('click', addTag);
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter') {
      e.preventDefault();
      addTag();
    }
    if (e.key === 'Escape') loadPapersList();
  });
  addRow.append(input, add);
  editor.append(editorTop, addRow);
  cell.replaceChildren(editor);
  input.focus();
}

async function changePaperTags(paperId, tags) {
  const editor = document.querySelector('.paper-tags-cell[data-paper-id="' + CSS.escape(paperId) + '"] .tag-editor');
  if (editor) editor.classList.add('saving');
  try {
    const updated = await updatePaperMetadata(paperId, { tags });
    papersById.set(paperId, updated);
    setPaperImportStatus('Tags updated.', 'ok');
    const activeFilter = dom.papersTagFilter ? dom.papersTagFilter.value.trim() : '';
    if (activeFilter && !updated.tags.includes(activeFilter)) {
      await loadPapersList();
    } else {
      editPaperTags(paperId);
    }
  } catch (e) {
    setPaperImportStatus('Tag update failed: ' + e.message, 'error');
    if (editor) editor.classList.remove('saving');
  }
}

function escapeJs(value) {
  return String(value || '').replace(/\\/g, '\\\\').replace(/'/g, "\\'");
}

function renderPaperMarkdown(text) {
  const lines = (text || '').replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const blocks = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) { i++; continue; }

    const fence = line.match(/^```(\w+)?\s*$/);
    if (fence) {
      const lang = fence[1] || '';
      const code = [];
      i++;
      while (i < lines.length && !/^```\s*$/.test(lines[i])) {
        code.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      blocks.push('<pre class="md-code"><code data-lang="' + escapeHtml(lang) + '">' + escapeHtml(code.join('\n')) + '</code></pre>');
      continue;
    }

    if (/^\|.+\|$/.test(line) && i + 1 < lines.length && /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i + 1])) {
      const rows = [line];
      i += 2;
      while (i < lines.length && /^\|.+\|$/.test(lines[i])) {
        rows.push(lines[i]);
        i++;
      }
      blocks.push(renderMarkdownTable(rows));
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const level = Math.min(heading[1].length + 1, 6);
      blocks.push('<h' + level + '>' + renderInlineMarkdown(heading[2].trim()) + '</h' + level + '>');
      i++;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quoted = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoted.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push('<blockquote>' + renderInlineMarkdown(quoted.join('\n')) + '</blockquote>');
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const list = collectMarkdownListItems(lines, i, /^\s*[-*+]\s+/, /^\s*[-*+]\s+/);
      blocks.push('<ul>' + list.items.join('') + '</ul>');
      i = list.nextIndex;
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const list = collectMarkdownListItems(lines, i, /^\s*(\d+)\.\s+/, /^\s*\d+\.\s+/);
      const start = list.startNumber && list.startNumber !== '1'
        ? ' start="' + escapeHtml(list.startNumber) + '"'
        : '';
      blocks.push('<ol' + start + '>' + list.items.join('') + '</ol>');
      i = list.nextIndex;
      continue;
    }

    if (/^---+$/.test(line.trim())) {
      blocks.push('<hr>');
      i++;
      continue;
    }

    const para = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^```/.test(lines[i]) &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*(>|[-*+]|\d+\.)\s+/.test(lines[i]) &&
      !(/^\|.+\|$/.test(lines[i]) && i + 1 < lines.length && /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i + 1]))
    ) {
      para.push(lines[i]);
      i++;
    }
    blocks.push('<p>' + renderInlineMarkdown(para.join('\n')) + '</p>');
  }
  return blocks.join('\n');
}

function renderMarkdownTable(rows) {
  const split = row => row.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map(cell => cell.trim());
  const header = split(rows[0]);
  const body = rows.slice(1).map(split);
  return '<div class="md-table-wrap"><table><thead><tr>' +
    header.map(cell => '<th>' + renderInlineMarkdown(cell) + '</th>').join('') +
    '</tr></thead><tbody>' +
    body.map(row => '<tr>' + row.map(cell => '<td>' + renderInlineMarkdown(cell) + '</td>').join('') + '</tr>').join('') +
    '</tbody></table></div>';
}

function renderInlineMarkdown(text) {
  const protectedMath = protectMathSegments(text || '');
  let html = escapeHtml(protectedMath.text);
  html = html.replace(/!\[([^\]]*)\]\((https?:\/\/[^)\s]+|data:image\/[^)\s]+)\)/g, '<img src="$2" alt="$1">');
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/\*([^*]+)\*/g, '<em>$1</em>');
  html = html.replace(/\n/g, '<br>');
  protectedMath.math.forEach(item => {
    html = html.split(item.token).join(renderMathSource(item.value));
  });
  return html;
}

function showPaperContent(paperId) {
  fetch('/api/research/papers/' + encodeURIComponent(paperId) + '/content')
    .then(r => r.json())
    .then(data => {
      const p = data.paper || {};
      openPaperReader(p, data);
    })
    .catch(() => setPaperImportStatus('Failed to load paper content.', 'error'));
}

function openPaperReader(paper, data) {
  const content = data.content || '';
  const chunkCount = data.chunk_count || 0;
  const contentState = data.content_state || 'available';
  const fileType = (data.file_type || '').toLowerCase();
  const fileUrl = data.file_url || '';
  const isPdf = fileType === 'pdf' && fileUrl;
  dom.papersListView.classList.add('hidden');
  dom.paperReaderView.classList.remove('hidden');
  dom.paperReaderView.classList.toggle('pdf-mode', !!isPdf);
  dom.paperReaderTitle.textContent = paper.title || 'Untitled';
  const meta = [];
  if (paper.authors && paper.authors.length) meta.push(paper.authors.join(', '));
  if (paper.year) meta.push(String(paper.year));
  if (paper.venue) meta.push(paper.venue);
  if (paper.collection) meta.push(paper.collection);
  if (chunkCount) meta.push(chunkCount + ' chunks');
  dom.paperReaderMeta.textContent = meta.join(' · ');

  let html = '';
  if (paper.arxiv_id || paper.doi || paper.tags && paper.tags.length) {
    html += '<div class="paper-reader-facts">';
    if (paper.arxiv_id) html += '<span>arXiv: ' + escapeHtml(paper.arxiv_id) + '</span>';
    if (paper.doi) html += '<span>DOI: ' + escapeHtml(paper.doi) + '</span>';
    (paper.tags || []).forEach(tag => { html += '<span>' + escapeHtml(tag) + '</span>'; });
    html += '</div>';
  }
  if (paper.notes_summary) {
    html += '<section><h3>Notes</h3><p>' + escapeHtml(paper.notes_summary) + '</p></section>';
  }
  if (contentState === 'out_of_sync') {
    html += '<div class="paper-source-warning">The paper file has changed, but its search index still points to the previous source. The current file is shown below; old indexed text is not displayed.</div>';
  } else if (contentState === 'missing_source') {
    html += '<div class="paper-source-warning error">The paper source file is missing. Stored index text is not displayed because it may be stale.</div>';
  } else if (contentState === 'not_indexed') {
    html += '<div class="paper-source-warning">The current paper file has not been indexed yet.</div>';
  } else if (contentState === 'unavailable') {
    html += '<div class="paper-source-warning error">The paper content state could not be verified.</div>';
  }
  if (isPdf) {
    html += '<iframe class="paper-pdf-frame" src="' + escapeHtml(fileUrl) + '#view=FitH"></iframe>';
  } else if (content) {
    html += '<section class="md-doc">' + renderPaperMarkdown(content) + '</section>';
  } else {
    html += '<p class="empty-note">No readable content is available for this paper.</p>';
  }
  dom.paperReaderBody.innerHTML = html;
  typesetMath(dom.paperReaderBody);
  dom.paperReaderView.scrollTop = 0;
}

function closePaperReader() {
  if (!dom.papersListView || !dom.paperReaderView) return;
  dom.paperReaderView.classList.add('hidden');
  dom.papersListView.classList.remove('hidden');
}

async function deletePaper(paperId) {
  if (!paperId) return;
  if (!confirm('Delete this paper from the library?')) return;
  try {
    const resp = await fetch('/api/research/papers/' + encodeURIComponent(paperId), { method: 'DELETE' });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || 'Delete failed');
    closeDrawer();
    closePaperReader();
    await loadPaperCollections();
    await loadPapersList();
    setPaperImportStatus('Paper deleted.', 'ok');
  } catch (e) {
    setPaperImportStatus('Delete failed: ' + e.message, 'error');
  }
}

// ── Research Watcher ─────────────────────────────────────────
function formatWatcherDateTime(value, timezone) {
  if (!value) return 'not set';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  const options = {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  };
  if (timezone && !['local', 'system'].includes(String(timezone).toLowerCase())) {
    options.timeZone = timezone;
  }
  try {
    return new Intl.DateTimeFormat(undefined, options).format(date);
  } catch {
    return new Intl.DateTimeFormat(undefined, {
      year: 'numeric',
      month: 'short',
      day: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      hourCycle: 'h23',
    }).format(date);
  }
}

function setWatcherStatus(el, message, kind) {
  if (!el) return;
  el.textContent = message || '';
  el.className = 'watcher-form-status' + (kind ? ' ' + kind : '');
}

async function watcherRequest(url, options = {}) {
  const request = { ...options };
  request.headers = { ...(options.headers || {}) };
  if (options.body && typeof options.body !== 'string') {
    request.headers['Content-Type'] = 'application/json';
    request.body = JSON.stringify(options.body);
  }
  const response = await fetch(url, request);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || 'Request failed');
  return data;
}

async function loadWatcherDashboard() {
  try {
    watcherDashboard = await watcherRequest(watcherDashboardUrl());
    lastWatcherDashboardSignature = dataSignature(watcherDashboard);
    renderWatcherDashboard();
  } catch (error) {
    setWatcherStatus(dom.monitorFormStatus, 'Could not load Watcher: ' + error.message, 'error');
  }
}

function watcherDashboardUrl() {
  return '/api/research/watcher/dashboard';
}

async function syncWatcherDashboardIfChanged() {
  if (watcherAutoSyncInFlight || currentPage !== 'watcher') return;
  watcherAutoSyncInFlight = true;
  try {
    const nextDashboard = await watcherRequest(watcherDashboardUrl());
    const nextSignature = dataSignature(nextDashboard);
    if (nextSignature === lastWatcherDashboardSignature) return;
    watcherDashboard = nextDashboard;
    lastWatcherDashboardSignature = nextSignature;
    renderWatcherDashboard();
  } catch (error) {
    console.warn('Watcher auto sync failed', error);
  } finally {
    watcherAutoSyncInFlight = false;
  }
}

function renderWatcherDashboard() {
  renderMonitorCards();
  renderDailyTasks();
  renderWatcherReports();
  const pending = (watcherDashboard.daily_tasks || []).filter(task => task.status !== 'completed').length;
  if (dom.watcherBadge) {
    dom.watcherBadge.textContent = String(pending);
    dom.watcherBadge.style.display = pending ? '' : 'none';
  }
}

function renderMonitorCards() {
  if (!dom.monitorTaskCards) return;
  const tasks = watcherDashboard.monitor_tasks || [];
  if (!tasks.length) {
    dom.monitorTaskCards.innerHTML = '<div class="watcher-empty">No monitoring tasks yet. Ask the agent in a conversation to create one.</div>';
    return;
  }
  dom.monitorTaskCards.innerHTML = tasks.map(task => {
    const execution = task.execution || {};
    const executionState = String(execution.status || '');
    const state = escapeHtml(
      ['queued', 'running', 'retry_wait', 'failed'].includes(executionState)
        ? executionState
        : (task.last_status || 'never')
    );
    const schedule = task.schedule_kind === 'weekly'
      ? 'Weekly · day ' + (Number(task.weekday) + 1)
      : 'Daily';
    const ingestPolicy = task.auto_ingest
      ? 'Auto-ingest · classify each paper on ingest'
      : 'Review candidates only';
    const coverageStart = formatWatcherDateTime(task.cursor_at || task.start_at || '', task.timezone);
    const nextRun = task.next_run_at ? formatWatcherDateTime(task.next_run_at, task.timezone) : '';
    const retryAt = execution.next_retry_at ? formatWatcherDateTime(execution.next_retry_at, task.timezone) : '';
    const executionMeta = execution.execution_id
      ? '<br>Execution ' + escapeHtml(execution.status || 'queued') +
        ' · attempt ' + escapeHtml(String(execution.attempts || 0)) + '/' +
        escapeHtml(String(execution.max_attempts || 0)) +
        (retryAt ? ' · retry ' + escapeHtml(retryAt) : '') +
        (execution.last_error ? '<br><span class="background-run-error">' + escapeHtml(execution.last_error) + '</span>' : '')
      : '';
    return '<article class="watcher-card' + (task.enabled ? '' : ' disabled') + '" data-monitor-id="' + escapeHtml(task.task_id) + '">' +
      '<div class="watcher-card-header"><h3>' + escapeHtml(task.title) + '</h3>' +
      '<span class="watcher-card-state ' + state + '">' + state + '</span></div>' +
      '<div class="watcher-card-meta">' + escapeHtml(schedule) + ' at ' + escapeHtml(task.schedule_time) +
      ' · ' + escapeHtml(task.timezone) +
      (nextRun ? '<br>Next run ' + escapeHtml(nextRun) : '') +
      executionMeta +
      '<br>Coverage since ' + escapeHtml(coverageStart) +
      '<br>' + ingestPolicy + '<br>' + (task.target_urls || []).map(escapeHtml).join('<br>') + '</div>' +
      '<div class="watcher-card-prompt">' + escapeHtml(task.prompt) + '</div>' +
      (task.last_summary ? '<div class="watcher-card-summary">' + escapeHtml(task.last_summary) + '</div>' : '') +
      '<div class="watcher-card-actions">' +
      '<button data-monitor-action="run">Run now</button>' +
      '<button data-monitor-action="toggle">' + (task.enabled ? 'Pause' : 'Enable') + '</button>' +
      '<button class="danger" data-monitor-action="delete">Delete</button>' +
      '</div></article>';
  }).join('');
}

async function handleMonitorCardClick(event) {
  const button = event.target.closest('[data-monitor-action]');
  const card = event.target.closest('[data-monitor-id]');
  if (!button || !card) return;
  const taskId = card.dataset.monitorId;
  const task = (watcherDashboard.monitor_tasks || []).find(item => item.task_id === taskId);
  if (!task) return;
  try {
    if (button.dataset.monitorAction === 'run') {
      await watcherRequest('/api/research/watcher/tasks/' + encodeURIComponent(taskId) + '/run', { method: 'POST' });
      button.textContent = 'Queued';
    } else if (button.dataset.monitorAction === 'toggle') {
      await watcherRequest('/api/research/watcher/tasks/' + encodeURIComponent(taskId), {
        method: 'PATCH',
        body: { enabled: !task.enabled },
      });
      await loadWatcherDashboard();
    } else if (button.dataset.monitorAction === 'delete') {
      if (!confirm('Delete this monitor and its schedule?')) return;
      await watcherRequest('/api/research/watcher/tasks/' + encodeURIComponent(taskId), { method: 'DELETE' });
      await loadWatcherDashboard();
    }
  } catch (error) {
    setWatcherStatus(dom.monitorFormStatus, error.message, 'error');
  }
}

function renderDailyTasks() {
  if (!dom.dailyTaskList) return;
  const tasks = watcherDashboard.daily_tasks || [];
  if (!tasks.length) {
    dom.dailyTaskList.innerHTML = '<div class="watcher-empty">No daily tasks yet.</div>';
    return;
  }
  dom.dailyTaskList.innerHTML = tasks.map(task =>
    '<div class="daily-task-row ' + escapeHtml(task.status) + '" data-daily-task-id="' + escapeHtml(task.task_id) + '">' +
    '<input type="checkbox" data-daily-action="toggle" aria-label="Mark task complete"' + (task.status === 'completed' ? ' checked' : '') + '>' +
    '<span class="daily-task-title">' + escapeHtml(task.title) + '</span>' +
    '<button class="daily-task-delete" data-daily-action="delete" title="Delete">×</button></div>'
  ).join('');
}

async function submitDailyTask(event) {
  event.preventDefault();
  try {
    await watcherRequest('/api/research/watcher/daily-tasks', {
      method: 'POST',
      body: {
        title: dom.dailyTaskTitle.value.trim(),
      },
    });
    dom.dailyTaskTitle.value = '';
    await loadWatcherDashboard();
  } catch (error) {
    alert(error.message);
  }
}

async function handleDailyTaskClick(event) {
  const target = event.target.closest('[data-daily-action]');
  const row = event.target.closest('[data-daily-task-id]');
  if (!target || !row) return;
  const taskId = row.dataset.dailyTaskId;
  try {
    if (target.dataset.dailyAction === 'toggle') {
      await watcherRequest('/api/research/watcher/daily-tasks/' + encodeURIComponent(taskId), {
        method: 'PATCH',
        body: { status: target.checked ? 'completed' : 'pending' },
      });
    } else {
      await watcherRequest('/api/research/watcher/daily-tasks/' + encodeURIComponent(taskId), { method: 'DELETE' });
    }
    await loadWatcherDashboard();
  } catch (error) {
    alert(error.message);
  }
}

function formatReportPeriod(report) {
  const start = String(report.period_start || '').trim();
  const end = String(report.period_end || '').trim();
  if (!start) return end;
  if (!end || start === end) return start;
  return start + ' → ' + end;
}

function formatReportCompletionDetail(value) {
  const detail = String(value || '').trim();
  if (detail === '本周期暂无可总结记录，未生成报告。') {
    return 'No activity in this period. Report was not generated.';
  }
  return detail;
}

function renderWatcherReports() {
  if (!dom.watcherReportCards) return;
  const reports = watcherDashboard.reports || [];
  const scheduleExecutionRows = (watcherDashboard.report_schedules || [])
    .filter(schedule => {
      const status = String((schedule.execution || {}).status || '');
      const active = ['queued', 'running', 'retry_wait'].includes(status);
      return Boolean(schedule.due_today || schedule.execution_today || active);
    })
    .map(schedule => {
      const savedExecution = schedule.execution || {};
      const savedStatus = String(savedExecution.status || '');
      const savedActive = ['queued', 'running', 'retry_wait'].includes(savedStatus);
      const execution = schedule.execution_today || savedActive ? savedExecution : {};
      const status = String(execution.status || '');
      const retryAt = execution.next_retry_at
        ? formatWatcherDateTime(execution.next_retry_at, schedule.timezone)
        : '';
      const nextRun = schedule.next_run_at
        ? formatWatcherDateTime(schedule.next_run_at, schedule.timezone)
        : '';
      const detail = formatReportCompletionDetail(execution.completion_detail);
      const state = execution.execution_id
        ? (status || 'completed')
        : (schedule.enabled === false ? 'disabled' : 'scheduled');
      const attempts = execution.execution_id
        ? ' · attempt ' + escapeHtml(String(execution.attempts || 0)) + '/' +
          escapeHtml(String(execution.max_attempts || 0))
        : '';
      return '<div class="background-run-row ' + escapeHtml(status || 'scheduled') + '">' +
        '<strong>' + escapeHtml(schedule.report_type || 'report') + '</strong> · ' +
        escapeHtml(state) + attempts +
        (retryAt ? ' · retry ' + escapeHtml(retryAt) : '') +
        (!execution.execution_id && nextRun ? ' · next ' + escapeHtml(nextRun) : '') +
        (detail ? '<span class="background-run-detail">' + escapeHtml(detail) + '</span>' : '') +
        (execution.last_error ? '<span class="background-run-error">' + escapeHtml(execution.last_error) + '</span>' : '') +
        '</div>';
    }).join('');
  const scheduleExecutions = scheduleExecutionRows
    ? '<div class="report-run-status-list">' + scheduleExecutionRows + '</div>'
    : '';
  const reportCards = reports.length ? reports.map(report =>
    '<article class="watcher-card report-card" data-report-id="' + escapeHtml(report.report_id) + '">' +
    '<button class="report-delete-btn" data-report-action="delete" title="Delete report">×</button>' +
    '<div class="report-type">' + escapeHtml(report.report_type) + '</div>' +
    '<div class="watcher-card-header"><h3>' + escapeHtml(report.title) + '</h3></div>' +
    '<div class="watcher-card-meta">' + escapeHtml(formatReportPeriod(report)) + '</div>' +
    '<div class="watcher-card-summary">' + escapeHtml(report.content) + '</div></article>'
  ).join('') : '<div class="watcher-empty">No reports yet.</div>';
  dom.watcherReportCards.innerHTML = scheduleExecutions + reportCards;
}

async function handleWatcherReportClick(event) {
  const card = event.target.closest('[data-report-id]');
  if (!card) return;
  if (event.target.closest('[data-report-action="delete"]')) {
    event.stopPropagation();
    await deleteWatcherReport(card.dataset.reportId);
    return;
  }
  const report = (watcherDashboard.reports || []).find(item => item.report_id === card.dataset.reportId);
  if (!report) return;
  openDrawer(
    '<button class="report-delete-btn drawer-report-delete" data-drawer-report-delete="' + escapeHtml(report.report_id) + '" title="Delete report">×</button>' +
    '<div class="report-type">' + escapeHtml(report.report_type) + '</div>' +
    '<h3>' + escapeHtml(report.title) + '</h3>' +
    '<div class="watcher-card-meta">' + escapeHtml(formatReportPeriod(report)) + '</div>' +
    '<div class="md-doc">' + renderPaperMarkdown(report.content) + '</div>'
  );
}

async function deleteWatcherReport(reportId) {
  if (!reportId) return;
  if (!confirm('Delete this report?')) return;
  try {
    await watcherRequest('/api/research/watcher/reports/' + encodeURIComponent(reportId), { method: 'DELETE' });
    closeDrawer();
    await loadWatcherDashboard();
    setWatcherStatus(dom.reportGenerateStatus, 'Report deleted.', 'ok');
  } catch (error) {
    setWatcherStatus(dom.reportGenerateStatus, error.message, 'error');
  }
}

document.addEventListener('click', event => {
  if (openPaperCollectionPickerId && !event.target.closest('.paper-collection-picker')) {
    closePaperCollectionPicker();
  }
  const button = event.target.closest('[data-drawer-report-delete]');
  if (!button) return;
  deleteWatcherReport(button.dataset.drawerReportDelete);
});

// ── Research Workflows ──────────────────────────────────────
async function loadWorkflowDashboard() {
  try {
    const [dashboard] = await Promise.all([
      watcherRequest('/api/research/workflows'),
      loadWorkflowCollections(),
    ]);
    workflowDashboard = dashboard;
    lastWorkflowDashboardSignature = dataSignature(workflowDashboard);
    renderWorkflowDashboard();
  } catch (error) {
    setWatcherStatus(dom.workflowStatus, 'Could not load Workflows: ' + error.message, 'error');
  }
}

async function syncWorkflowDashboardIfChanged() {
  if (workflowAutoSyncInFlight || currentPage !== 'workflows') return;
  workflowAutoSyncInFlight = true;
  try {
    const [nextDashboard, collectionsData] = await Promise.all([
      watcherRequest('/api/research/workflows'),
      watcherRequest('/api/research/papers/collections'),
    ]);
    const nextCollections = collectionsData.collections || [];
    const nextSignature = dataSignature(nextDashboard);
    const nextCollectionsSignature = dataSignature(nextCollections);
    if (
      nextSignature === lastWorkflowDashboardSignature &&
      nextCollectionsSignature === lastPaperCollectionsSignature
    ) {
      return;
    }
    workflowDashboard = nextDashboard;
    paperCollections = nextCollections;
    lastWorkflowDashboardSignature = nextSignature;
    lastPaperCollectionsSignature = nextCollectionsSignature;
    renderWorkflowDashboard();
  } catch (error) {
    console.warn('Workflow auto sync failed', error);
  } finally {
    workflowAutoSyncInFlight = false;
  }
}

function renderWorkflowDashboard() {
  const showingDeepResearch = activeWorkflowTemplateId === 'deepresearch';
  if (dom.workflowCatalogView) dom.workflowCatalogView.classList.toggle('hidden', showingDeepResearch);
  if (dom.deepResearchView) dom.deepResearchView.classList.toggle('hidden', !showingDeepResearch);
  renderWorkflowTemplates();
  renderWorkflowCollectionOptions(dom.deepResearchCollection ? dom.deepResearchCollection.value : '');
  if (showingDeepResearch) renderWorkflowRuns();
}

function renderWorkflowTemplates() {
  if (!dom.workflowTemplateList) return;
  const templates = workflowDashboard.templates || [];
  if (!templates.length) {
    dom.workflowTemplateList.innerHTML = '<div class="watcher-empty">No workflows available.</div>';
    return;
  }
  dom.workflowTemplateList.innerHTML = templates.map(template => {
    const templateId = template.template_id || '';
    return '<button class="workflow-template-row" type="button" data-workflow-template-id="' + escapeHtml(templateId) + '">' +
      '<span class="workflow-template-main">' +
      '<span class="workflow-template-title">' + escapeHtml(template.title || templateId || 'Untitled') + '</span>' +
      '</span>' +
      '<span class="workflow-template-state">Available</span>' +
      '<span class="workflow-template-enter" aria-hidden="true">›</span>' +
      '</button>';
  }).join('');
}

function openWorkflowTemplate(templateId) {
  if (templateId !== 'deepresearch') return;
  activeWorkflowTemplateId = templateId;
  renderWorkflowDashboard();
}

function showWorkflowCatalog() {
  activeWorkflowTemplateId = '';
  renderWorkflowDashboard();
}

async function loadWorkflowCollections() {
  if (!dom.deepResearchCollection) return;
  try {
    const data = await watcherRequest('/api/research/papers/collections');
    paperCollections = data.collections || [];
    lastPaperCollectionsSignature = dataSignature(paperCollections);
  } catch (error) {
    console.warn('Failed to load workflow collections', error);
  }
  renderWorkflowCollectionOptions(dom.deepResearchCollection.value);
}

function renderWorkflowCollectionOptions(selectedId) {
  if (!dom.deepResearchCollection) return;
  const availableIds = new Set([''].concat(paperCollections.map(collection => collection.collection_id)));
  const nextSelectedId = availableIds.has(selectedId || '') ? (selectedId || '') : '';
  let html = '<option value="">All collections</option>';
  html += orderedPaperCollections().map(({ collection, depth }) =>
    '<option value="' + escapeHtml(collection.collection_id) + '"' +
    (collection.collection_id === nextSelectedId ? ' selected' : '') +
    ' title="' + escapeHtml(collection.path) + '">' +
    escapeHtml(collectionOptionLabel(collection, depth)) + '</option>'
  ).join('');
  dom.deepResearchCollection.innerHTML = html;
  dom.deepResearchCollection.value = nextSelectedId;
}

function renderWorkflowRuns() {
  if (!dom.workflowRunCards) return;
  const runs = workflowDashboard.runs || [];
  if (!runs.length) {
    dom.workflowRunCards.innerHTML = '<div class="watcher-empty">No Deep Research runs yet.</div>';
    return;
  }
  dom.workflowRunCards.innerHTML = runs.map(run => {
    const execution = run.execution || {};
    const executionStatus = String(execution.status || '');
    const rawStatus = ['queued', 'running', 'retry_wait', 'failed'].includes(executionStatus)
      ? executionStatus
      : (run.status || 'queued');
    const status = escapeHtml(rawStatus);
    const title = escapeHtml(run.objective || 'Untitled research');
    const created = (run.created_at || '').slice(0, 19).replace('T', ' ');
    const phases = (run.phases || []).map(phase =>
      '<span class="workflow-phase-dot ' + escapeHtml(phase.status || 'pending') + '" title="' +
      escapeHtml(phase.name + ': ' + phase.status) + '"></span>'
    ).join('');
    const counts = [
      (run.tasks || []).length + ' tasks',
      (run.claims || []).length + ' claims',
      (run.evidence || []).length + ' evidence',
    ].join(' · ');
    const retryAt = execution.next_retry_at
      ? formatWatcherDateTime(execution.next_retry_at, '')
      : '';
    const executionMeta = execution.execution_id
      ? '<div class="background-run-row ' + status + '">Execution ' +
        escapeHtml(execution.status || 'queued') + ' · attempt ' +
        escapeHtml(String(execution.attempts || 0)) + '/' +
        escapeHtml(String(execution.max_attempts || 0)) +
        (retryAt ? ' · retry ' + escapeHtml(retryAt) : '') +
        (execution.last_error ? '<span class="background-run-error">' + escapeHtml(execution.last_error) + '</span>' : '') +
        '</div>'
      : '';
    return '<article class="workflow-run-card" data-workflow-run-id="' + escapeHtml(run.run_id) + '">' +
      '<button class="workflow-delete-btn" data-workflow-action="delete" title="Delete run">×</button>' +
      '<div class="workflow-run-top"><h3>' + title + '</h3>' +
      '<span class="workflow-status ' + status + '">' + status + '</span></div>' +
      '<div class="workflow-run-meta">' + escapeHtml(run.mode || 'deepresearch') + ' · ' +
      escapeHtml(created || 'queued') + '<br>' + escapeHtml(counts) + '</div>' +
      executionMeta +
      '<div class="workflow-phase-strip">' + phases + '</div>' +
      (run.summary ? '<div class="workflow-run-summary">' + escapeHtml(run.summary) + '</div>' : '') +
      '</article>';
  }).join('');
}

async function submitDeepResearchRun(event) {
  event.preventDefault();
  const objective = dom.deepResearchObjective.value.trim();
  if (!objective) {
    setWatcherStatus(dom.workflowStatus, 'Research question is required.', 'error');
    return;
  }
  const submit = dom.deepResearchForm.querySelector('button[type="submit"]');
  submit.disabled = true;
  setWatcherStatus(dom.workflowStatus, 'Queueing Deep Research...', '');
  try {
    const collectionId = dom.deepResearchCollection ? dom.deepResearchCollection.value : '';
    const collection = collectionId ? (collectionById(collectionId) || {}).path || '' : '';
    await watcherRequest('/api/research/workflows/deepresearch/runs', {
      method: 'POST',
      body: {
        objective,
        mode: dom.deepResearchMode.value,
        collection_id: collectionId,
        collection,
        autostart: true,
      },
    });
    dom.deepResearchObjective.value = '';
    setWatcherStatus(dom.workflowStatus, 'Deep Research queued.', 'ok');
    await loadWorkflowDashboard();
    activeWorkflowTemplateId = 'deepresearch';
    renderWorkflowDashboard();
  } catch (error) {
    setWatcherStatus(dom.workflowStatus, error.message, 'error');
  } finally {
    submit.disabled = false;
  }
}

async function handleWorkflowRunClick(event) {
  const card = event.target.closest('[data-workflow-run-id]');
  if (!card) return;
  const runId = card.dataset.workflowRunId;
  if (event.target.closest('[data-workflow-action="delete"]')) {
    event.stopPropagation();
    await deleteWorkflowRun(runId);
    return;
  }
  await openWorkflowRun(runId);
}

async function openWorkflowRun(runId) {
  try {
    const run = await watcherRequest('/api/research/workflows/deepresearch/runs/' + encodeURIComponent(runId));
    const facts = [
      run.status || 'queued',
      run.mode || 'deepresearch',
      (run.tasks || []).length + ' tasks',
      (run.claims || []).length + ' claims',
      (run.evidence || []).length + ' evidence',
      (run.verifications || []).length + ' checks',
    ].map(item => '<span>' + escapeHtml(item) + '</span>').join('');
    const tasks = (run.tasks || []).slice(0, 12).map(task =>
      '<div class="workflow-detail-item"><strong>' + escapeHtml(task.task_id || '') + '</strong> · ' +
      escapeHtml(task.status || 'pending') + '<br>' + escapeHtml(task.question || '') +
      (task.summary ? '<br><span class="muted">' + escapeHtml(task.summary) + '</span>' : '') + '</div>'
    ).join('');
    const claims = (run.claims || []).slice(0, 12).map(claim =>
      '<div class="workflow-detail-item"><strong>' + escapeHtml(claim.claim_type || 'claim') + '</strong> · ' +
      escapeHtml(claim.status || 'open') + '<br>' + escapeHtml(claim.revised_claim || claim.statement || '') + '</div>'
    ).join('');
    const report = run.final_report
      ? '<h3>Report</h3><div class="md-doc">' + renderPaperMarkdown(run.final_report) + '</div>'
      : '<h3>Report</h3><div class="watcher-empty">Report not saved yet.</div>';
    openDrawer(
      '<h3>' + escapeHtml(run.objective || 'Deep Research') + '</h3>' +
      '<div class="workflow-detail-facts">' + facts + '</div>' +
      (run.summary ? '<p class="watcher-card-summary">' + escapeHtml(run.summary) + '</p>' : '') +
      '<h3>Tasks</h3><div class="workflow-detail-list">' + (tasks || '<div class="watcher-empty">No tasks saved yet.</div>') + '</div>' +
      '<h3>Claims</h3><div class="workflow-detail-list">' + (claims || '<div class="watcher-empty">No claims saved yet.</div>') + '</div>' +
      report
    );
  } catch (error) {
    setWatcherStatus(dom.workflowStatus, error.message, 'error');
  }
}

async function deleteWorkflowRun(runId) {
  if (!runId) return;
  if (!confirm('Delete this Deep Research run?')) return;
  try {
    await watcherRequest('/api/research/workflows/deepresearch/runs/' + encodeURIComponent(runId), {
      method: 'DELETE',
    });
    closeDrawer();
    await loadWorkflowDashboard();
    setWatcherStatus(dom.workflowStatus, 'Run deleted.', 'ok');
  } catch (error) {
    setWatcherStatus(dom.workflowStatus, error.message, 'error');
  }
}

// ── Upload ────────────────────────────────────────────────────
function handleFileUpload(file) {
  if (!file) return;
  const form = new FormData();
  form.append('file', file);
  const cid = currentChatId || genId();
  if (!chats.has(cid)) ensureChat(cid);
  if (cid !== currentChatId) switchChat(cid);
  appendMessage('user', '📎 Uploaded: ' + file.name, cid);
  fetch('/api/upload', { method: 'POST', body: form })
    .then(r => r.json())
    .then(data => {
      appendMessage('system', 'File uploaded: ' + (data.filename || file.name), cid);
    })
    .catch(e => {
      appendMessage('error', 'Upload failed: ' + e.message, cid);
    });
}

// ── Event Listeners ───────────────────────────────────────────
dom.sendBtn.addEventListener('click', sendMessage);
dom.newChatBtn.addEventListener('click', () => {
  if (currentPage !== 'chats') switchPage('chats');
  currentChatId = null;
  $$('.chat-item').forEach(el => el.classList.remove('active'));
  renderMessages({ forceScroll: true });
  saveLocal();
});

if (dom.papersRefreshBtn) dom.papersRefreshBtn.addEventListener('click', loadPaperLibrary);
if (dom.papersTagFilter) dom.papersTagFilter.addEventListener('input', () => loadPapersList());
if (dom.paperImportFile) dom.paperImportFile.addEventListener('change', () => {
  const files = Array.from(dom.paperImportFile.files || []);
  if (!files.length) {
    dom.paperImportFileName.textContent = 'PDF or Markdown files';
  } else if (files.length === 1) {
    dom.paperImportFileName.textContent = files[0].name;
  } else {
    dom.paperImportFileName.textContent = files.length + ' files selected';
  }
});
if (dom.paperImportForm) dom.paperImportForm.addEventListener('submit', importPaperFile);
if (dom.createCollectionBtn) dom.createCollectionBtn.addEventListener('click', createPaperCollection);
if (dom.moveCollectionBtn) dom.moveCollectionBtn.addEventListener('click', moveCurrentCollection);
if (dom.deleteCollectionBtn) dom.deleteCollectionBtn.addEventListener('click', deleteCurrentCollection);
if (dom.paperReaderBackBtn) dom.paperReaderBackBtn.addEventListener('click', closePaperReader);
if (dom.watcherRefreshBtn) dom.watcherRefreshBtn.addEventListener('click', loadWatcherDashboard);
if (dom.monitorTaskCards) dom.monitorTaskCards.addEventListener('click', handleMonitorCardClick);
if (dom.dailyTaskForm) dom.dailyTaskForm.addEventListener('submit', submitDailyTask);
if (dom.dailyTaskList) dom.dailyTaskList.addEventListener('click', handleDailyTaskClick);
if (dom.watcherReportCards) dom.watcherReportCards.addEventListener('click', handleWatcherReportClick);
if (dom.workflowRefreshBtn) dom.workflowRefreshBtn.addEventListener('click', loadWorkflowDashboard);
if (dom.workflowTemplateList) dom.workflowTemplateList.addEventListener('click', event => {
  const row = event.target.closest('[data-workflow-template-id]');
  if (!row) return;
  openWorkflowTemplate(row.dataset.workflowTemplateId || '');
});
if (dom.workflowBackBtn) dom.workflowBackBtn.addEventListener('click', showWorkflowCatalog);
if (dom.deepResearchForm) dom.deepResearchForm.addEventListener('submit', submitDeepResearchRun);
if (dom.workflowRunCards) dom.workflowRunCards.addEventListener('click', handleWorkflowRunClick);

dom.inputBox.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey && !inputComposing && !e.isComposing) {
    e.preventDefault();
    sendMessage();
  }
});

dom.inputBox.addEventListener('compositionstart', () => { inputComposing = true; });
dom.inputBox.addEventListener('compositionend', () => { inputComposing = false; });
dom.inputBox.addEventListener('input', autoResizeInput);

// Drag & drop upload
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file) handleFileUpload(file);
});

// Close drawer on Escape
document.addEventListener('keydown', e => {
  if (e.key !== 'Escape') return;
  if (openPaperCollectionPickerId) {
    closePaperCollectionPicker();
    return;
  }
  if (drawerOpen) closeDrawer();
});

function syncCurrentPageIfVisible() {
  if (document.hidden) return;
  if (currentPage === 'papers') {
    syncPaperLibraryIfChanged();
  } else if (currentPage === 'watcher') {
    syncWatcherDashboardIfChanged();
  } else if (currentPage === 'workflows') {
    syncWorkflowDashboardIfChanged();
  }
}

setInterval(syncCurrentPageIfVisible, AUTO_SYNC_INTERVAL_MS);
document.addEventListener('visibilitychange', syncCurrentPageIfVisible);

// ── Init ──────────────────────────────────────────────────────
const saved = loadLocal();
if (saved.length > 0) {
  saved.forEach(s => {
    const label = sanitizeChatTitle(s.label) || fallbackChatTitle(s.id);
    chats.set(s.id, { messages: [], label, sessionKey: s.sessionKey || chatSessionKey(s.id) });
    addChatItem(s.id, label);
  });
}

connect();
loadWatcherDashboard();
switchPage('chats', { home: true, save: false });
