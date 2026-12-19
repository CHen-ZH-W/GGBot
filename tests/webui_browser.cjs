/* Offline browser regressions. Set GGBOT_PLAYWRIGHT_MODULE to an installed
 * Playwright package; no provider, server, network or user workspace is used. */
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');
const { chromium } = require(process.env.GGBOT_PLAYWRIGHT_MODULE || require.resolve('playwright', { paths: [path.resolve(__dirname, '../frontend')] }));
const screenshots = process.env.GGBOT_SCREENSHOTS || fs.mkdtempSync(path.join(require('node:os').tmpdir(), 'ggbot-webui-'));
fs.mkdirSync(screenshots, { recursive: true });
const root = path.resolve(__dirname, '../ggbot/channels/webui/static');

(async () => {
  const browser = await chromium.launch({ headless: true, args: ['--no-sandbox'] });
  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    let signedIn = false;
    const historyRequests = [];
    const sent = [];
    const paperRequests = [];
    const paperMoves = [];
    const collections = [{ collection_id: 'reading', name: 'Reading', path: 'Reading', parent_id: '' }];
    const papers = Array.from({ length: 24 }, (_, index) => ({
      paper_id: 'paper-' + index, title: 'Paper ' + (index + 1), year: 2024 - index,
      authors: ['Author ' + index], tags: [], collection_id: '', extra: {},
    }));
    const sourceA = { title: 'First paper', location: 'p. 4', excerpt: 'Passage from the first paper.', url: '/api/research/papers/paper-1/file#page=4' };
    const sourceB = { title: 'Second paper', location: 'Methods', excerpt: 'Different passage.', url: '/api/research/papers/paper-2/file' };
    const history = [{ role: 'user', content: 'Question' }, { role: 'assistant', content: 'Answer [2]', metadata: { citations: { 2: sourceA } }, reasoning: 'hidden-provider-thought' },
      { role: 'assistant', content: 'batch detail', metadata: { background_event: 'paper_batch_completed', presentation: 'collapsed_process_detail' } },
      ...Array.from({ length: 30 }, () => ({ role: 'assistant', content: 'Long historical message '.repeat(20) }))];
    let socket;
    let socketCount = 0;
    let running = false;
    await page.routeWebSocket('**/ws', ws => {
      socket = ws; socketCount++;
      ws.onMessage(message => {
        const data = JSON.parse(message);
        sent.push(data);
        if (data.type === 'attach') ws.send(JSON.stringify({ type: 'system', chat_id: data.chat_id, text: 'Attached.' }));
      });
    });
    await page.route('**/*', async route => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.hostname !== 'ggbot.test') { await route.abort(); return; }
      const respond = (data, status = 200, headers = {}) => route.fulfill({ status, contentType: 'application/json', body: JSON.stringify(data), headers });
      if (url.pathname === '/') return route.fulfill({ contentType: 'text/html', body: fs.readFileSync(path.join(root, 'index.html'), 'utf8') });
      if (url.pathname.startsWith('/static/')) {
        const filename = url.pathname.slice('/static/'.length);
        return route.fulfill({ contentType: filename.endsWith('.js') ? 'text/javascript' : 'text/css', body: fs.readFileSync(path.join(root, filename), 'utf8') });
      }
      if (url.pathname === '/api/auth/status') return respond({ required: true, authenticated: signedIn });
      if (url.pathname === '/api/auth/login') {
        signedIn = request.postDataJSON().token === 'browser-test';
        return respond(signedIn ? { authenticated: true } : { detail: 'Invalid token' }, signedIn ? 200 : 401);
      }
      if (!signedIn) return respond({ detail: 'Authentication required' }, 401);
      if (url.pathname === '/v1/models') return respond({
        default_model: 'deepseek-flash',
        data: [{ id: 'deepseek-flash' }, { id: 'deepseek-v4-pro' }],
      });
      if (url.pathname === '/api/sessions') return respond({ sessions: [
        { session_key: 'webui:one', chat_id: 'one', title: 'One', title_source: 'manual', message_count: 2, active: running },
        { session_key: 'webui:two', chat_id: 'two', title: 'Two', title_source: 'manual', message_count: 2, active: false, model_override: 'deepseek-v4-pro' },
      ] });
      if (url.pathname.endsWith('/messages')) {
        historyRequests.push(url.pathname);
        return respond({ messages: url.pathname.includes('one') ? history : history.slice(0, 2) });
      }
      if (url.pathname === '/api/upload') return respond({ file_id: 'uploaded-file', filename: 'paper.md', size: 5 });
      if (url.pathname.includes('collections')) return respond({ collections });
      if (/^\/api\/research\/papers\/paper-\d+$/.test(url.pathname) && request.method() === 'PATCH') {
        const paper = papers.find(item => item.paper_id === url.pathname.split('/').at(-1));
        Object.assign(paper, request.postDataJSON());
        paperMoves.push(paper.paper_id);
        return respond({ paper });
      }
      if (url.pathname === '/api/research/papers') {
        paperRequests.push(url.search);
        const sorted = [...papers].sort((a, b) => {
          const value = url.searchParams.get('sort_by') === 'title' ? a.title.localeCompare(b.title, undefined, { numeric: true }) : a.year - b.year;
          return url.searchParams.get('sort_direction') === 'asc' ? value : -value;
        });
        const offset = Number(url.searchParams.get('offset') || 0);
        const limit = Number(url.searchParams.get('limit') || 100);
        return respond({ papers: sorted.slice(offset, offset + limit), count: papers.length });
      }
      if (url.pathname.includes('watcher/dashboard')) return respond({ monitor_tasks: [], daily_tasks: [], reports: [], report_schedules: [], runs: [] });
      if (url.pathname === '/api/research/workflows/dashboard') return respond({ templates: [], runs: [] });
      return respond({ templates: [], runs: [] });
    });
    await page.goto('http://ggbot.test');
    await page.locator('#authGate:not(.hidden)').waitFor();
    await page.fill('#authToken', 'wrong');
    await page.locator('#authForm button').click();
    await page.waitForFunction(() => document.querySelector('#authError').textContent === 'Invalid token');
    await page.fill('#authToken', 'browser-test');
    await page.locator('#authForm button').click();
    await page.locator('.chat-item[data-id="one"]').waitFor();
    assert.equal(historyRequests.length, 0, 'reconnect must not prefetch every conversation');
    await page.locator('.chat-item[data-id="one"]').click();
    await page.waitForFunction(() => document.querySelector('#messages').textContent.includes('Answer'));
    assert.equal(historyRequests.length, 1);
    await page.waitForSelector('#modelSelect:enabled');
    assert.equal(await page.inputValue('#modelSelect'), 'default');
    assert.deepEqual(await page.locator('#modelSelect option').allTextContents(), ['deepseek-flash', 'deepseek-v4-pro']);
    assert.equal(await page.getByText('hidden-provider-thought').count(), 0);

    // Exercise the production Markdown renderer through the wire protocol.
    const literal = '`![raw](https://invalid.test/a)`';
    const inline = '![" onerror="window.__injected=1](https://invalid.test/image"onerror="window.__injected=1)';
    const link = '[link](https://invalid.test/"onclick="window.__injected=1)';
    await page.evaluate(() => { window.__injected = 0; });
    const citedText = [inline, link, literal, '$x[1]$', '[2]', '[99]'].join(' ');
    socket.send(JSON.stringify({ type: 'message', chat_id: 'one', done: true, text: citedText, metadata: { citations: { 2: sourceB } } }));
    await page.locator('#messages code').waitFor();
    assert.equal(await page.locator('#messages code').textContent(), '![raw](https://invalid.test/a)');
    assert.equal(await page.locator('#messages [onerror],#messages [onclick]').count(), 0);
    assert.equal(await page.evaluate(() => window.__injected), 0);
    const citations = page.locator('#messages .citation-tag');
    assert.equal(await citations.count(), 2);
    await citations.last().click();
    assert.equal(await page.locator('#drawer.open blockquote').textContent(), sourceB.excerpt);
    assert.equal(await page.locator('#drawer.open a').getAttribute('href'), sourceB.url);
    await page.click('#drawerClose');
    history.push({ role: 'assistant', content: citedText, metadata: { citations: { 2: sourceB } } });
    await page.reload();
    await page.locator('.chat-item[data-id="one"]').click();
    await citations.first().click();
    assert.equal(await page.locator('#drawer.open blockquote').textContent(), sourceA.excerpt);
    await page.click('#drawerClose');
    await citations.last().click();
    assert.equal(await page.locator('#drawer.open blockquote').textContent(), sourceB.excerpt);
    await page.click('#drawerClose');

    await page.evaluate(() => {
      document.querySelector('#messages details').open = true;
      window.__preservedNode = document.querySelector('#messages details');
      document.querySelector('#messages').scrollTop = 300;
    });
    await page.fill('#inputBox', 'unfinished one');
    socket.send(JSON.stringify({ type: 'delta', chat_id: 'one', text: 'stream start' }));
    await page.waitForFunction(() => document.querySelector('#messages').textContent.includes('stream start'));
    assert.deepEqual(await page.evaluate(() => ({
      same: window.__preservedNode === document.querySelector('#messages details'),
      open: document.querySelector('#messages details').open, scroll: document.querySelector('#messages').scrollTop,
    })), { same: true, open: true, scroll: 300 });
    const viewport = page.locator('#messages');
    await viewport.evaluate(el => { el.scrollTop = el.scrollHeight; });
    await viewport.hover();
    await page.mouse.wheel(0, -40);
    await page.waitForFunction(() => {
      const el = document.querySelector('#messages');
      const gap = el.scrollHeight - el.clientHeight - el.scrollTop;
      return gap > 0 && gap < 96;
    });
    const readingAt = await viewport.evaluate(el => el.scrollTop);
    for (let i = 0; i < 8; i++) {
      socket.send(JSON.stringify({ type: 'delta', chat_id: 'one', text: '\n\nstream part ' + i }));
      await page.waitForFunction(i => document.querySelector('#messages').textContent.includes('stream part ' + i), i);
      assert.equal(await viewport.evaluate(el => el.scrollTop), readingAt);
    }
    await viewport.evaluate(el => { el.scrollTop = el.scrollHeight; });
    await page.waitForTimeout(40);
    socket.send(JSON.stringify({ type: 'delta', chat_id: 'one', text: '\n\nback at the end' }));
    await page.waitForFunction(() => {
      const el = document.querySelector('#messages');
      return el.textContent.includes('back at the end') && el.scrollHeight - el.clientHeight - el.scrollTop <= 1;
    });
    await viewport.hover();
    await page.mouse.wheel(0, -35);
    await page.getByRole('button', { name: 'Jump to latest' }).click();
    assert.ok(await viewport.evaluate(el => el.scrollHeight - el.clientHeight - el.scrollTop <= 1));
    await viewport.evaluate(el => { el.scrollTop = 300; });
    await page.locator('.chat-item[data-id="two"]').click();
    await page.waitForFunction(() => document.querySelector('#messages').textContent.includes('Answer'));
    await page.fill('#inputBox', 'unfinished two');
    assert.equal(await page.inputValue('#modelSelect'), 'deepseek-v4-pro');
    await page.locator('.chat-item[data-id="one"]').click();
    assert.equal(await page.inputValue('#inputBox'), 'unfinished one');
    assert.equal(await page.inputValue('#modelSelect'), 'default');
    await page.selectOption('#modelSelect', 'deepseek-v4-pro');
    assert.equal(await page.evaluate(() => document.querySelector('#messages').scrollTop), 300);
    assert.equal(await page.locator('#messages details').evaluate(node => node.open), true);

    await page.evaluate(() => {
      const transfer = new DataTransfer();
      transfer.items.add(new File(['hello'], 'paper.md', { type: 'text/markdown' }));
      document.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer }));
    });
    await page.waitForFunction(() => document.querySelector('#pendingAttachments').textContent.startsWith('📎'));
    await page.fill('#inputBox', 'read the attachment');
    await page.click('#sendBtn');
    await page.waitForTimeout(50);
    assert.deepEqual(sent.filter(item => item.type === 'chat').at(-1).file_ids, ['uploaded-file']);
    assert.equal(sent.filter(item => item.type === 'chat').at(-1).model, 'deepseek-v4-pro');
    assert.equal(await page.locator('#pendingAttachments button').count(), 0);

    await page.click('#newChatBtn');
    assert.equal(await page.inputValue('#modelSelect'), 'default');
    await page.selectOption('#modelSelect', 'deepseek-v4-pro');
    await page.fill('#inputBox', 'draft before dropping a file');
    await page.evaluate(() => {
      const transfer = new DataTransfer();
      transfer.items.add(new File(['hello'], 'draft.md', { type: 'text/markdown' }));
      document.dispatchEvent(new DragEvent('drop', { dataTransfer: transfer }));
    });
    await page.waitForFunction(() => document.querySelector('#pendingAttachments').textContent.startsWith('📎'));
    assert.equal(await page.inputValue('#inputBox'), 'draft before dropping a file');
    assert.equal(await page.inputValue('#modelSelect'), 'deepseek-v4-pro');
    await page.click('#sendBtn');
    await page.click('#newChatBtn');
    assert.equal(await page.inputValue('#inputBox'), '');
    await page.locator('.nav-btn[data-page="papers"]').click();
    await page.waitForFunction(() => document.querySelectorAll('#papersTable tbody tr').length === 10);
    assert.equal(await page.locator('#papersTable tbody tr').first().locator('strong').textContent(), 'Paper 1');
    await page.locator('.papers-pagination button[aria-label="下一页"]').click();
    await page.waitForFunction(() => document.querySelector('#papersTable tbody strong').textContent === 'Paper 11');
    assert.equal(await page.locator('.papers-pagination select').inputValue(), '2');
    await Promise.all([
      page.waitForResponse(response => response.url().includes('/api/research/papers?')),
      page.evaluate(() => document.dispatchEvent(new Event('visibilitychange'))),
    ]);
    assert.equal(await page.locator('.papers-pagination select').inputValue(), '2', 'background refresh retains page');
    await page.locator('.papers-pagination button[aria-label="上一页"]').click();
    await page.waitForFunction(() => document.querySelector('#papersTable tbody strong').textContent === 'Paper 1');
    await page.locator('button[title="Sort by Title"]').click();
    await page.waitForFunction(() => document.querySelector('th.paper-sortable[aria-sort="ascending"]') !== null);
    await page.locator('.papers-pagination button[aria-label="下一页"]').click();
    await page.waitForFunction(() => document.querySelector('#papersTable tbody strong').textContent === 'Paper 11');
    assert.equal(new URLSearchParams(paperRequests.at(-1)).get('sort_by'), 'title');
    assert.equal(new URLSearchParams(paperRequests.at(-1)).get('offset'), '10');
    assert.equal(await page.locator('th[aria-sort="ascending"] button').getAttribute('title'), 'Sort by Title');
    await page.screenshot({ path: path.join(screenshots, 'ggbot-desktop-regression.png'), fullPage: true });
    await page.setViewportSize({ width: 390, height: 844 });
    assert.equal(await page.locator('#sidebar').isVisible(), false);
    await page.click('#sidebarToggle');
    assert.equal(await page.locator('#sidebar').isVisible(), true);
    await page.locator('.nav-btn[data-page="papers"]').click();
    assert.equal(await page.locator('#sidebar').isVisible(), false);
    assert.equal(await page.locator('#page-papers').isVisible(), true);
    await page.locator('#papersTable th').first().scrollIntoViewIfNeeded();
    const mobileGeometry = await page.evaluate(() => {
      const wrapper = document.querySelector('#papersTable');
      wrapper.scrollLeft = 0;
      return {
        viewport: document.documentElement.clientWidth,
        documentWidth: document.documentElement.scrollWidth,
        width: wrapper.clientWidth, scrollWidth: wrapper.scrollWidth,
        headers: Array.from(wrapper.querySelectorAll('th')).filter(th => th.textContent).map(th => {
          const range = document.createRange();
          range.selectNodeContents(th);
          const label = range.getBoundingClientRect();
          const cell = th.getBoundingClientRect();
          return { text: th.textContent, fits: label.left >= cell.left && label.right <= cell.right };
        }),
      };
    });
    assert.ok(mobileGeometry.scrollWidth > mobileGeometry.width, 'narrow paper table scrolls locally');
    assert.equal(mobileGeometry.documentWidth, mobileGeometry.viewport, 'page itself does not overflow horizontally');
    assert.ok(mobileGeometry.headers.every(header => header.fits), JSON.stringify(mobileGeometry.headers));
    await page.screenshot({ path: path.join(screenshots, 'ggbot-mobile-regression.png'), fullPage: true });
    await page.locator('#papersTable').evaluate(node => { node.scrollLeft = node.scrollWidth; });
    await page.locator('#papersTable tbody tr').first().locator('strong').scrollIntoViewIfNeeded();
    await page.locator('#papersTable').evaluate(node => { node.scrollLeft = node.scrollWidth; });
    const reachable = await page.evaluate(() => {
      const wrapper = document.querySelector('#papersTable').getBoundingClientRect();
      const title = document.querySelector('#papersTable tbody td').getBoundingClientRect();
      const button = document.querySelector('#papersTable button[aria-label="Delete paper"]');
      const action = button.getBoundingClientRect();
      return {
        title: title.left >= wrapper.left && title.right <= wrapper.right,
        action: action.left >= title.right && action.right <= wrapper.right &&
          button.contains(document.elementFromPoint(action.x + action.width / 2, action.y + action.height / 2)),
      };
    });
    assert.deepEqual(reachable, { title: true, action: true }, 'title stays visible and rightmost action is reachable');
    await page.screenshot({ path: path.join(screenshots, 'ggbot-mobile-actions-regression.png'), fullPage: true });
    let deletePrompt = false;
    page.once('dialog', async dialog => { deletePrompt = true; await dialog.dismiss(); });
    await page.locator('#papersTable button[aria-label="Delete paper"]').first().click();
    assert.equal(deletePrompt, true, 'rightmost delete button receives pointer clicks');

    for (const index of [0, 9]) {
      const row = page.locator('#papersTable tbody tr').nth(index);
      await row.locator('.paper-collection-picker-trigger').click();
      const menu = page.locator('.paper-collection-picker-menu');
      await menu.waitFor();
      assert.equal(await menu.evaluate(node => {
        const rect = node.getBoundingClientRect();
        return rect.left >= 0 && rect.right <= innerWidth && rect.top >= 0 && rect.bottom <= innerHeight;
      }), true, 'first and last row menus remain inside viewport');
      if (index === 9) await page.screenshot({ path: path.join(screenshots, 'ggbot-mobile-collection-regression.png'), fullPage: true });
      await menu.getByRole('button', { name: 'Reading', exact: true }).click();
      await page.waitForFunction(() => !document.querySelector('.paper-collection-picker-menu'));
      assert.equal(await row.locator('.paper-collection-picker-trigger').getAttribute('title'), 'Reading');
    }
    assert.deepEqual(paperMoves, ['paper-10', 'paper-19']);
    await page.locator('.papers-pagination button[aria-label="下一页"]').click();
    await page.waitForFunction(() => document.querySelector('#papersTable tbody strong').textContent === 'Paper 21');
    await page.locator('.papers-pagination button[aria-label="上一页"]').click();
    await page.waitForFunction(() => document.querySelector('#papersTable tbody strong').textContent === 'Paper 11');
    assert.equal(await page.locator('.papers-pagination select').inputValue(), '2');
    await page.locator('.papers-pagination').scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(screenshots, 'ggbot-mobile-pagination-regression.png'), fullPage: true });
    await require('./browser/research.cjs')(page, papers);
    await page.click('.chat-item[data-id="one"]');
    running = true;
    socket.send(JSON.stringify({ type: 'delta', chat_id: 'one', text: 'live checkpoint' }));
    await page.getByText('live checkpoint', { exact: true }).waitFor();
    const historiesBeforeReconnect = historyRequests.length;
    const socketsBeforeReconnect = socketCount;
    const reconnect = page.waitForResponse(response => new URL(response.url()).pathname === '/api/sessions');
    socket.close({ code: 1001 });
    await reconnect;
    assert.equal(socketCount, socketsBeforeReconnect + 1);
    assert.equal(historyRequests.length, historiesBeforeReconnect);
    await page.getByText('live checkpoint', { exact: true }).waitFor();
    assert.deepEqual(errors, []);
    console.log('PASS: login, XSS, lazy history, retained DOM/details/drafts/scroll, attachment send, stream scroll intent, server pagination/sorting/refresh, mobile table and navigation, metadata, reports, workflows, active-run reconnect');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
