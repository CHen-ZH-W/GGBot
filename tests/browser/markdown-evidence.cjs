/* Offline Chromium check of production Markdown, PaperReader and object components. */
const path = require('node:path');
const { createRequire } = require('node:module');
const assert = require('node:assert/strict');
const root = path.resolve(__dirname, '../../frontend');
const fromFrontend = createRequire(path.join(root, 'package.json'));
const { build } = fromFrontend('esbuild');
const { chromium } = fromFrontend('playwright');

async function main() {
  const v = 'a'.repeat(32);
  const source = '/api/research/papers/study/source-lines?start=4&end=6&v=' + v + '#L4';
  const location = { start_line: 4, end_line: 6, url: source };
  const obj = {
    id: 'table1', label: 'table:1', pages: [], source_location: location, assets: [],
    url: '/api/research/papers/study/objects/table1?v=' + v, caption: 'Outcomes', text: 'A | 8.5',
  };
  const data = {
    paper: { paper_id: 'study', title: 'Study' }, file_type: 'md', content: '# Source document',
    has_structured_evidence: true, source_lines_url: '/api/research/papers/study/source-lines?start=1&v=' + v + '#L1',
  };
  const bundle = await build({
    stdin: { resolveDir: root, loader: 'jsx', contents:
      "import React from 'react'; import { createRoot } from 'react-dom/client';" +
      "import { PaperReader } from './src/papers/PaperReader.jsx';" +
      "import { Markdown } from './src/shared/Markdown.jsx';" +
      "createRoot(document.getElementById('root')).render(<><PaperReader data={window.paper} close={()=>{}}/>" +
      "<Markdown text={window.answer}/></>);" },
    bundle: true, write: false, jsx: 'automatic', define: { 'process.env.NODE_ENV': '"production"' },
  });
  const browser = await chromium.launch({ headless: true, args: ['--no-sandbox'] });
  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    await context.route('http://ggbot.test/**', async route => {
      const url = new URL(route.request().url());
      if (url.pathname.endsWith('/source-lines')) {
        return route.fulfill({ contentType: 'text/html', body: '<pre id="L4">Selected source</pre>' });
      }
      if (url.pathname.endsWith('/evidence')) {
        return route.fulfill({ json: { version: v, next_offset: null,
          items: [{ chunk_id: 'c1', section:'Results', text:'See Table 1.', source_location: location, objects: [obj] }] } });
      }
      if (url.pathname.endsWith('/objects/table1')) {
        return route.fulfill({ json:{ ...obj, headers:['A'], rows:['8.5'],
          paragraphs:[{ chunk_id:'c1', pages:[], text:'See Table 1.', source_location: location }] } });
      }
      return route.fulfill({ contentType:'text/html', body:'<div id="root"></div>' });
    });
    await page.goto('http://ggbot.test/');
    await page.evaluate(({ data, source }) => {
      window.paper = data;
      window.answer = '[Markdown lines 4–6](' + source + ')';
    }, { data, source });
    await page.addScriptTag({ content: bundle.outputFiles[0].text });
    const citation = page.locator('.markdown a', { hasText: 'Markdown lines 4–6' });
    assert.equal(await citation.getAttribute('href'), source);
    const opened = context.waitForEvent('page');
    await citation.click();
    const cited = await opened;
    await cited.waitForURL('**/source-lines?start=4&end=6&v=*#L4');
    assert.equal(await cited.locator('pre').innerText(), 'Selected source');
    await cited.close();
    await page.getByRole('spinbutton', { name: 'Source line' }).fill('6');
    const manual = context.waitForEvent('page');
    await page.getByRole('button', { name: 'Open Markdown source' }).click();
    const direct = await manual;
    await direct.waitForURL('**/source-lines?*start=6');
    assert.equal(new URL(direct.url()).searchParams.get('v'), v);
    await direct.close();
    await page.getByRole('button', { name: 'Figures and tables' }).click();
    await page.getByText('Table 1 · lines 4–6').click();
    await page.getByText('Referenced passages (1)').click();
    assert.equal(await page.locator('.reader-evidence a', { hasText: 'Markdown lines 4–6' }).count(), 3);
    assert.equal(await page.getByText('PDF p.', { exact:false }).count(), 0);
    console.log('Markdown source citation, source form, object and reverse passage links passed in Chromium.');
  } finally {
    await browser.close();
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
