const assert = require('node:assert/strict');

module.exports = async function research(page, papers) {
  await page.setViewportSize({ width: 1280, height: 900 });
  await page.locator('.papers-pagination select').selectOption('1');
  const first = page.locator('#papersTable tbody tr').first();
  await page.waitForFunction(() => document.querySelector('#papersTable tbody strong')?.textContent === 'Paper 1');

  // Ordinary editing, cancellation and empty fields all go through the real cells.
  await first.locator('.paper-year-cell').dblclick();
  await page.getByLabel('Publication year').fill('123');
  await page.getByLabel('Publication year').press('Enter');
  await page.getByText('Year must be a four-digit number.').waitFor();
  await page.getByLabel('Publication year').press('Escape');
  assert.equal(papers[0].year, 2024);
  await first.locator('.paper-year-cell').dblclick();
  await page.getByLabel('Publication year').fill('');
  await page.getByLabel('Publication year').press('Enter');
  await first.getByText('Unknown').waitFor();
  assert.equal(papers[0].year, null);
  await first.locator('.paper-authors-cell').dblclick();
  const authors = page.getByLabel('Authors, one per line');
  const literal = 'A "quoted" name <em>literal</em>';
  await authors.fill(literal + '\nSecond Author');
  await authors.press('Control+Enter');
  await first.getByText(literal + ', Second Author').waitFor();
  assert.equal(await first.locator('.paper-authors-cell em').count(), 0);
  assert.deepEqual(papers[0].authors, [literal, 'Second Author']);
  await first.locator('.paper-authors-cell').dblclick();
  await authors.fill(''); await authors.press('Tab');
  await first.locator('.paper-authors-cell').getByText('-', { exact: true }).waitFor();
  await first.getByRole('button', { name: 'Edit tags' }).click();
  await first.getByLabel('New tag').fill('reading');
  await first.getByLabel('New tag').press('Enter');
  await first.getByRole('button', { name: 'Remove reading' }).waitFor();
  await first.getByLabel('Done editing tags').click();
  await first.locator('.tag-badge').getByText('reading').waitFor();
  const articleImage = '/api/research/papers/paper-0/article-assets/web-' + 'b'.repeat(32) + '/001.svg';
  await page.route('**' + articleImage, route => route.fulfill({
    contentType: 'image/svg+xml', body: '<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"></svg>',
  }));
  const article = ['# Document', 'A formula $x[1]$ and **strong**.',
    '````markdown\n## Example inside code\n```python\nrun()\n```\n````',
    '## Last section', '![Local diagram](' + articleImage + ')'].join('\n\n');
  await page.route('**/papers/paper-0/content', route => route.fulfill({ json: {
    paper: papers[0], content: article, file_type: 'markdown',
  } }));
  await first.locator('strong').click();
  await page.locator('#paperReaderBody .md-doc h2').getByText('Document').waitFor();
  await page.locator('#paperReaderBody h3').getByText('Last section').waitFor();
  assert.equal(await page.locator('#paperReaderBody pre').count(), 1);
  await page.waitForFunction(() => document.querySelector('#paperReaderBody img[alt="Local diagram"]')?.naturalWidth === 10);
  assert.equal(await page.locator('#paperReaderBody .citation-tag').count(), 0);
  await page.click('#paperReaderBackBtn');

  const version = 'a'.repeat(32);
  const objectUrl = '/api/research/papers/paper-0/objects/p2-b3?v=' + version;
  const assetUrl = '/api/research/papers/paper-0/objects/p2-b3/assets/0?v=' + version;
  const object = { id: 'p2-b3', label: 'table:2', pages: [2], caption: 'Intensity by sample',
    text: 'Average | 8.5', url: objectUrl, assets: [{ type: 'text/html', url: assetUrl }] };
  await page.route('**/papers/paper-0/content', route => route.fulfill({ json: {
    paper: papers[0], file_type: 'pdf', file_url: '/paper.pdf', has_structured_evidence: true,
  } }));
  await page.route('**/papers/paper-0/evidence?*', route => route.fulfill({ json: {
    version, next_offset: null, items: [{ chunk_id: 'c1', section: 'Measurements',
      text: 'The fluorescence readings are compared in Table 2.', pages: [1], objects: [object] }],
  } }));
  await page.route('**/objects/p2-b3?*', route => route.fulfill({ json: {
    ...object, rows: ['Average | 8.5'], headers: ['Sample | Signal'],
  } }));
  await first.locator('strong').click();
  await page.getByRole('button', { name: 'Figures and tables' }).click();
  await page.getByText('The fluorescence readings are compared in Table 2.').waitFor();
  await page.getByText('Table 2 · PDF p. 2').click();
  await page.getByText('Sample | Signal', { exact: false }).waitFor();
  assert.equal(await page.getByRole('link', { name: 'Open original table' }).getAttribute('href'), assetUrl);
  assert.equal(await page.getByRole('link', { name: 'Open PDF page 2' }).getAttribute('href'), '/paper.pdf#page=2');
  await page.click('#paperReaderBackBtn');


  const daily = [];
  const report = { report_id: 'r', title: 'Weekly review', report_type: 'weekly', content: 'A **report**', period_start: '2026-01-01' };
  await page.route('**/watcher/dashboard', route => route.fulfill({ json: {
    daily_tasks: daily, reports: [report], monitor_tasks: [],
    report_schedules: [
      { report_type: 'weekly', due_today: true, execution_today: true, execution: {
        status: 'completed', execution_id: 'e', completion_detail: '本周期暂无可总结记录，未生成报告。' } },
      { report_type: 'monthly', due_today: true, enabled: false, next_run_at: '2026-12-15T00:00:00Z',
        execution: { status: 'completed', execution_id: 'old', completion_detail: 'old completion' } },
      { report_type: 'daily', due_today: false, execution_today: false, execution: { status: 'completed', execution_id: 'old' } },
    ],
  } }));
  await page.route('**/watcher/daily-tasks', route => {
    daily.push({ task_id: 't', title: route.request().postDataJSON().title, status: 'pending' });
    return route.fulfill({ json: daily[0] });
  });
  await page.route('**/watcher/daily-tasks/t', route => {
    Object.assign(daily[0], route.request().postDataJSON()); return route.fulfill({ json: daily[0] });
  });
  await page.click('[data-page="watcher"]');
  await page.getByText('No activity in this period. Report was not generated.').waitFor();
  assert.equal(await page.locator('.report-run-status-list .background-run-row').count(), 2);
  assert.ok((await page.locator('.report-run-status-list').innerText()).includes('disabled · next'));
  assert.ok(!(await page.locator('.report-run-status-list').innerText()).includes('old completion'));
  await page.fill('#dailyTaskTitle', 'Read one source'); await page.click('#dailyTaskForm button');
  await page.locator('#watcherBadge').getByText('1').waitFor();
  await page.getByRole('checkbox', { name: 'Mark task complete' }).check();
  await page.locator('#watcherBadge').waitFor({ state: 'hidden' });
  await page.getByText('Weekly review').click();
  await page.locator('#drawer.open .md-doc strong').getByText('report').waitFor();
  await page.keyboard.press('Escape');

  const runs = [];
  let start;
  await page.route('**/api/research/workflows', route => route.fulfill({ json: { templates: [{ template_id: 'deepresearch', title: 'Deep Research' }], runs } }));
  await page.route('**/deepresearch/runs', route => {
    start = route.request().postDataJSON();
    runs.push({ run_id: 'r1', objective: start.objective, status: 'queued', mode: start.mode });
    return route.fulfill({ json: { run: runs[0] } });
  });
  await page.route('**/deepresearch/runs/r1', route => {
    if (route.request().method() === 'DELETE') { runs.length = 0; return route.fulfill({ json: { deleted: true } }); }
    return route.fulfill({ json: { ...runs[0], final_report: '**Finding**' } });
  });
  await page.click('[data-page="workflows"]');
  await page.click('[data-workflow-template-id="deepresearch"]');
  await page.fill('#deepResearchObjective', 'Compare the papers');
  await page.selectOption('#deepResearchCollection', 'reading');
  await page.click('#deepResearchForm button');
  await page.locator('#workflowRunCards h3').getByText('Compare the papers').click();
  assert.deepEqual(start, { objective: 'Compare the papers', mode: 'literature_review', collection_id: 'reading', collection: 'Reading', autostart: true });
  await page.locator('#drawer.open .md-doc strong').getByText('Finding').waitFor();
  await page.click('#drawerClose');
  page.once('dialog', dialog => dialog.accept());
  await page.getByTitle('Delete run').click();
  await page.getByText('No Deep Research runs yet.').waitFor();
};
