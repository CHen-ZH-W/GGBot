import { useEffect, useRef, useState } from 'react';
import { request } from '../shared/api.js';
import { papersPath } from './collections.js';

function reportBatch(batch, status) {
  const summary = batch.summary || {};
  const active = ['preparing', 'retrying', 'metadata', 'text_correction', 'running', 'indexing'].reduce(
    (sum, field) => sum + (summary[field] || 0),
    0,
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
  for (const item of (batch.items || []).filter((item) => item.status === 'failed').slice(0, 3)) {
    const source =
      item.source_filename || item.source_url || item.source_path || item.item_id || 'unknown source';
    parts.push(source + ': ' + String(item.error || 'unknown error').slice(0, 180));
  }
  const done = ['completed', 'completed_with_errors', 'failed'].includes(batch.status);
  status(parts.join(' | '), batch.status === 'failed' || summary.failed ? 'error' : done ? 'ok' : '');
  return done;
}

export function ImportForm({ collectionId, refresh, imported, status }) {
  const [filename, setFilename] = useState('');
  const [busy, setBusy] = useState(false);
  const timers = useRef(new Set());
  const alive = useRef(true);
  useEffect(() => {
    alive.current = true;
    return () => {
      alive.current = false;
      for (const timer of timers.current) clearTimeout(timer);
    };
  }, []);
  async function poll(id, attempt = 0) {
    try {
      const batch = await request(papersPath + '/import/batches/' + encodeURIComponent(id));
      if (!alive.current) return;
      const done = reportBatch(batch, status);
      refresh();
      if (!done) {
        const timer = setTimeout(
          () => {
            timers.current.delete(timer);
            poll(id, attempt + 1);
          },
          attempt > 120 ? 5000 : attempt > 30 ? 2500 : 1000,
        );
        timers.current.add(timer);
      }
    } catch (error) {
      if (alive.current) status('Batch status failed: ' + error.message, 'error');
    }
  }
  async function submit(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const files = Array.from(form.elements.files.files);
    if (!files.length) return status('Choose a PDF or Markdown file first.', 'error');
    if (files.some((file) => !/\.(pdf|md|markdown)$/i.test(file.name)))
      return status('Only PDF and Markdown files can be imported.', 'error');
    const batch = files.length > 1;
    const body = new FormData();
    for (const file of files) body.append(batch ? 'files' : 'file', file);
    body.set('tags', form.elements.tags.value);
    if (collectionId) body.set('collection_id', collectionId);
    if (batch) {
      body.set('metadata_model', 'true');
      body.set('metadata_preview_chars', '2500');
      body.set('pdf_text_correction', 'false');
    } else {
      body.set('title', form.elements.title.value);
      body.set('authors', form.elements.authors.value);
      body.set('rag_background', 'true');
    }
    setBusy(true);
    status(batch ? 'Queueing ' + files.length + ' papers...' : 'Importing ' + files[0].name + '...', '');
    try {
      const result = await request(papersPath + (batch ? '/import/batch' : '/import'), {
        method: 'POST',
        body,
      });
      if (!alive.current) return;
      form.reset();
      setFilename('');
      if (batch) {
        if (!reportBatch(result, status) && result.batch_id) poll(result.batch_id);
        refresh();
      } else {
        const visible = imported(result);
        const chunks = result.rag?.indexed
          ? ', indexed ' + result.rag.chunk_count + ' chunks'
          : result.rag?.indexing
            ? ', indexing in background'
            : '';
        status('Imported: ' + result.title + chunks + (visible ? '' : ' (hidden by current filters)'), 'ok');
        refresh();
      }
    } catch (error) {
      status('Import failed: ' + error.message, 'error');
    } finally {
      setBusy(false);
    }
  }
  return (
    <form id="paperImportForm" className="paper-import-form" onSubmit={submit}>
      <input
        className="file-input"
        type="file"
        name="files"
        id="paperImportFile"
        accept=".pdf,.md,.markdown,application/pdf,text/markdown,text/plain"
        multiple
        onChange={(e) => {
          const files = e.target.files;
          setFilename(files.length > 1 ? files.length + ' files selected' : files[0]?.name || '');
        }}
      />
      <label className="file-picker-btn secondary-btn" htmlFor="paperImportFile">
        Choose files
      </label>
      <span className="file-picker-name" id="paperImportFileName">
        {filename || 'PDF or Markdown files'}
      </span>
      <input type="text" name="title" id="paperImportTitle" placeholder="Title" />
      <input type="text" name="authors" id="paperImportAuthors" placeholder="Authors" />
      <input type="text" name="tags" id="paperImportTags" placeholder="Tags" />
      <button id="paperImportBtn" disabled={busy} type="submit">
        Import
      </button>
    </form>
  );
}
