import { useEffect, useState } from 'react';
import { request } from '../shared/api.js';

function SourceLines({ location }) {
  return <a href={location.url} target="_blank" rel="noreferrer">
    Markdown lines {location.start_line}–{location.end_line}
  </a>;
}

function PaperObject({ object, pdfUrl }) {
  const label = object.label.replace(/^(figure|table):/i, (_, name) =>
    name.charAt(0).toUpperCase() + name.slice(1) + ' ');
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState('');
  return (
    <details className="reader-object" onToggle={async (event) => {
      if (!event.currentTarget.open || detail) return;
      try { setDetail(await request(object.url)); setError(''); }
      catch (e) { setError(e.message); }
    }}>
      <summary>{label}{object.source_location
        ? ' · lines ' + object.source_location.start_line + '–' + object.source_location.end_line
        : object.pages.length ? ' · PDF p. ' + object.pages.join(', ') : ''}</summary>
      <p>{object.caption}</p>
      {object.source_location && <SourceLines location={object.source_location} />}
      {!object.assets.length && object.original_url && (
        <a href={object.original_url} target="_blank" rel="noreferrer">Open image on original site</a>
      )}
      {object.assets.map((asset, index) =>
        asset.type === 'text/html'
          ? <a key={asset.url} href={asset.url} target="_blank" rel="noreferrer">Open original table</a>
          : <a key={asset.url} href={asset.url} target="_blank" rel="noreferrer">
              <img loading="lazy" src={asset.url} alt={object.caption || object.label + ' · ' + (index + 1)} />
            </a>)}
      {detail && (detail.headers.length > 0 || detail.rows.length > 0) &&
        <pre>{[...detail.headers, ...detail.rows].join('\n')}</pre>}
      {!detail && <pre>{object.text !== object.caption ? object.text : ''}</pre>}
      {detail?.paragraphs?.length > 0 && <details>
        <summary>Referenced passages ({detail.paragraphs.length})</summary>
        {detail.paragraphs.map(p => <blockquote key={p.chunk_id}>
          {p.source_location ? <SourceLines location={p.source_location} /> : 'PDF p. ' + p.pages.join(', ')}
          {' · '}{p.text}
        </blockquote>)}
      </details>}
      {error && <p role="alert">{error}</p>}
      {pdfUrl && object.pages.map(page =>
        <a key={page} href={pdfUrl + '#page=' + page} target="_blank" rel="noreferrer">Open PDF page {page}</a>)}
    </details>
  );
}

export function LinkedEvidence({ paperId, pdfUrl }) {
  const [records, setRecords] = useState([]);
  const [next, setNext] = useState(0);
  const [version, setVersion] = useState('');
  const [offset, setOffset] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let active = true;
    setLoading(true);
    setError('');
    const url = '/api/research/papers/' + encodeURIComponent(paperId) + '/evidence?offset=' + offset;
    request(url + (offset && version ? '&v=' + encodeURIComponent(version) : ''))
      .then(data => {
        if (!active) return;
        setRecords(old => offset ? [...old, ...data.items] : data.items);
        setNext(data.next_offset);
        if (!offset) setVersion(data.version);
      })
      .catch(e => { if (active) setError(e.message); })
      .finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [paperId, offset, attempt]); // version is pinned by the first page
  return (
    <section className="reader-evidence">
      {records.map(entry =>
        <article key={entry.chunk_id || entry.objects[0].id}>
          {entry.section && <h3>{entry.section}</h3>}
          {entry.source_location && <SourceLines location={entry.source_location} />}
          {entry.text && <blockquote>{entry.text}</blockquote>}
          {entry.objects.map(object => <PaperObject key={object.id} object={object} pdfUrl={pdfUrl} />)}
        </article>)}
      {loading && <p role="status">Loading evidence…</p>}
      {error && <p role="alert">{error} <button onClick={() => setAttempt(x => x + 1)}>Retry</button></p>}
      {!records.length && !error && !loading && <p>No linked evidence is available.</p>}
      {next !== null && !loading && !error && !!records.length &&
        <button onClick={() => setOffset(next)}>Show more passages</button>}
    </section>
  );
}
