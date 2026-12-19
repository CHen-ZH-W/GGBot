import { useState } from 'react';
import { LinkedEvidence } from './LinkedEvidence.jsx';
import { Markdown } from '../shared/Markdown.jsx';

const warnings = {
  out_of_sync:
    'The paper file has changed, but its search index still points to the previous source. The current file is shown below; old indexed text is not displayed.',
  missing_source:
    'The paper source file is missing. Stored index text is not displayed because it may be stale.',
  not_indexed: 'The current paper file has not been indexed yet.',
  unavailable: 'The paper content state could not be verified.',
};
export function PaperReader({ data, close }) {
  const [evidenceFor, setEvidenceFor] = useState(null);
  const paper = data.paper || {};
  const showEvidence = data.has_structured_evidence && evidenceFor === paper.paper_id;
  const pdf = data.file_type?.toLowerCase() === 'pdf' && data.file_url;
  const source = data.source_lines_url && new URL(data.source_lines_url, window.location.origin);
  const meta = [
    paper.authors?.join(', '),
    paper.year,
    paper.venue,
    paper.collection,
    data.chunk_count ? data.chunk_count + ' chunks' : '',
  ].filter(Boolean);
  const facts = [
    paper.arxiv_id && 'arXiv: ' + paper.arxiv_id,
    paper.doi && 'DOI: ' + paper.doi,
    ...(paper.tags || []),
  ].filter(Boolean);
  const warning = warnings[data.content_state];
  return (
    <div className={'paper-reader' + (pdf ? ' pdf-mode' : '')} id="paperReaderView">
      <div className="paper-reader-topbar">
        <button className="reader-back-btn" id="paperReaderBackBtn" title="Back to papers" onClick={close}>
          ‹
        </button>
        <div className="paper-reader-heading">
          <h2 id="paperReaderTitle">{paper.title || 'Untitled'}</h2>
          <div id="paperReaderMeta">{meta.join(' · ')}</div>
        </div>
      </div>
      <article className="paper-reader-body" id="paperReaderBody">
        {!!facts.length && (
          <div className="paper-reader-facts">
            {facts.map((fact, i) => (
              <span key={i}>{fact}</span>
            ))}
          </div>
        )}
        {paper.notes_summary && (
          <section>
            <h3>Notes</h3>
            <p>{paper.notes_summary}</p>
          </section>
        )}
        {warning && (
          <div
            className={
              'paper-source-warning' +
              (['missing_source', 'unavailable'].includes(data.content_state) ? ' error' : '')
            }
          >
            {warning}
          </div>
        )}
        {data.has_structured_evidence && (
          <div className="reader-view-switch" role="group" aria-label="Paper view">
            <button aria-pressed={!showEvidence} onClick={() => setEvidenceFor(null)}>Document</button>
            <button aria-pressed={!!showEvidence} onClick={() => setEvidenceFor(paper.paper_id)}>Figures and tables</button>
          </div>
        )}
        {source && (
          <form className="reader-source-lines" action={source.pathname} method="get" target="_blank" rel="noreferrer">
            <input type="hidden" name="v" value={source.searchParams.get('v')} />
            <label>Source line <input type="number" name="start" min="1" defaultValue="1" required /></label>
            <button type="submit">Open Markdown source</button>
          </form>
        )}
        {showEvidence ? <LinkedEvidence key={paper.paper_id} paperId={paper.paper_id} pdfUrl={pdf && data.file_url} /> : pdf ? (
          <iframe
            title={paper.title || 'PDF'}
            className="paper-pdf-frame"
            src={data.file_url + '#view=FitH'}
          />
        ) : data.content ? (
          <Markdown text={data.content} documentMode />
        ) : (
          <p className="empty-note">No readable content is available for this paper.</p>
        )}
      </article>
    </div>
  );
}
