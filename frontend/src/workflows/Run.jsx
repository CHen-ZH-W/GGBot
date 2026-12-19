import { Markdown } from '../shared/Markdown.jsx';
import { formatWatcherDateTime } from '../shared/dates.js';

function counts(run) {
  return [
    (run.tasks || []).length + ' tasks',
    (run.claims || []).length + ' claims',
    (run.evidence || []).length + ' evidence',
  ];
}
export function RunCard({ run, open, remove }) {
  const execution = run.execution || {};
  const status = ['queued', 'running', 'retry_wait', 'failed'].includes(execution.status)
    ? execution.status
    : run.status || 'queued';
  const created = (run.created_at || '').slice(0, 19).replace('T', ' ');
  return (
    <article className="workflow-run-card" data-workflow-run-id={run.run_id} onClick={() => open(run.run_id)}>
      <button
        className="workflow-delete-btn"
        data-workflow-action="delete"
        title="Delete run"
        onClick={(e) => {
          e.stopPropagation();
          remove(run.run_id);
        }}
      >
        ×
      </button>
      <div className="workflow-run-top">
        <h3>{run.objective || 'Untitled research'}</h3>
        <span className={'workflow-status ' + status}>{status}</span>
      </div>
      <div className="workflow-run-meta">
        {run.mode || 'deepresearch'} · {created || 'queued'}
        <br />
        {counts(run).join(' · ')}
      </div>
      {execution.execution_id && (
        <div className={'background-run-row ' + status}>
          Execution {execution.status || 'queued'} · attempt {execution.attempts || 0}/
          {execution.max_attempts || 0}
          {execution.next_retry_at && ' · retry ' + formatWatcherDateTime(execution.next_retry_at)}
          {execution.last_error && <span className="background-run-error">{execution.last_error}</span>}
        </div>
      )}
      <div className="workflow-phase-strip">
        {(run.phases || []).map((phase, i) => (
          <span
            key={i}
            className={'workflow-phase-dot ' + (phase.status || 'pending')}
            title={phase.name + ': ' + phase.status}
          />
        ))}
      </div>
      {run.summary && <div className="workflow-run-summary">{run.summary}</div>}
    </article>
  );
}
export function RunDetail({ run }) {
  const facts = [
    run.status || 'queued',
    run.mode || 'deepresearch',
    ...counts(run),
    (run.verifications || []).length + ' checks',
  ];
  return (
    <>
      <h3>{run.objective || 'Deep Research'}</h3>
      <div className="workflow-detail-facts">
        {facts.map((fact, i) => (
          <span key={i}>{fact}</span>
        ))}
      </div>
      {run.summary && <p className="watcher-card-summary">{run.summary}</p>}
      <h3>Tasks</h3>
      <div className="workflow-detail-list">
        {run.tasks?.length ? (
          run.tasks.slice(0, 12).map((t, i) => (
            <div key={i} className="workflow-detail-item">
              <strong>{t.task_id}</strong> · {t.status || 'pending'}
              <br />
              {t.question}
              {t.summary && (
                <>
                  <br />
                  <span className="muted">{t.summary}</span>
                </>
              )}
            </div>
          ))
        ) : (
          <div className="watcher-empty">No tasks saved yet.</div>
        )}
      </div>
      <h3>Claims</h3>
      <div className="workflow-detail-list">
        {run.claims?.length ? (
          run.claims.slice(0, 12).map((c, i) => (
            <div key={i} className="workflow-detail-item">
              <strong>{c.claim_type || 'claim'}</strong> · {c.status || 'open'}
              <br />
              {c.revised_claim || c.statement}
            </div>
          ))
        ) : (
          <div className="watcher-empty">No claims saved yet.</div>
        )}
      </div>
      <h3>Report</h3>
      {run.final_report ? (
        <Markdown text={run.final_report} documentMode />
      ) : (
        <div className="watcher-empty">Report not saved yet.</div>
      )}
    </>
  );
}
