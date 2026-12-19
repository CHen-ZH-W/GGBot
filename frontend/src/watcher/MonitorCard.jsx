import { Fragment } from 'react';
import { formatWatcherDateTime as date } from '../shared/dates.js';

export function MonitorCard({ task, act, queued }) {
  const run = task.execution || {};
  const state = ['queued', 'running', 'retry_wait', 'failed'].includes(run.status)
    ? run.status
    : task.last_status || 'never';
  return (
    <article className={'watcher-card' + (task.enabled ? '' : ' disabled')} data-monitor-id={task.task_id}>
      <div className="watcher-card-header">
        <h3>{task.title}</h3>
        <span className={'watcher-card-state ' + state}>{state}</span>
      </div>
      <div className="watcher-card-meta">
        {task.schedule_kind === 'weekly' ? 'Weekly · day ' + (Number(task.weekday) + 1) : 'Daily'} at{' '}
        {task.schedule_time} · {task.timezone}
        {task.next_run_at && (
          <>
            <br />
            Next run {date(task.next_run_at, task.timezone)}
          </>
        )}
        {run.execution_id && (
          <>
            <br />
            Execution {run.status || 'queued'} · attempt {run.attempts || 0}/{run.max_attempts || 0}
            {run.next_retry_at && ' · retry ' + date(run.next_retry_at, task.timezone)}
            {run.last_error && (
              <>
                <br />
                <span className="background-run-error">{run.last_error}</span>
              </>
            )}
          </>
        )}
        <br />
        Coverage since {date(task.cursor_at || task.start_at, task.timezone)}
        <br />
        {task.auto_ingest ? 'Auto-ingest · classify each paper on ingest' : 'Review candidates only'}
        {(task.target_urls || []).map((url, i) => (
          <Fragment key={i}>
            <br />
            {url}
          </Fragment>
        ))}
      </div>
      <div className="watcher-card-prompt">{task.prompt}</div>
      {task.last_summary && <div className="watcher-card-summary">{task.last_summary}</div>}
      <div className="watcher-card-actions">
        <button data-monitor-action="run" onClick={() => act(task, 'run')}>
          {queued ? 'Queued' : 'Run now'}
        </button>
        <button data-monitor-action="toggle" onClick={() => act(task, 'toggle')}>
          {task.enabled ? 'Pause' : 'Enable'}
        </button>
        <button data-monitor-action="delete" className="danger" onClick={() => act(task, 'delete')}>
          Delete
        </button>
      </div>
    </article>
  );
}
