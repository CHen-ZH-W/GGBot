import { formatWatcherDateTime as date } from '../shared/dates.js';
import { Markdown } from '../shared/Markdown.jsx';

function period(report) {
  const { period_start: start, period_end: end } = report;
  return start && end && start !== end ? start + ' → ' + end : start || end;
}
const active = (status) => ['queued', 'running', 'retry_wait'].includes(status);
function Schedule({ schedule }) {
  const saved = schedule.execution || {};
  const execution = schedule.execution_today || active(saved.status) ? saved : {};
  const state = execution.execution_id
    ? execution.status || 'completed'
    : schedule.enabled === false
      ? 'disabled'
      : 'scheduled';
  const detail =
    execution.completion_detail === '本周期暂无可总结记录，未生成报告。'
      ? 'No activity in this period. Report was not generated.'
      : execution.completion_detail;
  return (
    <div className={'background-run-row ' + (execution.status || 'scheduled')}>
      <strong>{schedule.report_type || 'report'}</strong> · {state}
      {execution.execution_id &&
        ' · attempt ' + (execution.attempts || 0) + '/' + (execution.max_attempts || 0)}
      {execution.next_retry_at && ' · retry ' + date(execution.next_retry_at, schedule.timezone)}
      {!execution.execution_id &&
        schedule.next_run_at &&
        ' · next ' + date(schedule.next_run_at, schedule.timezone)}
      {detail && <span className="background-run-detail">{detail}</span>}
      {execution.last_error && <span className="background-run-error">{execution.last_error}</span>}
    </div>
  );
}
export function Reports({ reports, schedules, open, remove }) {
  const visible = schedules.filter((s) => s.due_today || s.execution_today || active(s.execution?.status));
  function show(report) {
    open(
      <>
        <button
          className="report-delete-btn drawer-report-delete"
          title="Delete report"
          onClick={() => remove(report.report_id)}
        >
          ×
        </button>
        <div className="report-type">{report.report_type}</div>
        <h3>{report.title}</h3>
        <div className="watcher-card-meta">{period(report)}</div>
        <Markdown text={report.content} documentMode />
      </>,
    );
  }
  return (
    <div className="watcher-card-grid report-card-grid" id="watcherReportCards">
      {!!visible.length && (
        <div className="report-run-status-list">
          {visible.map((s) => (
            <Schedule key={s.report_type} schedule={s} />
          ))}
        </div>
      )}
      {reports.length ? (
        reports.map((r) => (
          <article
            key={r.report_id}
            className="watcher-card report-card"
            data-report-id={r.report_id}
            onClick={() => show(r)}
          >
            <button
              className="report-delete-btn"
              data-report-action="delete"
              title="Delete report"
              onClick={(e) => {
                e.stopPropagation();
                remove(r.report_id);
              }}
            >
              ×
            </button>
            <div className="report-type">{r.report_type}</div>
            <div className="watcher-card-header">
              <h3>{r.title}</h3>
            </div>
            <div className="watcher-card-meta">{period(r)}</div>
            <div className="watcher-card-summary">{r.content}</div>
          </article>
        ))
      ) : (
        <div className="watcher-empty">No reports yet.</div>
      )}
    </div>
  );
}
