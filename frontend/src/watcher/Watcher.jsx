import { useState } from 'react';
import { request } from '../shared/api.js';
import { Status, RefreshButton } from '../shared/Controls.jsx';
import { MonitorCard } from './MonitorCard.jsx';
import { DailyTasks } from './DailyTasks.jsx';
import { Reports } from './Reports.jsx';

const path = '/api/research/watcher';
export const loadWatcher = (signal) => request(path + '/dashboard', { signal });

export function Watcher({ resource, open, close }) {
  const [monitor, setMonitor] = useState(null);
  const [report, setReport] = useState(null);
  const [queuedId, setQueuedId] = useState('');
  const data = resource.data || {};
  async function act(task, action) {
    const url = path + '/tasks/' + encodeURIComponent(task.task_id);
    try {
      if (action === 'run') {
        await request(url + '/run', { method: 'POST' });
        setQueuedId(task.task_id);
      } else if (action === 'toggle')
        await request(url, { method: 'PATCH', body: { enabled: !task.enabled } });
      else if (confirm('Delete this monitor and its schedule?')) await request(url, { method: 'DELETE' });
      await resource.refresh();
    } catch (error) {
      setMonitor({ text: error.message, kind: 'error' });
    }
  }
  async function remove(id) {
    if (!confirm('Delete this report?')) return;
    try {
      await request(path + '/reports/' + encodeURIComponent(id), { method: 'DELETE' });
      close();
      await resource.refresh();
      setReport({ text: 'Report deleted.', kind: 'ok' });
    } catch (error) {
      setReport({ text: error.message, kind: 'error' });
    }
  }
  return (
    <div className="content watcher-content">
      <div className="watcher-workbench">
        <DailyTasks tasks={data.daily_tasks || []} refresh={resource.refresh} />
        <section className="watcher-section">
          <div className="watcher-section-heading">
            <div>
              <h2>Research reports</h2>
              <p>
                Daily, weekly, and monthly synthesis grounded in monitoring, conversations, and task outcomes.
              </p>
            </div>
          </div>
          <div className="report-controls">
            <Status id="reportGenerateStatus" value={report} />
          </div>
          <Reports
            reports={data.reports || []}
            schedules={data.report_schedules || []}
            open={open}
            remove={remove}
          />
        </section>
        <section className="watcher-section watcher-monitor-section">
          <div className="watcher-section-heading">
            <div>
              <h2>Monitoring tasks</h2>
              <p>Conversation-created agent checks of selected sources with explicit qualification rules.</p>
            </div>
            <div className="watcher-heading-actions">
              <Status
                id="monitorFormStatus"
                value={monitor || (resource.error && { text: resource.error, kind: 'error' })}
              />
              <RefreshButton id="watcherRefreshBtn" label="Update watcher" onClick={resource.refresh} />
            </div>
          </div>
          <div className="watcher-card-grid" id="monitorTaskCards">
            {data.monitor_tasks?.length ? (
              data.monitor_tasks.map((t) => (
                <MonitorCard key={t.task_id} task={t} act={act} queued={queuedId === t.task_id} />
              ))
            ) : (
              <div className="watcher-empty">
                No monitoring tasks yet. Ask the agent in a conversation to create one.
              </div>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
