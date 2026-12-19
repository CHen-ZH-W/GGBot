import { useRef, useState } from 'react';
import { request } from '../shared/api.js';
import { useResource } from '../shared/useResource.js';
import { RefreshButton, Status } from '../shared/Controls.jsx';
import { CollectionOptions } from '../papers/CollectionOptions.jsx';
import { collectionsPath } from '../papers/collections.js';
import { RunCard, RunDetail } from './Run.jsx';

const path = '/api/research/workflows';
const runsPath = path + '/deepresearch/runs';
const loadDashboard = (signal) => request(path, { signal });
const loadDirectories = (signal) => request(collectionsPath, { signal });
export function Workflows({ active, open, close }) {
  const dashboard = useResource(loadDashboard, active);
  const directories = useResource(loadDirectories, active);
  const collections = directories.data?.collections || [];
  const [detail, setDetail] = useState(false);
  const [notice, setNotice] = useState(null);
  const [busy, setBusy] = useState(false);
  const latest = useRef(0);
  function error(cause) {
    setNotice({ text: cause.message, kind: 'error' });
  }
  async function show(id) {
    const revision = ++latest.current;
    try {
      const run = await request(runsPath + '/' + encodeURIComponent(id));
      if (revision === latest.current) open(<RunDetail run={run} />);
    } catch (e) {
      error(e);
    }
  }
  async function remove(id) {
    if (!confirm('Delete this Deep Research run?')) return;
    try {
      await request(runsPath + '/' + encodeURIComponent(id), { method: 'DELETE' });
      latest.current++;
      close();
      await dashboard.refresh();
      setNotice({ text: 'Run deleted.', kind: 'ok' });
    } catch (e) {
      error(e);
    }
  }
  async function start(event) {
    event.preventDefault();
    const { question, mode, collection } = event.currentTarget.elements;
    const objective = question.value.trim();
    if (!objective) return error(new Error('Research question is required.'));
    setBusy(true);
    setNotice({ text: 'Queueing Deep Research...' });
    try {
      await request(runsPath, {
        method: 'POST',
        body: {
          objective,
          mode: mode.value,
          collection_id: collection.value,
          collection: collections.find((item) => item.collection_id === collection.value)?.path || '',
          autostart: true,
        },
      });
      question.value = '';
      setNotice({ text: 'Deep Research queued.', kind: 'ok' });
      await dashboard.refresh();
    } catch (e) {
      error(e);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="content workflow-content">
      <div className="workflow-shell">
        <div className="workflow-toolbar">
          <div className="watcher-heading-actions">
            <Status
              id="workflowStatus"
              value={notice || (dashboard.error && { text: dashboard.error, kind: 'error' })}
            />
            <RefreshButton
              id="workflowRefreshBtn"
              label="Update workflows"
              onClick={() => {
                dashboard.refresh();
                directories.refresh();
              }}
            />
          </div>
        </div>
        <div className={'workflow-catalog-view' + (detail ? ' hidden' : '')} id="workflowCatalogView">
          <div className="workflow-template-list" id="workflowTemplateList">
            {dashboard.data?.templates?.length ? (
              dashboard.data.templates.map((t) => (
                <button
                  className="workflow-template-row"
                  type="button"
                  key={t.template_id}
                  data-workflow-template-id={t.template_id}
                  onClick={() => setDetail(t.template_id === 'deepresearch')}
                >
                  <span className="workflow-template-main">
                    <span className="workflow-template-title">{t.title || t.template_id || 'Untitled'}</span>
                  </span>
                  <span className="workflow-template-state">Available</span>
                  <span className="workflow-template-enter" aria-hidden="true">
                    ›
                  </span>
                </button>
              ))
            ) : (
              <div className="watcher-empty">No workflows available.</div>
            )}
          </div>
        </div>
        <div className={'workflow-detail-view' + (detail ? '' : ' hidden')} id="deepResearchView">
          <div className="workflow-detail-toolbar">
            <button
              className="icon-btn workflow-back-btn"
              id="workflowBackBtn"
              type="button"
              title="Back to workflows"
              aria-label="Back to workflows"
              onClick={() => setDetail(false)}
            />
            <h2>Deep Research</h2>
          </div>
          <div className="workflow-detail-layout">
            <section className="workflow-panel workflow-create-section">
              <form className="watcher-form workflow-form" id="deepResearchForm" onSubmit={start}>
                <textarea
                  id="deepResearchObjective"
                  name="question"
                  rows="4"
                  placeholder="Research question..."
                  required
                />
                <div className="workflow-form-row">
                  <select id="deepResearchMode" name="mode" aria-label="Deep Research mode">
                    <option value="literature_review">Literature Review</option>
                    <option value="idea_generation">Idea Generation</option>
                    <option value="experiment_design">Experiment Design</option>
                  </select>
                  <select id="deepResearchCollection" name="collection" aria-label="Paper collection">
                    <option value="">All collections</option>
                    <CollectionOptions collections={collections} />
                  </select>
                  <button type="submit" disabled={busy}>
                    Start
                  </button>
                </div>
              </form>
            </section>
            <section className="workflow-panel workflow-runs-section">
              <div className="workflow-section-heading">
                <h2>Runs</h2>
              </div>
              <div className="workflow-run-grid" id="workflowRunCards">
                {dashboard.data?.runs?.length ? (
                  dashboard.data.runs.map((run) => (
                    <RunCard key={run.run_id} run={run} open={show} remove={remove} />
                  ))
                ) : (
                  <div className="watcher-empty">No Deep Research runs yet.</div>
                )}
              </div>
            </section>
          </div>
        </div>
      </div>
    </div>
  );
}
