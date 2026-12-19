import { useState } from 'react';
import { request } from '../shared/api.js';

function Task({ task, change }) {
  const [pending, setPending] = useState(null);
  const checked = pending ?? task.status === 'completed';
  async function toggle(value) {
    setPending(value);
    await change(task.task_id, 'PATCH', { status: value ? 'completed' : 'pending' });
    setPending(null);
  }
  return (
    <div
      className={'daily-task-row ' + (checked ? 'completed' : task.status)}
      data-daily-task-id={task.task_id}
    >
      <input
        type="checkbox"
        data-daily-action="toggle"
        aria-label="Mark task complete"
        checked={checked}
        disabled={pending !== null}
        onChange={(e) => toggle(e.target.checked)}
      />
      <span className="daily-task-title">{task.title}</span>
      <button
        className="daily-task-delete"
        data-daily-action="delete"
        title="Delete"
        onClick={() => change(task.task_id, 'DELETE')}
      >
        ×
      </button>
    </div>
  );
}
export function DailyTasks({ tasks, refresh }) {
  async function change(id, method, body) {
    try {
      await request('/api/research/watcher/daily-tasks' + (id ? '/' + encodeURIComponent(id) : ''), {
        method,
        body,
      });
      await refresh();
      return true;
    } catch (error) {
      alert(error.message);
      return false;
    }
  }
  async function add(event) {
    event.preventDefault();
    const input = event.currentTarget.elements.title;
    const title = input.value.trim();
    if ((await change('', 'POST', { title })) && input.value.trim() === title) input.value = '';
  }
  return (
    <section className="watcher-section">
      <div className="watcher-section-heading">
        <div>
          <h2>Daily tasks</h2>
          <p>Research commitments for today, marked by completion state.</p>
        </div>
      </div>
      <form className="watcher-form daily-task-form" id="dailyTaskForm" onSubmit={add}>
        <input id="dailyTaskTitle" name="title" type="text" placeholder="Today's research task" required />
        <button type="submit">Add task</button>
      </form>
      <div className="daily-task-list" id="dailyTaskList">
        {tasks.length ? (
          tasks.map((task) => <Task key={task.task_id} task={task} change={change} />)
        ) : (
          <div className="watcher-empty">No daily tasks yet.</div>
        )}
      </div>
    </section>
  );
}
