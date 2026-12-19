import { useRef, useState } from 'react';

export function MetadataCell({ paper, field, save, status }) {
  const [editing, setEditing] = useState(false);
  const [saving, setSaving] = useState(false);
  const cancel = useRef(false);
  const year = field === 'year';
  const authors = paper.authors || [];
  const original = year ? String(paper.year || '') : authors.join('\n');
  async function finish(input) {
    if (cancel.current || saving) return;
    const value = input.value.trim();
    if (year && value && !/^\d{4}$/.test(value)) {
      status('Year must be a four-digit number.', 'error');
      input.focus();
      return;
    }
    const next = year
      ? value
        ? Number(value)
        : null
      : value
          .split(/\r?\n/)
          .map((s) => s.trim())
          .filter(Boolean);
    if (year ? value === original : JSON.stringify(next) === JSON.stringify(authors)) {
      setEditing(false);
      return;
    }
    setSaving(true);
    const label = (year ? 'Year' : 'Authors') + (value ? ' updated.' : ' deleted.');
    if (await save({ [field]: next }, label)) setEditing(false);
    setSaving(false);
  }
  const events = {
    autoFocus: true,
    defaultValue: original,
    onBlur: (e) => finish(e.currentTarget),
    onKeyDown: (e) => {
      if (e.key === 'Escape') {
        cancel.current = true;
        setEditing(false);
      }
      if (e.key === 'Enter' && (year || e.ctrlKey || e.metaKey)) {
        e.preventDefault();
        e.target.blur();
      }
    },
  };
  return (
    <td
      className={'paper-' + field + '-cell'}
      data-paper-id={paper.paper_id}
      title={year ? '双击编辑年份' : '双击编辑作者'}
      onClick={(e) => e.stopPropagation()}
      onDoubleClick={() => {
        cancel.current = false;
        setEditing(true);
      }}
    >
      {editing ? (
        <div className={'paper-metadata-editor paper-' + field + '-editor' + (saving ? ' saving' : '')}>
          {year ? (
            <input
              {...events}
              type="number"
              min="1000"
              max="9999"
              step="1"
              placeholder="Year"
              aria-label="Publication year"
              onFocus={(e) => e.target.select()}
            />
          ) : (
            <textarea
              {...events}
              rows={Math.min(5, Math.max(authors.length, 2))}
              placeholder="One author per line"
              aria-label="Authors, one per line"
            />
          )}
        </div>
      ) : (
        <div className={'paper-metadata-view' + (year ? '' : ' paper-authors-view')}>
          {year ? (
            <span>
              {paper.year || (
                <span className="paper-year-missing" title="Publication year not detected">
                  {paper.extra?.year_status === 'needs_review' ? 'Needs year' : 'Unknown'}
                </span>
              )}
            </span>
          ) : (
            <span title={authors.join(', ')}>{authors.slice(0, 3).join(', ') || '-'}</span>
          )}
        </div>
      )}
    </td>
  );
}

export function TagsCell({ paper, save }) {
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const input = useRef(null);
  const tags = paper.tags || [];
  async function change(next) {
    if (busy) return;
    setBusy(true);
    if ((await save({ tags: next }, 'Tags updated.')) && input.current) input.current.value = '';
    setBusy(false);
  }
  function add() {
    const tag = input.current.value.trim();
    if (tag && !tags.includes(tag)) change([...tags, tag]);
  }
  return (
    <td className="paper-tags-cell" data-paper-id={paper.paper_id}>
      {editing ? (
        <div className={'tag-editor' + (busy ? ' saving' : '')} onClick={(e) => e.stopPropagation()}>
          <div className="tag-editor-top">
            <div className="tag-editor-chips">
              {tags.map((tag) => (
                <span className="tag-edit-chip" key={tag}>
                  {tag}
                  <button
                    className="tag-remove-btn"
                    title={'Remove ' + tag}
                    aria-label={'Remove ' + tag}
                    onClick={() => change(tags.filter((v) => v !== tag))}
                  >
                    ×
                  </button>
                </span>
              ))}
            </div>
            <button
              className="tag-done-btn"
              title="Done editing tags"
              aria-label="Done editing tags"
              onClick={() => setEditing(false)}
            >
              ✓
            </button>
          </div>
          <div className="tag-add-row">
            <input
              ref={input}
              autoFocus
              placeholder="Add tag"
              aria-label="New tag"
              onKeyDown={(e) => {
                if (e.key === 'Enter') add();
                if (e.key === 'Escape') setEditing(false);
              }}
            />
            <button className="tag-add-btn" title="Add tag" aria-label="Add tag" onClick={add}>
              +
            </button>
          </div>
        </div>
      ) : (
        <div className="paper-tags-view">
          <span className="paper-tags">
            {tags.length ? (
              tags.map((tag) => (
                <span className="tag-badge" key={tag}>
                  {tag}
                </span>
              ))
            ) : (
              <span className="muted">No tags</span>
            )}
          </span>
          <button
            className="icon-btn edit-icon"
            title="Edit tags"
            aria-label="Edit tags"
            onClick={(e) => {
              e.stopPropagation();
              setEditing(true);
            }}
          />
        </div>
      )}
    </td>
  );
}
