import { Fragment, useEffect, useRef, useState } from 'react';
import { request } from '../shared/api.js';
import { ancestors, collectionsPath, treeRows, toggleId } from './collections.js';

import { CollectionOptions } from './CollectionOptions.jsx';

export function Breadcrumbs({ collections, selected, choose }) {
  const chain = ancestors(collections, selected);
  return (
    <div id="paperBreadcrumbs" className="paper-breadcrumbs">
      <button onClick={() => choose('')}>All Papers</button>
      {chain.map((item, i) => (
        <Fragment key={item.collection_id}>
          <span className="paper-breadcrumb-separator">/</span>
          {i === chain.length - 1 ? (
            <span className="current">{item.name}</span>
          ) : (
            <button onClick={() => choose(item.collection_id)}>{item.name}</button>
          )}
        </Fragment>
      ))}
    </div>
  );
}

export function Directories({ collections, selected, choose, refresh, status }) {
  const [expanded, setExpanded] = useState(new Set());
  const [rename, setRename] = useState('');
  const [busy, setBusy] = useState(false);
  const initialized = useRef(false);
  const timer = useRef(null);
  const nameInput = useRef(null);
  const parentInput = useRef(null);
  const current = collections.find((item) => item.collection_id === selected);
  useEffect(() => () => clearTimeout(timer.current), []);
  useEffect(() => {
    if (!initialized.current && collections.length) {
      initialized.current = true;
      setExpanded(
        new Set(collections.filter((item) => item.parent_id === null).map((item) => item.collection_id)),
      );
    }
  }, [collections]);
  function select(id) {
    setExpanded(
      (previous) =>
        new Set([
          ...previous,
          ...ancestors(collections, id)
            .slice(0, -1)
            .map((item) => item.collection_id),
        ]),
    );
    choose(id);
  }
  async function mutate(path, options, success) {
    if (busy) return;
    setBusy(true);
    try {
      const item = await request(path, options);
      status(success(item), 'ok');
      await refresh();
    } catch (error) {
      status(error.message, 'error');
    } finally {
      setBusy(false);
    }
  }
  function create() {
    const name = nameInput.current.value.trim();
    if (!name) return;
    mutate(collectionsPath, { method: 'POST', body: { name, parent_id: selected || null } }, (item) => {
      nameInput.current.value = '';
      if (selected) setExpanded((previous) => new Set([...previous, selected]));
      choose(item.collection_id);
      return 'Directory created: ' + item.path;
    });
  }
  function update(id, changes, label) {
    return mutate(
      collectionsPath + '/' + encodeURIComponent(id),
      { method: 'PATCH', body: changes },
      () => label,
    );
  }
  function remove() {
    const warning = current.total_paper_count
      ? ' Papers will stay in the library and move to All Papers.'
      : '';
    if (!confirm('Delete "' + current.path + '"?' + warning)) return;
    mutate(collectionsPath + '/' + encodeURIComponent(selected), { method: 'DELETE' }, (data) => {
      choose('');
      return (
        'Directory deleted.' +
        (data.paper_count ? ' Moved ' + data.paper_count + ' paper(s) to All Papers.' : '')
      );
    });
  }
  return (
    <aside className="paper-directories">
      <div className="paper-directories-title">Directories</div>
      <div id="paperDirectoryTree" className="paper-directory-tree">
        <div className={'paper-directory-row' + (!selected ? ' active' : '')}>
          <span className="paper-directory-caret" />
          <button className="paper-directory-button" onClick={() => select('')}>
            <span className="paper-directory-name">All Papers</span>
          </button>
        </div>
        {treeRows(collections, expanded).map(({ item, depth, hasChildren }) => {
          const id = item.collection_id;
          return (
            <div
              className={'paper-directory-row' + (selected === id ? ' active' : '')}
              key={id}
              style={{ paddingLeft: depth * 14 }}
            >
              {hasChildren ? (
                <button
                  className="paper-directory-caret"
                  title={expanded.has(id) ? 'Collapse' : 'Expand'}
                  onClick={() => setExpanded((previous) => toggleId(previous, id))}
                >
                  {expanded.has(id) ? '▾' : '▸'}
                </button>
              ) : (
                <span className="paper-directory-caret" />
              )}
              {rename === id ? (
                <div className="paper-directory-button">
                  <input
                    autoFocus
                    className="paper-directory-rename"
                    aria-label="Rename directory"
                    defaultValue={item.name}
                    onFocus={(e) => e.target.select()}
                    onKeyDown={(e) => {
                      if (e.key === 'Escape') {
                        e.target.value = item.name;
                        e.target.blur();
                      }
                      if (e.key === 'Enter') e.target.blur();
                    }}
                    onBlur={(e) => {
                      setRename('');
                      const name = e.target.value.trim();
                      if (name && name !== item.name) update(id, { name }, 'Directory renamed.');
                    }}
                  />
                </div>
              ) : (
                <button
                  className="paper-directory-button"
                  onClick={() => {
                    clearTimeout(timer.current);
                    timer.current = setTimeout(() => select(id), 220);
                  }}
                  onDoubleClick={() => {
                    clearTimeout(timer.current);
                    setRename(id);
                  }}
                >
                  <span className="paper-directory-name" title={item.path}>
                    {item.name}
                  </span>
                  <span className="paper-directory-count">{item.total_paper_count || 0}</span>
                </button>
              )}
            </div>
          );
        })}
      </div>
      <div className="collection-create">
        <input ref={nameInput} id="newCollectionName" placeholder="New directory..." />
        <button id="createCollectionBtn" className="secondary-btn" disabled={busy} onClick={create}>
          Create
        </button>
      </div>
      {current && (
        <div id="collectionActions" className="collection-actions">
          <select
            key={selected + '/' + current.parent_id}
            ref={parentInput}
            id="collectionParentSelect"
            aria-label="Parent directory"
            defaultValue={current.parent_id || ''}
          >
            <option value="">Root</option>
            <CollectionOptions collections={collections} exclude={selected} />
          </select>
          <button
            id="moveCollectionBtn"
            className="secondary-btn"
            disabled={busy}
            onClick={() => {
              const parent = parentInput.current.value || null;
              if (parent !== (current.parent_id || null))
                update(selected, { parent_id: parent }, 'Directory moved.');
            }}
          >
            Move
          </button>
          <button
            id="deleteCollectionBtn"
            className="icon-btn danger-icon trash-icon collection-delete-btn"
            disabled={busy}
            title="Delete directory"
            aria-label="Delete directory"
            onClick={remove}
          />
        </div>
      )}
    </aside>
  );
}
