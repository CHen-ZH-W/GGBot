import { useRef, useState } from 'react';
import { CollectionPicker } from './CollectionPicker.jsx';
import { MetadataCell, TagsCell } from './MetadataCells.jsx';

export const pageSize = 10;
const columns = ['title', 'year', 'authors', 'collection', 'tags', 'actions'];

export function PapersTable({
  papers,
  count,
  page,
  setPage,
  sort,
  changeSort,
  collections,
  read,
  save,
  remove,
  status,
  error,
}) {
  const [open, setOpen] = useState('');
  const ref = useRef(null);
  const pages = Math.max(1, Math.ceil(count / pageSize));
  function go(next) {
    setOpen('');
    setPage(Number(next));
    ref.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }
  return (
    <div className="papers-table" id="papersTable" ref={ref}>
      {error ? (
        <p style={{ color: '#6b7280' }}>Failed to load papers. Paper store may not be available.</p>
      ) : !papers.length ? (
        <p style={{ color: '#6b7280', padding: 24, textAlign: 'center' }}>
          No papers yet. Ingest a paper via chat or API.
        </p>
      ) : (
        <>
          <table>
            <colgroup>
              {columns.map((key) => (
                <col className={'paper-col-' + key} key={key} />
              ))}
            </colgroup>
            <thead>
              <tr>
                {columns.slice(0, 3).map((key) => {
                  const active = sort.key === key;
                  const label = key[0].toUpperCase() + key.slice(1);
                  return (
                    <th
                      key={key}
                      className={'paper-sortable' + (active ? ' active' : '')}
                      aria-sort={active ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none'}
                    >
                      <button
                        type="button"
                        title={'Sort by ' + label}
                        onClick={() => {
                          setOpen('');
                          changeSort(key);
                        }}
                      >
                        {label}
                        <span className="paper-sort-indicator" aria-hidden="true">
                          {active ? (sort.direction === 'asc' ? '↑' : '↓') : '↕'}
                        </span>
                      </button>
                    </th>
                  );
                })}
                <th>Collection</th>
                <th>Tags</th>
                <th className="actions-col" />
              </tr>
            </thead>
            <tbody>
              {papers.map((paper) => {
                const id = paper.paper_id;
                const update = (changes, label) => save(id, changes, label);
                const title = paper.title || 'Untitled';
                const rag = paper.extra?.rag_status;
                return (
                  <tr key={id} onClick={() => read(id)}>
                    <td className="paper-title-cell">
                      <div className="paper-title-view">
                        <strong title={title}>{title}</strong>
                        {rag?.indexing ? (
                          <span className="paper-index-badge">Indexing</span>
                        ) : (
                          rag?.status === 'failed' && (
                            <span className="paper-index-badge failed">Index failed</span>
                          )
                        )}
                      </div>
                    </td>
                    <MetadataCell paper={paper} field="year" save={update} status={status} />
                    <MetadataCell paper={paper} field="authors" save={update} status={status} />
                    <td className="paper-collection-cell">
                      <CollectionPicker
                        paper={paper}
                        collections={collections}
                        open={open === id}
                        setOpen={setOpen}
                        save={update}
                      />
                    </td>
                    <TagsCell paper={paper} save={update} />
                    <td className="actions-col">
                      <button
                        className="icon-btn danger-icon trash-icon"
                        title="Delete paper"
                        aria-label="Delete paper"
                        onClick={(event) => {
                          event.stopPropagation();
                          remove(id);
                        }}
                      />
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
          {pages > 1 && (
            <nav className="papers-pagination" aria-label="Papers pagination">
              <button disabled={page === 1} title="上一页" aria-label="上一页" onClick={() => go(page - 1)}>
                ←
              </button>
              <span className="papers-page-picker">
                <select aria-label="选择页码" value={page} onChange={(e) => go(e.target.value)}>
                  {Array.from({ length: pages }, (_, index) => (
                    <option key={index + 1}>{index + 1}</option>
                  ))}
                </select>
                <span>/ {pages}</span>
              </span>
              <button
                disabled={page === pages}
                title="下一页"
                aria-label="下一页"
                onClick={() => go(page + 1)}
              >
                →
              </button>
            </nav>
          )}
        </>
      )}
    </div>
  );
}
