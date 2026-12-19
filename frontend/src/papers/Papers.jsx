import { useCallback, useEffect, useRef, useState } from 'react';
import { request } from '../shared/api.js';
import { useResource } from '../shared/useResource.js';
import { RefreshButton, Status } from '../shared/Controls.jsx';
import { Breadcrumbs, Directories } from './Directories.jsx';
import { papersPath, collectionsPath, ancestors } from './collections.js';
import { PapersTable, pageSize } from './PapersTable.jsx';
import { PaperReader } from './PaperReader.jsx';
import { ImportForm } from './ImportForm.jsx';

const loadCollections = (signal) => request(collectionsPath, { signal });
const empty = [];
export function Papers({ active, closeDrawer }) {
  const [selected, setSelected] = useState('');
  const [filter, setFilter] = useState('');
  const [tag, setTag] = useState('');
  const [sort, setSort] = useState({ key: 'year', direction: 'desc' });
  const [page, setPage] = useState(1);
  const [reader, setReader] = useState(null);
  const [notice, setNotice] = useState(null);
  const readVersion = useRef(0);
  const status = (text, kind) => setNotice({ text, kind });
  useEffect(() => {
    if (tag === filter.trim()) return;
    const timer = setTimeout(() => {
      setTag(filter.trim());
      setPage(1);
    }, 200);
    return () => clearTimeout(timer);
  }, [filter, tag]);
  const directories = useResource(loadCollections, active);
  const collections = directories.data?.collections || empty;
  const loadPage = useCallback(
    async (signal) => {
      const params = new URLSearchParams({
        sort_by: sort.key,
        sort_direction: sort.direction,
        limit: pageSize,
        offset: (page - 1) * pageSize,
      });
      if (selected) {
        params.set('collection_id', selected);
        params.set('include_descendants', 'true');
      }
      if (tag) params.set('tag', tag);
      const data = await request(papersPath + '?' + params, { signal });
      return { ...data, page };
    },
    [selected, sort, tag, page],
  );
  const listing = useResource(loadPage, active);
  const count = listing.data?.count ?? listing.data?.papers?.length ?? 0;
  useEffect(() => {
    if (listing.data?.page === page) setPage(Math.min(page, Math.max(1, Math.ceil(count / pageSize))));
  }, [listing.data, count, page]);
  useEffect(() => {
    if (!directories.data) return;
    setSelected((id) => (collections.some((item) => item.collection_id === id) ? id : ''));
  }, [directories.data, collections]);
  function choose(id) {
    setSelected(id);
    setPage(1);
  }
  function refresh() {
    return Promise.all([directories.refresh(), listing.refresh()]);
  }
  function changeSort(key) {
    setSort({
      key,
      direction:
        sort.key === key ? (sort.direction === 'asc' ? 'desc' : 'asc') : key === 'year' ? 'desc' : 'asc',
    });
    setPage(1);
  }
  async function read(id) {
    const version = ++readVersion.current;
    try {
      const data = await request(papersPath + '/' + encodeURIComponent(id) + '/content');
      if (readVersion.current === version) setReader(data);
    } catch (error) {
      if (readVersion.current === version) status('Failed to load paper content: ' + error.message, 'error');
    }
  }
  async function save(id, changes, label) {
    try {
      await request(papersPath + '/' + encodeURIComponent(id), { method: 'PATCH', body: changes });
      await refresh();
      status(label, 'ok');
      return true;
    } catch (error) {
      status('Update failed: ' + error.message, 'error');
      return false;
    }
  }
  async function remove(id) {
    if (!confirm('Delete this paper from the library?')) return;
    try {
      await request(papersPath + '/' + encodeURIComponent(id), { method: 'DELETE' });
      closeDrawer();
      setReader(null);
      await refresh();
      status('Paper deleted.', 'ok');
    } catch (error) {
      status('Delete failed: ' + error.message, 'error');
    }
  }
  function imported(paper) {
    const visible =
      (!tag || paper.tags?.includes(tag)) &&
      (!selected ||
        ancestors(collections, paper.collection_id).some((item) => item.collection_id === selected));
    if (visible) setPage(1);
    return visible;
  }
  return (
    <div className="content">
      <div id="papersListView" className={reader ? 'hidden' : ''}>
        <div className="papers-library-layout">
          <Directories
            collections={collections}
            selected={selected}
            choose={choose}
            refresh={refresh}
            status={status}
          />
          <section className="papers-library-main">
            <div className="papers-toolbar" id="papersToolbar">
              <Breadcrumbs collections={collections} selected={selected} choose={choose} />
              <input
                type="text"
                id="papersTagFilter"
                placeholder="Filter by tag..."
                value={filter}
                onChange={(e) => setFilter(e.target.value)}
              />
              <RefreshButton id="papersRefreshBtn" label="Update papers" onClick={refresh} />
            </div>
            <div className="papers-import">
              <ImportForm collectionId={selected} refresh={refresh} imported={imported} status={status} />
              <Status
                as="div"
                id="paperImportStatus"
                className="paper-import-status"
                value={notice || (directories.error && { text: directories.error, kind: 'error' })}
              />
            </div>
            <PapersTable
              papers={listing.data?.papers || empty}
              count={count}
              page={page}
              setPage={setPage}
              sort={sort}
              changeSort={changeSort}
              collections={collections}
              save={save}
              read={read}
              remove={remove}
              status={status}
              error={listing.error}
            />
          </section>
        </div>
      </div>
      {reader && (
        <PaperReader
          data={reader}
          close={() => {
            readVersion.current++;
            setReader(null);
          }}
        />
      )}
    </div>
  );
}
