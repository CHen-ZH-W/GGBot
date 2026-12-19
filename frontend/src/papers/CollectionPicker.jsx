import { useEffect, useRef, useState } from 'react';
import { ancestors, treeRows, toggleId } from './collections.js';

export function CollectionPicker({ paper, collections, open, setOpen, save }) {
  const ref = useRef(null);
  const [expanded, setExpanded] = useState(new Set());
  const selected = collections.find((item) => item.collection_id === paper.collection_id);
  useEffect(() => {
    if (!open) return;
    const outside = (e) => {
      if (!ref.current?.contains(e.target)) setOpen('');
    };
    const escape = (e) => {
      if (e.key === 'Escape') setOpen('');
    };
    document.addEventListener('pointerdown', outside);
    document.addEventListener('keydown', escape);
    return () => {
      document.removeEventListener('pointerdown', outside);
      document.removeEventListener('keydown', escape);
    };
  }, [open, setOpen]);
  function move(id) {
    const name = collections.find((item) => item.collection_id === id)?.path || 'Unclassified';
    save({ collection_id: id }, 'Paper moved to ' + name + '.').then((ok) => {
      if (ok) setOpen('');
    });
  }
  return (
    <div
      ref={ref}
      className={'paper-collection-picker' + (open ? ' open' : '')}
      onClick={(e) => e.stopPropagation()}
    >
      <button
        type="button"
        className="paper-collection-picker-trigger"
        title={selected?.path || 'Unclassified'}
        aria-haspopup="tree"
        aria-expanded={open}
        onClick={() => {
          setExpanded(
            new Set(
              ancestors(collections, paper.collection_id)
                .slice(0, -1)
                .map((item) => item.collection_id),
            ),
          );
          setOpen(open ? '' : paper.paper_id);
        }}
      >
        <span>{selected?.name || (paper.collection_id ? 'Unclassified' : '-')}</span>
        <span className="paper-collection-picker-chevron" aria-hidden="true">
          ▾
        </span>
      </button>
      {open && (
        <div className="paper-collection-picker-menu" role="tree" aria-label="Move to collection">
          <div className="paper-collection-picker-row" role="treeitem" aria-selected={!selected}>
            <span className="paper-collection-picker-caret" />
            <button
              className={'paper-collection-picker-option' + (!selected ? ' selected' : '')}
              onClick={() => move('')}
            >
              Unclassified
            </button>
          </div>
          {treeRows(collections, expanded).map(({ item, depth, hasChildren }) => {
            const id = item.collection_id;
            return (
              <div
                key={id}
                className="paper-collection-picker-row"
                role="treeitem"
                aria-selected={id === paper.collection_id}
                style={{ paddingLeft: depth * 14 }}
              >
                {hasChildren ? (
                  <button
                    className="paper-collection-picker-caret"
                    aria-expanded={expanded.has(id)}
                    aria-label={(expanded.has(id) ? 'Collapse ' : 'Expand ') + item.name}
                    onClick={() => setExpanded((previous) => toggleId(previous, id))}
                  >
                    {expanded.has(id) ? '▾' : '▸'}
                  </button>
                ) : (
                  <span className="paper-collection-picker-caret" />
                )}
                <button
                  className={
                    'paper-collection-picker-option' + (id === paper.collection_id ? ' selected' : '')
                  }
                  title={item.path}
                  onClick={() => move(id)}
                >
                  {item.name}
                </button>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
