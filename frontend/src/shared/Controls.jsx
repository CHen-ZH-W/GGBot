export function RefreshButton({ id, label, onClick }) {
  return (
    <button
      id={id}
      className="secondary-btn icon-reload-btn"
      type="button"
      title={label}
      aria-label={label}
      onClick={onClick}
    >
      <span className="reload-glyph" aria-hidden="true">
        ↻
      </span>
    </button>
  );
}

export function Status({ id, value, className = 'watcher-form-status', as: Element = 'span' }) {
  return (
    <Element id={id} className={[className, value?.kind].filter(Boolean).join(' ')} role="status">
      {value?.text}
    </Element>
  );
}
