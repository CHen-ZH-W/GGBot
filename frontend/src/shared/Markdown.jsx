import { memo, useLayoutEffect, useMemo, useRef } from 'react';
import { renderMarkdown } from './markdown.js';
import { typesetMath } from './math.js';

export const Markdown = memo(function Markdown({ text, documentMode = false, className, citations, onCitation }) {
  const ref = useRef(null);
  const markup = useMemo(() => ({ __html: renderMarkdown(text, documentMode, citations) }), [text, documentMode, citations]);
  useLayoutEffect(() => {
    if (text && (text.includes('$') || text.includes('\\(') || text.includes('\\[')))
      typesetMath(ref.current);
  }, [markup, text]);
  function click(event) {
    const tag = event.target.closest('.citation-tag');
    if (tag && citations?.[tag.dataset.cite]) onCitation?.(tag.dataset.cite, citations[tag.dataset.cite]);
  }
  return (
    <div
      ref={ref}
      className={className || (documentMode ? 'md-doc' : 'markdown')}
      onClick={onCitation && click}
      dangerouslySetInnerHTML={markup}
    />
  );
});
