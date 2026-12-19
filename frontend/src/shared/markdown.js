import { escapeHtml, protectMathSegments, renderMathSource } from './math.js';

function collectMarkdownListItems(lines, startIndex, markerRe, stripRe, inline) {
  const items = [];
  let i = startIndex;
  let startNumber = '';
  while (i < lines.length && markerRe.test(lines[i])) {
    const match = lines[i].match(markerRe);
    if (!startNumber && match && match[1]) startNumber = match[1];
    items.push('<li>' + inline(lines[i].replace(stripRe, '')) + '</li>');
    i++;
    let next = i;
    while (next < lines.length && !lines[next].trim()) next++;
    if (next < lines.length && markerRe.test(lines[next])) {
      i = next;
      continue;
    }
    break;
  }
  return { items, nextIndex: i, startNumber };
}

export function renderMarkdown(text, documentMode = false, citations) {
  if (!text) return '';
  const inline = (value) => renderInlineMarkdown(value, citations);
  const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const blocks = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    if (!line.trim()) {
      i++;
      continue;
    }

    const fence = line.match(/^ {0,3}(`{3,}|~{3,})([A-Za-z0-9_-]+)?\s*$/);
    if (fence) {
      const lang = fence[2] || '';
      const closing = new RegExp('^ {0,3}' + fence[1][0] + '{' + fence[1].length + ',}\\s*$');
      const code = [];
      i++;
      while (i < lines.length && !closing.test(lines[i])) {
        code.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      const pre = documentMode ? '<pre class="md-code">' : '<pre>';
      blocks.push(
        pre + '<code data-lang="' + escapeHtml(lang) + '">' + escapeHtml(code.join('\n')) + '</code></pre>',
      );
      continue;
    }

    if (
      /^\|.+\|$/.test(line) &&
      i + 1 < lines.length &&
      /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i + 1])
    ) {
      const rows = [line];
      i += 2;
      while (i < lines.length && /^\|.+\|$/.test(lines[i])) {
        rows.push(lines[i]);
        i++;
      }
      blocks.push(renderMarkdownTable(rows, inline));
      continue;
    }

    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const level = Math.min(6, heading[1].length + Number(documentMode));
      blocks.push('<h' + level + '>' + inline(heading[2].trim()) + '</h' + level + '>');
      i++;
      continue;
    }

    if (/^\s*>\s?/.test(line)) {
      const quoted = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoted.push(lines[i].replace(/^\s*>\s?/, ''));
        i++;
      }
      blocks.push('<blockquote>' + inline(quoted.join('\n')) + '</blockquote>');
      continue;
    }

    if (/^\s*[-*+]\s+/.test(line)) {
      const list = collectMarkdownListItems(lines, i, /^\s*[-*+]\s+/, /^\s*[-*+]\s+/, inline);
      blocks.push('<ul>' + list.items.join('') + '</ul>');
      i = list.nextIndex;
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const list = collectMarkdownListItems(lines, i, /^\s*(\d+)\.\s+/, /^\s*\d+\.\s+/, inline);
      const start =
        list.startNumber && list.startNumber !== '1' ? ' start="' + escapeHtml(list.startNumber) + '"' : '';
      blocks.push('<ol' + start + '>' + list.items.join('') + '</ol>');
      i = list.nextIndex;
      continue;
    }

    if (/^---+$/.test(line.trim())) {
      blocks.push('<hr>');
      i++;
      continue;
    }

    const para = [line];
    i++;
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^ {0,3}(`{3,}|~{3,})/.test(lines[i]) &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*(>|[-*+]|\d+\.)\s+/.test(lines[i]) &&
      !(
        /^\|.+\|$/.test(lines[i]) &&
        i + 1 < lines.length &&
        /^\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?$/.test(lines[i + 1])
      )
    ) {
      para.push(lines[i]);
      i++;
    }
    blocks.push('<p>' + inline(para.join('\n')) + '</p>');
  }

  return blocks.join('\n');
}

function renderMarkdownTable(rows, inline) {
  const split = (row) =>
    row
      .trim()
      .replace(/^\|/, '')
      .replace(/\|$/, '')
      .split('|')
      .map((cell) => cell.trim());
  const header = split(rows[0]);
  const body = rows.slice(1).map(split);
  return (
    '<div class="md-table-wrap"><table><thead><tr>' +
    header.map((cell) => '<th>' + inline(cell) + '</th>').join('') +
    '</tr></thead><tbody>' +
    body
      .map(
        (row) => '<tr>' + row.map((cell) => '<td>' + inline(cell) + '</td>').join('') + '</tr>',
      )
      .join('') +
    '</tbody></table></div>'
  );
}

function renderInlineMarkdown(text, citations) {
  const protectedMath = protectMathSegments(text || '');
  // Tokenize source text before producing markup. Never run Markdown patterns
  // over generated HTML: a later replacement must not rewrite an attribute.
  const source = protectedMath.text;
  const pattern =
    /`([^`\n]+)`|!\[([^\]\n]*)\]\((https?:\/\/[^)\s]+|data:image\/[^)\s]+|\/api\/research\/papers\/[\w.-]+\/article-assets\/web-[a-f0-9]{32}\/\d+\.(?:png|jpg|gif|webp|avif|svg))(?: "[^"\n]*")?\)|\[([^\]\n]+)\]\((https?:\/\/[^)\s]+|\/api\/research\/papers\/[\w.-]+(?:\/objects\/[\w.-]+(?:\/assets\/\d+)?\?v=[0-9a-f]{32}|\/source-lines\?start=\d+(?:&end=\d+)?&v=[0-9a-f]{32}#L\d+))\)|\*\*([^*]+)\*\*|\*([^*]+)\*|\[(\d+(?:,\s*\d+)*)\]/g;
  let html = '';
  let offset = 0;
  for (const match of source.matchAll(pattern)) {
    html += escapeHtml(source.slice(offset, match.index)).replace(/\n/g, '<br>');
    if (match[1] !== undefined) {
      html += '<code>' + escapeHtml(match[1]) + '</code>';
    } else if (match[2] !== undefined) {
      const url = match[3];
      const safe =
        /^https?:\/\//i.test(url) ||
        url.startsWith('/api/research/papers/') ||
        /^data:image\/(?:png|jpeg|jpg|gif|webp|bmp);base64,[A-Za-z0-9+/=]+$/i.test(url);
      html += safe
        ? '<img src="' + escapeHtml(url) + '" alt="' + escapeHtml(match[2]) + '">'
        : escapeHtml(match[0]);
    } else if (match[4] !== undefined) {
      html +=
        '<a href="' +
        escapeHtml(match[5]) +
        '" target="_blank" rel="noopener noreferrer">' +
        escapeHtml(match[4]) +
        '</a>';
    } else if (match[6] !== undefined) {
      html += '<strong>' + renderInlineMarkdown(match[6], citations) + '</strong>';
    } else if (match[7] !== undefined) {
      html += '<em>' + renderInlineMarkdown(match[7], citations) + '</em>';
    } else {
      const ids = match[8].split(',').map((id) => id.trim());
      html += ids.some((id) => citations?.[id]) ? ids
        .map((id) => citations?.[id]
          ? '<button type="button" class="citation-tag" data-cite="' + id + '">[' + id + ']</button>'
          : '[' + id + ']')
        .join('') : match[0];
    }
    offset = match.index + match[0].length;
  }
  html += escapeHtml(source.slice(offset)).replace(/\n/g, '<br>');
  protectedMath.math.forEach((item) => {
    html = html.split(item.token).join(renderMathSource(item.value));
  });
  return html;
}
