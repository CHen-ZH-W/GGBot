export function escapeHtml(value) {
  return String(value ?? '').replace(
    /[&<>"']/g,
    (char) =>
      ({
        '&': '&amp;',
        '<': '&lt;',
        '>': '&gt;',
        '"': '&quot;',
        "'": '&#39;',
      })[char],
  );
}
const MATH_DELIMITERS = [
  { left: '$$', right: '$$', display: true },
  { left: '\\[', right: '\\]', display: true },
  { left: '\\(', right: '\\)', display: false },
  { left: '$', right: '$', display: false },
];

export function typesetMath(element) {
  if (!element || typeof window.renderMathInElement !== 'function') return;
  window.renderMathInElement(element, {
    delimiters: MATH_DELIMITERS,
    throwOnError: false,
    strict: 'ignore',
    trust: false,
  });
}

function isEscapedAt(text, index) {
  let slashCount = 0;
  for (let i = index - 1; i >= 0 && text[i] === '\\'; i--) slashCount++;
  return slashCount % 2 === 1;
}

function findMathDelimiter(text, delimiter, startIndex) {
  let index = text.indexOf(delimiter, startIndex);
  while (index >= 0) {
    if (!isEscapedAt(text, index)) return index;
    index = text.indexOf(delimiter, index + delimiter.length);
  }
  return -1;
}

function splitMathSegments(value) {
  const text = String(value || '');
  const segments = [];
  let plainStart = 0;
  let i = 0;

  while (i < text.length) {
    if (text[i] === '`' && !isEscapedAt(text, i)) {
      const codeEnd = text.indexOf('`', i + 1);
      i = codeEnd >= 0 ? codeEnd + 1 : text.length;
      continue;
    }

    let left = '';
    let right = '';
    if (text.startsWith('$$', i) && !isEscapedAt(text, i)) {
      left = '$$';
      right = '$$';
    } else if (text.startsWith('\\[', i)) {
      left = '\\[';
      right = '\\]';
    } else if (text.startsWith('\\(', i)) {
      left = '\\(';
      right = '\\)';
    } else if (text[i] === '$' && !isEscapedAt(text, i) && !/\s/.test(text[i + 1] || '')) {
      left = '$';
      right = '$';
    }

    if (!left) {
      i++;
      continue;
    }

    let end = findMathDelimiter(text, right, i + left.length);
    if (left === '$') {
      while (end >= 0 && /\s/.test(text[end - 1] || '')) {
        end = findMathDelimiter(text, right, end + 1);
      }
    }
    if (end < 0) {
      i += left.length;
      continue;
    }

    if (plainStart < i) segments.push({ math: false, value: text.slice(plainStart, i) });
    const mathEnd = end + right.length;
    segments.push({ math: true, value: text.slice(i, mathEnd) });
    plainStart = mathEnd;
    i = mathEnd;
  }

  if (plainStart < text.length) segments.push({ math: false, value: text.slice(plainStart) });
  if (!segments.length) segments.push({ math: false, value: text });
  return segments;
}

export function renderMathSource(text) {
  // Citation post-processing runs after inline rendering. Encode square
  // brackets so equation indices such as x[1] are not turned into citations.
  return escapeHtml(text).replace(/\[/g, '&#91;').replace(/\]/g, '&#93;');
}

export function protectMathSegments(text) {
  const math = [];
  const protectedText = splitMathSegments(text)
    .map((segment) => {
      if (!segment.math) return segment.value;
      const token = '\uE000' + math.length + '\uE001';
      math.push({ token, value: segment.value });
      return token;
    })
    .join('');
  return { text: protectedText, math };
}
