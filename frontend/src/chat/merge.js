export function mergeStreamText(current, incoming) {
  current = current || '';
  incoming = incoming || '';
  if (!incoming) return current;
  if (!current) return incoming;
  if (incoming.startsWith(current)) return incoming;
  if (current.endsWith(incoming)) return current;
  const max = Math.min(current.length, incoming.length);
  for (let i = max; i > 0; i--) {
    if (current.endsWith(incoming.slice(0, i))) {
      return current + incoming.slice(i);
    }
  }
  return current + incoming;
}
