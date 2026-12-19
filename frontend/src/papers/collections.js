export const papersPath = '/api/research/papers';
export const collectionsPath = papersPath + '/collections';

export function ancestors(collections, id) {
  const chain = [];
  const seen = new Set();
  const byId = new Map(collections.map((item) => [item.collection_id, item]));
  while (id && byId.has(id) && !seen.has(id)) {
    seen.add(id);
    const item = byId.get(id);
    chain.unshift(item);
    id = item.parent_id;
  }
  return chain;
}

export function treeRows(collections, expanded = null) {
  const children = new Map();
  for (const item of collections) {
    const parent = item.parent_id || '';
    if (!children.has(parent)) children.set(parent, []);
    children.get(parent).push(item);
  }
  const rows = [];
  function visit(parent, depth) {
    const level = children.get(parent) || [];
    level.sort((a, b) => a.name.localeCompare(b.name));
    for (const item of level) {
      const id = item.collection_id;
      rows.push({ item, depth, hasChildren: children.has(id) });
      if (!expanded || expanded.has(id)) visit(id, depth + 1);
    }
  }
  visit('', 0);
  return rows;
}

export function toggleId(previous, id) {
  const next = new Set(previous);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return next;
}
