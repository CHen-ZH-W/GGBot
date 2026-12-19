import { ancestors, treeRows } from './collections.js';

export function CollectionOptions({ collections, exclude }) {
  return treeRows(collections)
    .filter(
      ({ item }) =>
        !exclude || !ancestors(collections, item.collection_id).some((a) => a.collection_id === exclude),
    )
    .map(({ item, depth }) => (
      <option key={item.collection_id} value={item.collection_id} title={item.path}>
        {'\u00a0\u00a0'.repeat(depth)}
        {depth > 0 && '↳ '}
        {item.name}
      </option>
    ));
}
